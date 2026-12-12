"""Merkez: env bağlantıları, ödül/müfredat mantığı, öğrenen thread, istatistikler, kayıt."""
from __future__ import annotations

import os
import random
import socket
import threading
import time
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

import protocol as P
from agents import BaseAgent, make_agent, migrate_agent
from autotune import AutoTuner
from config import Config

MODELS_DIR = Path(__file__).parent / "models"

# beyin anahtarı: 0..7 = oyun modu indeksi, SHARED_KEY = tüm modların paylaştığı beyin
SHARED_KEY = -1


@dataclass
class EnvInfo:
    id: int
    addr: str
    platform: str = "?"
    level: str = "?"
    level_key: str = "?"
    status: str = "bağlanıyor"
    pct: float = 0.0
    best_pct: float = 0.0
    episodes: int = 0
    steps: int = 0
    sps: float = 0.0
    last_return: float = 0.0
    cp_count: int = 0
    local: bool = False          # oyun içinde mi karar veriyor
    weights_ver: int = 0
    fps: float = 0.0
    target_fps: float = 0.0
    cur_repeat: int = 0          # oyunun şu an kullandığı karar aralığı
    cur_ts: float = 0.0          # oyunun şu an kullandığı hız
    tune_phase: str = ""
    tune_reason: str = ""
    trainer_load: float = 0.0
    connected_at: float = field(default_factory=time.time)
    _sps_t: float = field(default_factory=time.time)
    _sps_n: int = 0
    _view: dict | None = None     # canlı görüntü için son gözlem
    _tuner: object = None
    _tune_key: str = ""


class LevelStats:
    def __init__(self, name: str):
        self.name = name
        self.best_x = 0.0
        self.best_pct = 0.0
        self.deaths = np.zeros(100, np.int64)
        self.recent = np.zeros(100, np.float64)  # son zamanlardaki ölümler (yavaşça unutulur)
        self.wins = 0

    def add_death(self, pct: float):
        b = min(99, max(0, int(pct)))
        self.deaths[b] += 1
        self.recent *= 0.998
        self.recent[b] += 1.0


class Hub:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = "train"          # train | eval | pause
        # Her oyun modu kendi beynini kullanır (per_mode_brains açıkken):
        #   anahtar 0..7 = oyun modu, SHARED_KEY = hepsinin paylaştığı ortak beyin
        self.agents: dict[int, BaseAgent] = {}
        self.agent_dims: dict[int, tuple] = {}
        self.model_gen = 0          # model yeniden kurulunca artar (yarım geçişler atılır)
        self.agent_lock = threading.RLock()
        self.dims = None
        self.envs: dict[int, EnvInfo] = {}
        self.next_env_id = 1
        self.levels: dict[str, LevelStats] = {}
        self.current_level: str | None = None
        self.episodes = deque(maxlen=20000)
        self.update_hist = deque(maxlen=5000)
        self.logs = deque(maxlen=300)
        self.total_episodes = 0
        self.start_time = time.time()
        self.last_autosave = time.time()
        self.pending_restart: list[str] = []
        self.tune_memory: dict[str, tuple[int, float]] = {}   # cihaz -> bulunan en iyi ayar
        self.drop_frac = 0.0   # son güncellemede atılan veri oranı (yavaş öğrenen göstergesi)
        self.loaded_model = None
        self.lock = threading.RLock()
        self._learner = threading.Thread(target=self._learner_loop, daemon=True)
        self._learner.start()

    # ------------------------------------------------------------------ log
    def log(self, msg: str):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        self.logs.append(line)

    # ------------------------------------------------------------------ ajan
    def _key(self, mode: int) -> int:
        """Oyun modu -> beyin anahtarı. per_mode_brains kapalıysa her mod aynı beyini kullanır."""
        if self.cfg.get("per_mode_brains", True):
            return max(0, min(int(mode), len(self.MODES) - 1))
        return SHARED_KEY

    def _mode_label(self, key: int) -> str:
        if key == SHARED_KEY:
            return "ortak beyin"
        return self.MODES[key] if 0 <= key < len(self.MODES) else f"mod {key}"

    def primary_agent(self) -> BaseAgent | None:
        """Arayüzde gösterilecek ana beyin (varsa küp, yoksa ilk oluşan)."""
        if not self.agents:
            return None
        return self.agents.get(self._key(0)) or next(iter(self.agents.values()))

    def _mode_of(self, o) -> int:
        """Gözlemin oyun modu (skalerlerdeki mod one-hot)."""
        sc = o.scalars
        if len(sc) >= 14:
            return int(np.argmax(sc[6:14]))
        return 0

    def ensure_agent(self, mode: int, vec_dim: int, gh: int, gw: int, n_obj: int = 0):
        """(oyun modu) için beyin gerekirse kur; (kare yığını sayısı, ajan) döndür."""
        key = self._key(mode)
        with self.agent_lock:
            agent = self.agents.get(key)
            if agent is None and self.loaded_model is None:
                auto = MODELS_DIR / "autosave.pt"
                if auto.exists():
                    try:
                        self.load_model("autosave", quiet=True)
                    except Exception as e:
                        self.log(f"autosave yüklenemedi: {e}")
                    agent = self.agents.get(key)
            if agent is None:
                fs = int(self.cfg["frame_stack"])
                dims = (vec_dim * fs, gh, gw)
                self.agent_dims[key] = dims
                self.dims = dims
                agent = make_agent(self.cfg, *dims)
                self._tune_agent(agent)
                self.agents[key] = agent
                self.pending_restart = []
                self.log(f"Yeni {self.cfg['algo'].upper()} beyini: {self._mode_label(key)} "
                         f"({agent.device}), girdi={dims}")
            fs = agent.fixed["frame_stack"]
            dims = (vec_dim * fs, gh, gw)
            cur = self.agent_dims.get(key)
            if cur != dims:
                # mod yeni gözlem bilgisi eklediyse eğitilmiş modeli genişlet (sıfırdan başlama)
                if cur and cur[1:] == dims[1:] and dims[0] > cur[0] and n_obj:
                    old_dims = cur
                    self.agents[key] = migrate_agent(agent, vec_dim, n_obj)
                    agent = self.agents[key]
                    self._tune_agent(agent)
                    self.agent_dims[key] = dims
                    self.dims = dims
                    self.log(f"{self._mode_label(key)} beyini yeni gözlem boyutuna genişletildi "
                             f"({old_dims[0]} -> {dims[0]}); eğitim kaldığı yerden sürüyor")
                else:
                    raise RuntimeError(f"Gözlem boyutu uyuşmuyor: model {cur}, env {dims}")
            return fs, agent

    def _tune_agent(self, agent: BaseAgent):
        """Mod başına beyinlerde küçük rollout eşiği (seyrek modlar daha çabuk öğrensin)."""
        if self.cfg.get("per_mode_brains", True):
            agent.min_rollout = int(self.cfg.get("mode_rollout", 0) or 0)

    def new_model(self):
        with self.agent_lock:
            self.agents = {}
            self.agent_dims = {}
            self.dims = None
            self.model_gen += 1
            self.drop_frac = 0.0
            self.loaded_model = "(yeni)"
            self.pending_restart = []
            for e in self.envs.values():
                e.best_pct = 0
            self.levels.clear()
            self.episodes.clear(); self.update_hist.clear(); self.total_episodes = 0
        self.log("Model sıfırlandı; her oyun modu kendi beynini sıfırdan kuracak.")

    def save_model(self, name: str) -> str:
        name = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "model"
        with self.agent_lock:
            if not self.agents:
                raise RuntimeError("Henüz model yok (oyun bağlanmadı)")
            MODELS_DIR.mkdir(exist_ok=True)
            path = MODELS_DIR / f"{name}.pt"
            meta = self.primary_agent().meta()
            meta["per_mode_brains"] = bool(self.cfg.get("per_mode_brains", True))
            torch.save({"meta": meta, "dims": self.dims, "cfg": dict(self.cfg),
                        "agents": {str(k): a.state_dict() for k, a in self.agents.items()},
                        "levels": {k: {"best_x": v.best_x, "best_pct": v.best_pct, "deaths": v.deaths.tolist(), "wins": v.wins}
                                   for k, v in self.levels.items()}}, path)
        if name != "autosave":
            self.log(f"Model kaydedildi: {path.name} ({len(self.agents)} beyin)")
        return path.name

    def load_model(self, name: str, quiet=False):
        path = MODELS_DIR / f"{name}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        with self.agent_lock:
            for k in ("algo", "hidden", "conv_ch", "frame_stack", "n_step"):
                if k in meta and self.cfg.get(k) != meta[k]:
                    self.cfg[k] = meta[k]
            self.cfg.save()
            self.dims = tuple(ck["dims"])
            states = ck.get("agents")
            if not states and "state" in ck:
                # eski tek beyinli model: kupe beynine yuklenir, diger modlar sifirdan baslar
                states = {"0": ck["state"]}
            self.agents = {}
            self.agent_dims = {}
            for k, st in (states or {}).items():
                key = int(k)
                agent = make_agent(self.cfg, *self.dims)
                agent.load_state_dict(st)
                self._tune_agent(agent)
                self.agents[key] = agent
                self.agent_dims[key] = tuple(self.dims)
            self.model_gen += 1
            for k, v in ck.get("levels", {}).items():
                ls = self.levels.setdefault(k, LevelStats(k.split("|", 1)[-1]))
                ls.best_x, ls.best_pct, ls.wins = v["best_x"], v["best_pct"], v.get("wins", 0)
                ls.deaths = np.array(v["deaths"], np.int64)
            self.loaded_model = name
            self.pending_restart = []
            self.update_hist.clear()
        steps = sum(a.env_steps for a in self.agents.values())
        self.log(f"Model yüklendi: {path.name} ({meta['algo'].upper()}, {steps:,} adım, {len(self.agents)} beyin)")

    def list_models(self):
        if not MODELS_DIR.exists():
            return []
        out = []
        for p in sorted(MODELS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            out.append({"name": p.stem, "size_mb": round(p.stat().st_size / 1e6, 1),
                        "time": time.strftime("%d.%m %H:%M", time.localtime(p.stat().st_mtime))})
        return out

    # ---------------------------------------------------------------- model silme
    def delete_model(self, name: str) -> str:
        """Kayitli model dosyasini sil (models/<ad>.pt)."""
        name = "".join(ch for ch in str(name) if ch.isalnum() or ch in "-_")
        if not name:
            raise RuntimeError("Geçersiz model adı")
        path = MODELS_DIR / f"{name}.pt"
        if not path.exists():
            raise RuntimeError(f"Model bulunamadı: {name}")
        path.unlink()
        self.log(f"Model silindi: {path.name}")
        return path.name

    # ---------------------------------------------------------------- mod basina beyin profilleri
    MODE_SLUGS = ["kup", "gemi", "top", "ufo", "dalga", "robot", "orumcek", "swing"]

    def _profile_file(self, mode: int) -> Path:
        return MODELS_DIR / "beyinler" / f"{self.MODE_SLUGS[mode]}.pt"

    def list_profiles(self) -> list[dict]:
        """Her oyun modunun beyin profili (kayitli mi, ne zaman)."""
        out = []
        for m in range(len(self.MODES)):
            p = self._profile_file(m)
            exists = p.exists()
            out.append({"mode": m, "name": self.MODES[m], "slug": self.MODE_SLUGS[m],
                        "exists": exists,
                        "size_mb": round(p.stat().st_size / 1e6, 2) if exists else 0.0,
                        "time": time.strftime("%d.%m %H:%M", time.localtime(p.stat().st_mtime)) if exists else ""})
        return out

    def save_profile(self, mode: int) -> str:
        """Bu oyun modunun beynini ayri bir dosyaya kaydet (models/beyinler/<mod>.pt)."""
        key = self._key(mode)
        agent = self.agents.get(key)
        if agent is None:
            raise RuntimeError(f"{self.MODES[mode]} beyini henüz yok (önce o moda gir)")
        p = self._profile_file(mode)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "beyin-profili", "mode": mode, "meta": agent.meta(),
                    "dims": self.agent_dims.get(key) or self.dims,
                    "fs": int(agent.fixed.get("frame_stack", 1)),
                    "state": agent.state_dict()}, p)
        self.log(f"{self.MODES[mode]} beyini kaydedildi: models/beyinler/{p.name}")
        return p.name

    def load_profile(self, mode: int) -> str:
        """Kayitli beyin profilini bu oyun modunun beynine yukle."""
        p = self._profile_file(mode)
        if not p.exists():
            raise RuntimeError(f"Profil yok: models/beyinler/{p.name}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        key = self._key(mode)
        agent = self.agents.get(key)
        dims = tuple(ck["dims"])
        if agent is None:
            agent = make_agent(self.cfg, *dims)
            agent.fixed["frame_stack"] = int(ck.get("fs", agent.fixed.get("frame_stack", 1)))
            self._tune_agent(agent)
            self.agents[key] = agent
            self.agent_dims[key] = dims
        elif tuple(self.agent_dims.get(key) or ()) != dims:
            raise RuntimeError("Profil bu beyinle uyuşmuyor (gözlem boyutu farklı)")
        agent.load_state_dict(ck["state"])
        self.log(f"{self.MODES[mode]} beyini yüklendi: models/beyinler/{p.name}")
        return p.name

    def delete_profile(self, mode: int) -> str:
        """Kayitli beyin profilini sil."""
        p = self._profile_file(mode)
        if not p.exists():
            raise RuntimeError(f"Profil yok: models/beyinler/{p.name}")
        p.unlink()
        self.log(f"{self.MODES[mode]} beyin profili silindi")
        return p.name

    # ------------------------------------------------------------------ öğrenen
    def _learner_loop(self):
        # öğrenme düşük öncelikte: aynı telefonda GD'nin FPS'i güncelleme sırasında daha az düşer
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError, PermissionError):
            pass
        while True:
            try:
                if self.mode != "train":
                    time.sleep(0.1)
                    continue
                with self.agent_lock:
                    agents = list(self.agents.items())
                stepped = False
                for key, agent in agents:
                    st = agent.learner_step()
                    if not st:
                        continue
                    stepped = True
                    st["t"] = time.time(); st["step"] = agent.env_steps; st["update"] = agent.updates
                    st["mode"] = self._mode_label(key)
                    if agent.algo == "ppo" or agent.updates % 25 == 0:
                        self.update_hist.append(st)
                    if agent.algo == "ppo":
                        names = ["küp", "gemi", "top", "ufo", "dalga", "robot", "örümcek", "swing"]
                        mix = " ".join(f"{names[m]}%{int(f * 100)}" for m, f in sorted(st.get("modes", {}).items()) if f >= 0.01)
                        drop = st.get("dropped", 0)
                        self.drop_frac = 0.5 * self.drop_frac + 0.5 * (drop / max(1, drop + st["batch"]))
                        self.log(f"[{self._mode_label(key)}] PPO güncelleme #{agent.updates}: batch={st['batch']} ent={st['entropy']:.3f} "
                                 f"kl={st['kl']:.4f} vloss={st['v_loss']:.3f} ({st['update_sec']:.1f}s)"
                                 + (f" | atılan veri {drop} (%{100 * drop / max(1, drop + st['batch']):.0f})" if drop else "")
                                 + (f" | modlar: {mix}" if mix else ""))
                if not stepped:
                    time.sleep(0.05)
                m = self.cfg["autosave_min"]
                if m and self.agents and time.time() - self.last_autosave > m * 60:
                    self.last_autosave = time.time()
                    self.save_model("autosave")
            except Exception:
                self.log("Öğrenme hatası:\n" + traceback.format_exc())
                time.sleep(2)

    # ------------------------------------------------------------------ env sunucusu
    def serve_envs(self, host: str, port: int):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(16)
        self.log(f"Oyun bağlantıları bekleniyor: {host}:{port}")
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                eid = self.next_env_id; self.next_env_id += 1
                self.envs[eid] = EnvInfo(eid, f"{addr[0]}:{addr[1]}")
            threading.Thread(target=self._env_thread, args=(eid, conn), daemon=True).start()

    def _effective(self, info: EnvInfo | None) -> tuple[int, float]:
        """Bu oyuna gönderilecek (karar aralığı, hız): otomatik ayar açıksa ayarlayıcının değerleri."""
        c = self.cfg
        if c["auto_tune"] and c["local_inference"] and info is not None and info._tuner is not None:
            return info._tuner.values
        return c["action_repeat"], c["timescale"]

    def _send_cfg(self, conn, info: EnvInfo | None = None):
        c = self.cfg
        practice = bool(c["curriculum"]) and self.mode == "train"
        local = bool(c["local_inference"]) and self.mode != "pause"
        repeat, ts = self._effective(info)
        P.send_frame(conn, P.MSG_CFG, P.build_cfg(repeat, ts, practice, c["cp_spacing"],
                                                  local, self.mode == "eval", bool(c["fast_render"])))

    def _on_perf(self, conn, info: EnvInfo, pf: P.Perf, util: float):
        """Saniyede bir gelen FPS ölçümüyle otomatik ayarı yürüt."""
        c = self.cfg
        # Hedef FPS: kullanici panelden belirleyebilir (otomatik = oyuncunun kendi hedefi).
        # Ayarlayici bu degeri referans alir: oyun bu FPS'in altina dusmemeye calisir,
        # duserse hizi azaltir; ustune cikarsa hizi artirir.
        tgt = c["target_fps"]
        target_fps = pf.target_fps if str(tgt) in ("otomatik", "0", "") else float(tgt)
        info.fps, info.target_fps = round(pf.fps, 1), round(target_fps, 1)
        info.cur_repeat, info.cur_ts = int(pf.repeat), round(pf.timescale, 2)
        info.trainer_load = round(util, 2)
        if not (c["auto_tune"] and c["local_inference"]):
            info.tune_phase, info.tune_reason = "kapalı", ""
            self._reapply(conn, info, pf)
            return
        if info._tuner is None:
            self._init_tuner(info)
            self._send_cfg(conn, info)
            return
        tu = info._tuner
        tu.limits(c["min_repeat"], c["max_timescale"])
        # öğrenen yetişemiyorsa (veri atılıyorsa) bunu da trainer yükü say: hızı artırma, gerekirse düşür
        drop = self.drop_frac
        if drop > 0.05:
            util = max(util, min(1.0, 0.6 + drop * 0.5))
        # trainer'a soru-cevap modundayken (ilk ağırlıklar gelmeden / duraklatmada) ya da oyun
        # duraklatılmış / arka plandayken ölçüm anlamsız
        if not info.local or self.mode == "pause" or not pf.valid:
            if not pf.valid:
                info.tune_reason = "oyun duraklatıldı / arka planda: ölçüm yok sayıldı"
            return
        before = tu.s.phase
        if tu.feed(pf.fps, target_fps, pf.bot_ms, util, (int(pf.repeat), float(pf.timescale))):
            r, ts = tu.values
            self.log(f"Env #{info.id} otomatik ayar: aralık {r}, hız {ts:g}x — {tu.s.reason} "
                     f"(FPS {pf.fps:.0f}/{pf.target_fps:.0f}, trainer yükü %{util * 100:.0f})")
            self._send_cfg(conn, info)
        if tu.s.phase == "sabit":
            self.tune_memory[info._tune_key] = tu.values
            if before != "sabit":
                self.log(f"Env #{info.id} kalibrasyon bitti: aralık {tu.values[0]}, hız {tu.values[1]:g}x")
        info.tune_phase, info.tune_reason = tu.s.phase, tu.s.reason
        self._reapply(conn, info, pf)

    def _init_tuner(self, info: EnvInfo):
        """Bu cihaz icin otomatik ayarlayiciyi kur (baglanirken ya da ilk olcumde).

        Ayarlayici elle secilen "Oyun hizi" degerini kullanmaz: 1.0x'ten baslar ve cihazin
        izin verdigi en yuksek hiza kendisi cikar. (Kullanicinin karari.)
        """
        if info._tuner is not None:
            return
        c = self.cfg
        if not (c["auto_tune"] and c["local_inference"]):
            return
        info._tuner = AutoTuner(c["min_repeat"], c["max_timescale"])
        mem = self.tune_memory.get(info._tune_key)
        if mem:  # bu cihaz daha önce kalibre edildi: oradan başla
            info._tuner.s.repeat = max(c["min_repeat"], mem[0])
            info._tuner.s.timescale = min(c["max_timescale"], mem[1])
            info._tuner.s.reason = "önceki ayardan devam"

    def _reapply(self, conn, info: EnvInfo, pf: P.Perf):
        """Oyunun GERCEK kullandigi hiz/ayar hedefle uyusmuyorsa ayari yeniden gonder.

        GD bilesen yeniden baslatildiginda veya oyun duraklatildiginda zaman olcegi 1x'e
        donuyor; mod ayari yalnizca yeni CFG geldiginde uyguladigi icin "4x yaziyor ama
        oyunda 1x" durumu olusuyordu. Artik her saniye kontrol edip fark varsa tekrar gonderiyoruz.
        """
        want_r, want_ts = self._effective(info)
        if abs(float(pf.timescale) - want_ts) > 0.05 or int(pf.repeat) != want_r:
            info.tune_reason = "ayar yeniden gonderildi (oyun hedefi uygulamadi)"
            self._send_cfg(conn, info)

    def _choose_start(self, ls: LevelStats, cps: list, length: float, visits: dict, drop: int):
        """Hangi checkpoint'ten başlansın? (mode, drop_index, target, start_pct)"""
        c = self.cfg
        cps = list(cps)
        if drop != P.NO_INDEX and 0 <= drop < len(cps):
            cps.pop(drop)  # mod önce siler, sonra kalanlar arasından hedefi seçer
        if not cps or random.random() < c["p_from_start"]:
            return 0, drop, 0, 0.0
        n = len(cps)
        if c["cp_strategy"] == "son":
            k = n - 1
        else:
            # ölüm yoğunluğu yüksek bölgelerin hemen öncesindeki checkpoint'leri daha sık seç
            pcts = [x / length * 100 for x in cps]
            w = []
            for i, p0 in enumerate(pcts):
                p1 = pcts[i + 1] if i + 1 < n else min(100.0, ls.best_pct + 3)
                d = float(ls.recent[int(p0): max(int(p0), int(p1)) + 1].sum())
                wi = (d + 0.5) / np.sqrt(1.0 + visits.get(int(cps[i]), 0))
                if i == n - 1:
                    wi *= 1.0 + c["frontier_bonus"]
                w.append(wi)
            w = np.array(w) / np.sum(w)
            w = 0.8 * w + 0.2 / n  # her checkpoint'e en az biraz şans (keşif)
            k = int(np.random.choice(n, p=w))
        visits[int(cps[k])] = visits.get(int(cps[k]), 0) + 1
        return 2, drop, k, cps[k] / length * 100

    def _env_thread(self, eid: int, conn: socket.socket):
        info = self.envs[eid]
        try:
            t, payload = P.recv_frame(conn)
            if t != P.MSG_HELLO:
                raise RuntimeError("HELLO bekleniyordu")
            h = P.parse_hello(payload)
            if h.version != P.PROTO_VERSION:
                raise RuntimeError(f"Protokol sürümü uyuşmuyor (mod {h.version}, trainer {P.PROTO_VERSION})")
            info.platform, info.level = h.platform, h.level_name
            info.level_key = f"{h.level_id}|{h.level_name}"
            info.status = "oynuyor"
            with self.lock:
                ls = self.levels.setdefault(info.level_key, LevelStats(h.level_name))
                self.current_level = info.level_key
            info.best_pct = ls.best_pct
            self.log(f"Env #{eid} bağlandı: {h.platform} — '{h.level_name}' (id {h.level_id}) {info.addr}")
            info._tune_key = f"{h.platform}|{info.addr.split(':')[0]}"
            self._init_tuner(info)   # otomatik ayar aciksa elle hiz degil, ayarlayici degeri gonderilir
            self._send_cfg(conn, info)
            self._run_episodes(eid, conn, info, ls)
        except (P.ConnClosed, ConnectionError, OSError):
            self.log(f"Env #{eid} bağlantısı kapandı")
        except Exception as e:
            self.log(f"Env #{eid} hata: {e}\n{traceback.format_exc()}")
        finally:
            try:
                conn.close()
            except OSError:
                pass
            for a in list(self.agents.values()):
                a.drop_env(eid)
            with self.lock:
                self.envs.pop(eid, None)

    def _run_episodes(self, eid, conn, info: EnvInfo, ls: LevelStats):
        cfg = self.cfg
        cfg_ver = cfg.version
        mode_seen = self.mode
        stack = deque(maxlen=1)
        prev = None              # (obs_proc, action, extra)
        prev_agent = None        # bu aksiyonu hangi beyin verdi
        prev_gen = self.model_gen
        prev_x = None
        ep_ret, ep_len, ep_start_pct = 0.0, 0, 0.0
        stuck = 0
        start_idx = None          # bu bölüm hangi checkpoint'ten başladı (sıra)
        start_x = 0.0
        last_cps: list = []
        visits: dict = {}
        ignore_ep = None          # RESET gönderdikten sonra eski bölümden gelen gözlemleri at
        sent_weights = (None, 0)  # (ajan, sürüm)
        last_push = 0.0
        last_text = 0.0

        busy, busy_t0 = 0.0, time.time()   # trainer'ın bu oyun için meşgul olduğu süre (yük ölçümü)
        while True:
            t, payload = P.recv_frame(conn)
            t_start = time.time()
            if t == P.MSG_PERF:
                now = time.time()
                util = min(1.0, busy / max(1e-3, now - busy_t0))
                busy, busy_t0 = 0.0, now
                self._on_perf(conn, info, P.parse_perf(payload), util)
                continue
            if t != P.MSG_OBS:
                continue
            o = P.parse_obs(payload)
            if ignore_ep is not None:
                if o.ep == ignore_ep:
                    continue  # mod henüz reset'i işlemedi; bu gözlemler eski bölüme ait
                ignore_ep = None

            # ayar / mod değişimi -> oyuna CFG gönder
            if cfg.version != cfg_ver or self.mode != mode_seen:
                cfg_ver, mode_seen = cfg.version, self.mode
                self._send_cfg(conn, info)

            # duraklatma: oyun bekler, bağlantı PING ile canlı tutulur.
            # (yerel modda CFG ile yerel karar kapatıldı; mod bir sonraki adımda cevap bekleyecek)
            if self.mode == "pause" and not o.local:
                while self.mode == "pause":
                    info.status = "duraklatıldı"
                    info.sps = 0.0
                    P.send_frame(conn, P.MSG_PING)
                    time.sleep(1.0)
                self._send_cfg(conn, info)
                mode_seen = self.mode
            info.status = "eğitim" if self.mode == "train" else ("değerlendirme" if self.mode == "eval" else "duraklatılıyor")
            info.local = o.local

            train = self.mode == "train"
            mode_i = self._mode_of(o)
            fs, agent = self.ensure_agent(mode_i, len(o.vec), *o.grid.shape, n_obj=len(o.objects))
            if prev_gen != self.model_gen:
                # model yeniden kuruldu/yüklendi: yarım geçişi at
                prev, prev_agent, prev_gen = None, agent, self.model_gen
            elif prev_agent is not None and prev_agent is not agent:
                # oyun modu değişti: yeni modun kare yığını temiz başlamalı
                stack.clear()

            vec = o.vec
            if stack.maxlen != fs:
                stack = deque(maxlen=fs)
            if not stack:
                for _ in range(stack.maxlen):
                    stack.append(vec)
            else:
                stack.append(vec)
            length = max(o.level_length, 1.0)
            pct = min(100.0, o.x / length * 100)
            info.pct = pct

            done = o.dead or o.win
            trunc = (not done) and ep_len >= cfg["max_episode_steps"]

            # ---- ödül
            r = 0.0
            if prev is not None:
                dx = o.x - prev_x
                if -50 < dx < 1000:  # teleport/reset sıçramalarını yok say
                    r += cfg["r_progress"] * dx / length * 100
                r += cfg["r_alive"]
                # basma cezası sadece zıplama modlarında; ship/wave/swing'de sürekli bas-bırak gerekli
                if prev[1] == 1 and not prev[2].get("was_holding", False) and not prev[2].get("hold_mode", False):
                    r -= cfg["r_jump"]
                if o.x > ls.best_x and train:
                    if ls.best_x > 0:
                        r += cfg["r_best"] * (o.x - ls.best_x) / length * 100
                if o.dead:
                    r -= cfg["r_death"]
                if o.win:
                    r += cfg["r_win"]
            if o.x > ls.best_x:
                ls.best_x = o.x
                ls.best_pct = max(ls.best_pct, pct)
            info.best_pct = ls.best_pct

            obs_proc = (agent.preprocess(np.concatenate(stack), train), o.grid)
            if prev is not None and train and prev_gen == self.model_gen:
                if prev_agent is agent:
                    agent.observe(eid, prev[0], prev[1], prev[2], r, done, trunc, obs_proc)
                else:
                    # oyun modu değişti: eski beyin için terminal geçiş, yeni beyinin değeriyle bootstrap
                    v = agent.value(obs_proc) if agent.env_steps > 0 else 0.0
                    prev_agent.observe(eid, prev[0], prev[1], prev[2], r + float(cfg["gamma"]) * v,
                                      True, False, obs_proc)
            if prev is not None:
                ep_ret += r
                ep_len += 1
            prev_x = o.x
            if o.cp_list:
                last_cps = o.cp_list

            # ---- bölüm sonu
            if done or trunc:
                if o.dead:
                    ls.add_death(pct)
                if o.win:
                    ls.wins += 1
                    self.log(f"Env #{eid} BÖLÜMÜ BİTİRDİ! (bölüm {info.episodes + 1})")
                info.episodes += 1
                info.last_return = ep_ret
                with self.lock:
                    self.total_episodes += 1
                    self.episodes.append({"t": time.time(), "ret": ep_ret, "len": ep_len, "pct": pct,
                                          "start": ep_start_pct, "win": o.win, "env": eid, "eval": not train,
                                          "step": agent.env_steps, "mode": mode_i,
                                          "brain": self._mode_label(self._key(mode_i))})

                # müfredat: nereden başlansın?
                mode, drop, target, start_pct = 0, P.NO_INDEX, 0, 0.0
                cps = last_cps if len(last_cps) == o.cp_count else []
                if train and cfg["curriculum"] and o.cp_count > 0:
                    if cps and start_idx is not None and start_idx < len(cps):
                        # oyun zamanıyla ~0,4 sn (96 fizik adımı) içinde öldüyse checkpoint kurtarılamaz
                        if o.dead and ep_len * max(1, self._effective(info)[0]) <= 96:
                            # checkpoint'ten doğar doğmaz öldü: kurtarılamaz checkpoint, hemen sil
                            drop, stuck = start_idx, 0
                            self.log(f"Env #{eid}: checkpoint @%{start_x / length * 100:.1f} anında ölüm, siliniyor")
                        elif o.dead and 0 <= o.x - start_x < cfg["stuck_window"]:
                            stuck += 1
                            if stuck >= cfg["stuck_deaths"]:
                                drop, stuck = start_idx, 0
                                self.log(f"Env #{eid}: checkpoint @%{start_x / length * 100:.1f} takıldı, siliniyor")
                        else:
                            stuck = 0
                    if cps:
                        mode, drop, target, start_pct = self._choose_start(ls, cps, length, visits, drop)
                    elif random.random() >= cfg["p_from_start"]:
                        mode = 1  # liste yok (zaman aşımı): son checkpoint
                        start_pct = o.cp_x / length * 100
                remaining = [x for i, x in enumerate(cps) if i != drop] if cps else []
                start_idx = target if mode == 2 else None
                start_x = remaining[target] if (mode == 2 and target < len(remaining)) else (o.cp_x if mode == 1 else 0.0)
                P.send_frame(conn, P.MSG_RESET, P.build_reset(mode, drop, target))
                ignore_ep = o.ep
                prev, prev_x = None, None
                prev_agent, prev_gen = None, self.model_gen
                stack.clear()
                ep_ret, ep_len = 0.0, 0
                ep_start_pct = start_pct
                info.cp_count = max(0, o.cp_count - (1 if drop != P.NO_INDEX else 0))
                busy += time.time() - t_start
                continue

            # ---- aksiyon
            if o.local:
                a = int(o.action)
                p1 = min(max(float(o.p1), 1e-6), 1 - 1e-6)
                extra = {"logp": float(np.log(p1 if a else 1 - p1)), "p1": p1}
            else:
                # öğrenen geride kaldıysa bekle (oyun kısa süre donar, bağlantı PING ile canlı)
                if train:
                    waited = time.time()
                    while agent.backpressure() and self.mode == "train" and self.agents.get(self._key(mode_i)) is agent:
                        if time.time() - waited > 1.0:
                            info.status = "güncelleme bekleniyor"
                            P.send_frame(conn, P.MSG_PING)
                            waited = time.time()
                        time.sleep(0.01)
                a, extra = agent.act(obs_proc, deterministic=not train)
                P.send_frame(conn, P.MSG_ACT, P.build_act(a))
            extra["was_holding"] = o.holding
            # skalerler: [.., 7]=ship, [10]=wave, [13]=swing
            extra["hold_mode"] = bool(len(o.scalars) > 13 and (o.scalars[7] > 0.5 or o.scalars[10] > 0.5 or o.scalars[13] > 0.5))
            extra["mode"] = mode_i
            prev = (obs_proc, a, extra)
            prev_agent, prev_gen = agent, self.model_gen
            info._view = {"grid": o.grid, "a": a, "p1": float(extra.get("p1", float(a))), "pct": pct,
                          "scal": o.scalars[:19].copy(), "local": o.local, "t": time.time()}

            now = time.time()
            # ---- yeni ağırlıkları oyuna gönder (oyun içinde karar vermek için)
            if cfg["local_inference"] and self.mode != "pause":
                ver = agent.weights_version
                if sent_weights != (agent, ver) and (now - last_push >= 3.0 or sent_weights[0] is not agent):
                    v, blob = agent.weights_blob()
                    P.send_frame(conn, P.MSG_WEIGHTS, blob)
                    sent_weights, last_push = (agent, v), now
                    info.weights_ver = v

            info.steps += 1; info._sps_n += 1
            if now - info._sps_t > 2:
                info.sps = info._sps_n / (now - info._sps_t)
                info._sps_t, info._sps_n = now, 0
            if now - last_text > 0.5:
                last_text = now
                tag = "TRAIN" if train else "EVAL"
                P.send_frame(conn, P.MSG_TEXT, P.build_text(
                    f"AI {tag} | ep {info.episodes} | %{pct:.1f} (rekor %{ls.best_pct:.1f}) | "
                    f"{info.sps:.0f} adim/s | {'BAS' if a else '---'}"))
            busy += time.time() - t_start

    # ------------------------------------------------------------------ arayüz verisi
    MODES = ["Küp", "Gemi", "Top", "UFO", "Dalga", "Robot", "Örümcek", "Swing"]

    def view(self, eid: int | None) -> dict | None:
        env = self.envs.get(eid) if eid is not None else next(iter(self.envs.values()), None)
        if env is None or env._view is None:
            return None
        v = env._view
        sc = v["scal"]
        mode_i = int(np.argmax(sc[6:14])) if len(sc) >= 14 else 0
        return {"env": env.id, "gh": int(v["grid"].shape[0]), "gw": int(v["grid"].shape[1]),
                "grid": v["grid"].reshape(-1).tolist(), "a": v["a"], "p1": round(v["p1"], 3),
                "pct": round(v["pct"], 2), "local": v["local"], "age": round(time.time() - v["t"], 2),
                "mode": self.MODES[mode_i], "on_ground": bool(sc[2] > 0.5) if len(sc) > 2 else False,
                "upside": bool(sc[3] > 0.5) if len(sc) > 3 else False,
                "envs": [e.id for e in self.envs.values()]}

    def _mode_stats(self) -> list[dict]:
        """Her oyun modunun beyin durumu (paneldeki "Mod beyinleri" tablosu)."""
        by_mode: dict[int, list] = defaultdict(list)
        for e in self.episodes:
            by_mode[int(e.get("mode", 0))].append(e)
        profs = {p["mode"]: p for p in self.list_profiles()}
        out = []
        for m in range(len(self.MODES)):
            agent = self.agents.get(self._key(m))
            prof = profs.get(m, {})
            eps = by_mode.get(m, [])
            pcts = [e["pct"] for e in eps]
            out.append({
                "mode": m,
                "name": self.MODES[m],
                "brain": self._mode_label(self._key(m)),
                "steps": agent.env_steps if agent else 0,
                "updates": agent.updates if agent else 0,
                "episodes": len(eps),
                "avg_pct": round(float(np.mean(pcts)), 1) if pcts else 0.0,
                "best_pct": round(float(np.max(pcts)), 1) if pcts else 0.0,
                "eps": round(agent.epsilon(), 3) if agent and agent.algo == "dqn" else None,
                "active": agent is not None,
                "profile_exists": bool(prof.get("exists")),
                "profile_time": prof.get("time", ""),
            })
        return out

    def snapshot(self) -> dict:
        def down(xs, n=300):
            if len(xs) <= n:
                return list(xs)
            step = len(xs) / n
            return [xs[int(i * step)] for i in range(n)]

        eps = [e for e in self.episodes if not e["eval"]]
        rets = [e["ret"] for e in eps]
        pcts = [e["pct"] for e in eps]

        def smooth(xs, k=20):
            out, acc, q = [], 0.0, deque()
            for x in xs:
                q.append(x); acc += x
                if len(q) > k:
                    acc -= q.popleft()
                out.append(acc / len(q))
            return out

        agent = self.primary_agent()
        lvl = self.levels.get(self.current_level) if self.current_level else None
        ups = list(self.update_hist)
        keys = ["entropy", "v_loss", "kl"] if (agent and agent.algo == "ppo") else ["loss", "q_mean", "td_abs"]
        recent = eps[-50:]
        sps = sum(e.sps for e in self.envs.values())
        return {
            "mode": self.mode,
            "algo": self.cfg["algo"],
            "model": self.loaded_model or "(yeni)",
            "device": str(agent.device) if agent else "-",
            "pending_restart": self.pending_restart,
            "cfg": dict(self.cfg),
            "totals": {
                "env_steps": sum(a.env_steps for a in self.agents.values()),
                "updates": sum(a.updates for a in self.agents.values()),
                "episodes": self.total_episodes,
                "sps": round(sps, 1),
                "uptime": int(time.time() - self.start_time),
                "avg_pct": round(float(np.mean([e["pct"] for e in recent])), 1) if recent else 0,
                "avg_ret": round(float(np.mean([e["ret"] for e in recent])), 2) if recent else 0,
                "eps": round(agent.epsilon(), 3) if agent and agent.algo == "dqn" else None,
            },
            "envs": [{k: v for k, v in e.__dict__.items() if not k.startswith("_")} for e in self.envs.values()],
            "modes": self._mode_stats(),
            "level": None if not lvl else {"name": lvl.name, "best_pct": round(lvl.best_pct, 2),
                                           "deaths": lvl.deaths.tolist(), "wins": lvl.wins},
            "charts": {
                "ret": down(smooth(rets)), "pct": down(smooth(pcts)), "pct_raw": down(pcts),
                "upd": {k: down([u.get(k, 0) for u in ups]) for k in keys},
            },
            "logs": list(self.logs)[-60:],
        }
