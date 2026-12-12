"""Mod başına ayrı beyin yönlendirmesinin testi (PyTorch gerekmez).

    python test_per_mode.py

Kontrol edilenler:
  * bir gözlem küp modundayken küp beynine, gemi modundayken gemi beynine gider
  * mod değişince eski beyine terminal geçiş yazılır (yeni beyinin değeriyle bootstrap)
  * mod değişince yeni beyin temiz kare yığını ile başlar (eski modun karesi karışmaz)
  * her beyin kendi ağına, kendi istatistiğine ve kendi sayacına sahiptir
  * per_mode_brains kapalıyken tüm modlar tek beyini paylaşır (eski davranış)
"""
from __future__ import annotations

import struct
import sys
import tempfile
import types
from pathlib import Path

import numpy as np


def _install_torch_stub():
    """torch yoksa sahte bir torch kur (bu test sinir agi kullanmiyor)."""
    try:
        import torch  # noqa: F401
        return
    except Exception:
        pass

    class Dummy:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return Dummy()

        def __getattr__(self, n):
            return Dummy()

        @classmethod
        def __class_getitem__(cls, item):
            return cls

    def mod(name):
        m = types.ModuleType(name)

        def __getattr__(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (Dummy,), {})

        m.__getattr__ = __getattr__
        sys.modules[name] = m
        return m

    torch = mod("torch")
    torch.nn = mod("torch.nn")
    torch.nn.functional = mod("torch.nn.functional")
    torch.nn.init = mod("torch.nn.init")
    torch.optim = mod("torch.optim")
    torch.cuda = mod("torch.cuda")
    torch.utils = mod("torch.utils")


_install_torch_stub()

sys.path.insert(0, str(Path(__file__).parent))

import protocol as P  # noqa: E402
from autotune import AutoTuner  # noqa: E402
from config import Config  # noqa: E402
import hub as hubmod  # noqa: E402

# Test, kullanicinin gercek models/autosave.pt dosyasini yuklemeye calismasin:
# kayitli modelin gozlem boyutu (404) sahte ortamin boyutuyla (20) uyusmaz ve
# test guvenli sekilde "Gozlem boyutu uyusmuyor" hatasina duserdi.
hubmod.MODELS_DIR = Path(tempfile.mkdtemp()) / "models"

GH, GW = 24, 32
FS = 2


class FakeAgent:
    """Gercek ajan yerine gecen, olaylari kaydeden sahte beyin."""

    algo = "ppo"

    def __init__(self):
        self.fixed = {"frame_stack": FS, "algo": "ppo", "hidden": 8, "conv_ch": 4,
                      "n_step": 3, "buffer_size": 100}
        self.env_steps = 0
        self.updates = 0
        self.weights_version = 1
        self.min_rollout = 0
        self.device = "stub"
        self.obs = []          # (vec, action, reward, done, trunc)
        self.value_v = 7.0

    def preprocess(self, vec, train):
        return np.asarray(vec, np.float32)

    def observe(self, env_id, obs, a, extra, r, done, trunc, next_obs):
        self.obs.append((np.asarray(obs[0]).copy(), a, float(r), bool(done), bool(trunc)))
        self.env_steps += 1

    def act(self, obs, deterministic=False):
        return 0, {"logp": -0.69, "p1": 0.5}

    def value(self, obs):
        return self.value_v

    def weights_blob(self):
        return (self.weights_version, b"blob")

    def backpressure(self):
        return False

    def drop_env(self, env_id):
        pass

    def learner_step(self):
        return None

    def epsilon(self):
        return 0.0

    def meta(self):
        return {"algo": "ppo"}

    def state_dict(self):
        return {}

    def load_state_dict(self, s):
        pass


class FakeSocket:
    """Saglanan kareleri bayt akisi olarak verir, gonderilenleri toplar."""

    def __init__(self, frames):
        self.buf = b"".join(frames)
        self.sent = []

    def recv(self, n):
        if len(self.buf) < n:
            raise ConnectionError("bitti")
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def sendall(self, data):
        self.sent.append(data)

    def close(self):
        pass


def wire(mtype: int, payload: bytes = b"") -> bytes:
    return struct.pack("<IB", len(payload) + 1, mtype) + payload


def scalars(mode: int) -> np.ndarray:
    s = np.zeros(20, np.float32)
    s[6 + mode] = 1.0
    return s


def obs_payload(mode: int, x: float) -> bytes:
    o = P.Obs(dead=False, win=False, holding=False, practice=False, x=x, y=0.0,
              level_length=1000.0, percent=x / 10.0, cp_count=0, cp_x=0.0,
              scalars=scalars(mode), objects=np.zeros(0, np.float32),
              grid=np.zeros((GH, GW), np.uint8), ep=0)
    return P.build_obs(o)


def run_scenario(per_mode: bool):
    """(kup, kup, gemi, gemi, kup) gözlem dizisini besler, beyinleri döndürür."""
    tmp = Path(tempfile.mkdtemp()) / "settings.json"
    cfg = Config(tmp)
    cfg["per_mode_brains"] = per_mode
    cfg["frame_stack"] = FS
    cfg["curriculum"] = False
    cfg["local_inference"] = False
    cfg["auto_tune"] = False
    cfg["r_progress"] = 1.0
    cfg["r_alive"] = 0.0
    cfg["r_jump"] = 0.0
    cfg["r_death"] = 0.0
    cfg["r_win"] = 0.0
    cfg["r_best"] = 0.0

    agents: list[FakeAgent] = []

    def fake_make_agent(c, vec_dim, gh, gw):
        a = FakeAgent()
        agents.append(a)
        return a

    hubmod.make_agent = fake_make_agent

    h = hubmod.Hub(cfg)
    frames = [wire(P.MSG_HELLO, P.build_hello(99, 1, 1000.0, "test"))]
    for mode, x in [(0, 10.0), (0, 20.0), (1, 30.0), (1, 40.0), (0, 50.0), (0, 60.0)]:
        frames.append(wire(P.MSG_OBS, obs_payload(mode, x)))
    sock = FakeSocket(frames)
    eid = 1
    h.envs[eid] = hubmod.EnvInfo(eid, "test")
    h._env_thread(eid, sock)
    return h, agents



def parse_frames(data: bytes):
    """Gonderilen ham baytlari (tip, payload) cercevelerine bol."""
    out = []
    i = 0
    while i + 5 <= len(data):
        (length,) = struct.unpack_from("<I", data, i)
        i += 4
        t = data[i]
        payload = data[i + 1:i + length]
        i += length
        out.append((t, payload))
    return out


def run_speed_scenario(user_ts: float, auto_tune: bool, ts_max: float = 10.0,
                       target_fps: str = "otomatik", fps: float = 60.0):
    """PERF mesaji gonderip oyuna giden CFG cercevelerindeki hizi dondurur."""
    tmp = Path(tempfile.mkdtemp()) / "settings.json"
    cfg = Config(tmp)
    cfg["per_mode_brains"] = True
    cfg["timescale"] = user_ts
    cfg["auto_tune"] = auto_tune
    cfg["local_inference"] = True
    cfg["max_timescale"] = ts_max
    cfg["min_repeat"] = 2
    cfg["target_fps"] = target_fps

    def fake_make_agent(c, vec_dim, gh, gw):
        return FakeAgent()

    hubmod.make_agent = fake_make_agent
    h = hubmod.Hub(cfg)
    perf = P.build_perf(P.Perf(fps, 60.0, 1.0, 60.0, 20.0, 1.0, 3, 16.0, False))
    # yerel cikarimda oldugunu bildiren bir gozlem (action dolu -> local=True) + olcum
    obs = P.Obs(dead=False, win=False, holding=False, practice=False, x=10.0, y=0.0,
                level_length=1000.0, percent=1.0, cp_count=0, cp_x=0.0,
                scalars=scalars(0), objects=np.zeros(0, np.float32),
                grid=np.zeros((GH, GW), np.uint8), ep=0, action=0, p1=0.5)
    frames = [wire(P.MSG_HELLO, P.build_hello(99, 1, 1000.0, "test")),
              wire(P.MSG_OBS, P.build_obs(obs)),
              wire(P.MSG_PERF, perf)]
    sock = FakeSocket(frames)
    eid = 1
    info = hubmod.EnvInfo(eid, "test")
    h.envs[eid] = info
    h._env_thread(eid, sock)
    cfgs = [P.parse_cfg(pl) for t, pl in parse_frames(b"".join(sock.sent)) if t == P.MSG_CFG]
    return cfgs, h, info

def check(cond: bool, msg: str):
    if not cond:
        print("BASARISIZ:", msg)
        raise SystemExit(1)
    print("  ok:", msg)


def main() -> int:
    gamma = 0.995
    print("senaryo 1: her oyun modu icin ayri beyin")
    h, agents = run_scenario(per_mode=True)
    check(len(agents) == 2, f"iki ayri beyin olustu (bulunan: {len(agents)})")
    cube, ship = agents[0], agents[1]
    check(len(cube.obs) == 3, f"kup beyinine 3 gecis yazildi (bulunan: {len(cube.obs)})")
    check(len(ship.obs) == 2, f"gemi beyinine 2 gecis yazildi (bulunan: {len(ship.obs)})")
    check(cube.obs[0][3] is False, "kup: ilk gecis terminal degil")
    check(cube.obs[1][3] is True, "kup: mod degisiminde terminal gecis yazildi")
    check(ship.obs[0][3] is False, "gemi: ilk gecis terminal degil")
    check(ship.obs[1][3] is True, "gemi: mod degisiminde terminal gecis yazildi")
    # yeni (hic egitilmemis) beyine gecis: bootstrap yapilmaz (rastgele deger kullanilmasin)
    check(abs(cube.obs[1][2] - 1.0) < 1e-4,
          f"kup terminal odulu egitilmemis yeni beyinden bootstrap edilmedi ({cube.obs[1][2]:.4f})")
    # egitilmis beyine donus: yeni beyinin degeriyle bootstrap edilir
    exp = 1.0 + gamma * 7.0
    check(abs(ship.obs[1][2] - exp) < 1e-4,
          f"gemi terminal odulu yeni beyinin degeriyle bootstrap edildi ({ship.obs[1][2]:.4f} ~= {exp:.4f})")
    ship_vec = np.concatenate([scalars(1), scalars(1)])
    check(np.allclose(ship.obs[0][0], ship_vec),
          "gemi beyini temiz kare yigini ile basladi (eski modun karesi karismadi)")
    check(cube.env_steps == 3 and ship.env_steps == 2, "her beyin kendi adim sayacini tutuyor")
    check(cube.obs[2][3] is False, "kup: moda dondugunde normal gecis devam ediyor")
    cube_vec = np.concatenate([scalars(0), scalars(0)])
    check(np.allclose(cube.obs[2][0], cube_vec), "kup beyini mod donusunde de temiz kare yigini ile devam etti")

    print("senaryo 2: tek ortak beyin (eski davranis)")
    h2, agents2 = run_scenario(per_mode=False)
    check(len(agents2) == 1, f"tek beyin kullanildi (bulunan: {len(agents2)})")
    check(len(agents2[0].obs) == 5, f"ortak beyine 5 gecis yazildi (bulunan: {len(agents2[0].obs)})")

    print("senaryo 3: mod beyinleri istatistigi")
    stats = h._mode_stats()
    check(len(stats) == 8, f"8 mod istatistigi uretildi (bulunan: {len(stats)})")
    names = [s["name"] for s in stats]
    check(names[0] == "Küp" and names[1] == "Gemi", "mod isimleri dogru")

    print("senaryo 4: oyun hizi (speedhack) ayarlarinin gonderilmesi")
    # Otomatik performans ayari ACIKKEN: ayarlayici 1.0x'ten baslar ve kendi kararini verir;
    # elle secilen "Oyun hizi" degeri yok sayilir (kullanici karari).
    cfgs, _, _ = run_speed_scenario(user_ts=4.0, auto_tune=True)
    check(len(cfgs) >= 2, f"oyuna CFG gonderildi ({len(cfgs)} adet)")
    check(all(abs(c["timescale"] - 1.0) < 1e-3 for c in cfgs),
          f"otomatik ayar acikken elle hiz yok sayiliyor, ayarlayici 1.0x'ten basliyor "
          f"({[c['timescale'] for c in cfgs]})")
    # Otomatik performans ayari KAPALIYKEN: elle secilen hiz birebir gonderilir.
    cfgs2, _, _ = run_speed_scenario(user_ts=2.5, auto_tune=False)
    check(all(abs(c["timescale"] - 2.5) < 1e-3 for c in cfgs2),
          f"otomatik ayar kapaliyken elle hiz 2.5 gonderiliyor "
          f"({[c['timescale'] for c in cfgs2]})")
    # Oyun hedefi uygulamadiysa (oyun 1x'te kaldi) ayar yeniden gonderilir.
    check(len(cfgs2) >= 2, f"oyun hedefi uygulamadiysa ayar tekrar gonderildi ({len(cfgs2)} CFG)")

    print("senaryo 5: hedef FPS ayari")
    # a) Ayarlayici kullanici secen hedefi referans alir: 46 FPS / hedef 45 -> rahat -> hiz artar.
    tu45 = AutoTuner(2, 10.0)
    for i in range(8):
        tu45.feed(46.0, 45.0, 1.0, 0.1, tu45.values, now=1000.0 + i)
    check(tu45.values[1] > 1.0,
          f"hedef 45 iken 46 FPS rahat sayildi ve oyun hizi artirildi ({tu45.values})")
    # b) Ayni olcum, hedef 60 iken kasma sayilir: hiz artmaz, karar araligi buyutulur.
    tu60 = AutoTuner(2, 10.0)
    for i in range(8):
        tu60.feed(46.0, 60.0, 1.0, 0.1, tu60.values, now=1000.0 + i)
    check(tu60.values[1] == 1.0,
          f"hedef 60 iken 46 FPS kasma sayildi, hiz artirilmadi ({tu60.values})")
    # c) Hub ayari paneldeki hedefi gercekten kullanir (mod 60 FPS bildiriyor olsa bile).
    _, _, i45 = run_speed_scenario(user_ts=4.0, auto_tune=True, target_fps="45", fps=46.0)
    check(abs(i45.target_fps - 45.0) < 1e-3,
          f"hub hedef FPS 45'i kullaniyor (bildirilen: {i45.target_fps})")
    _, _, iauto = run_speed_scenario(user_ts=4.0, auto_tune=True, target_fps="otomatik", fps=46.0)
    check(abs(iauto.target_fps - 60.0) < 1e-3,
          f"otomatik secimde oyuncunun kendi hedefi (60) kullaniliyor "
          f"(bildirilen: {iauto.target_fps})")

    print("senaryo 6: model silme ve mod basina beyin profilleri")
    md = hubmod.MODELS_DIR
    md.mkdir(parents=True, exist_ok=True)
    (md / "eski.pt").write_bytes(b"x")
    h.delete_model("eski")
    check(not (md / "eski.pt").exists(), "model dosyasi silindi")
    try:
        h.delete_model("olmayan")
        check(False, "olmayan model silinmemeliydi")
    except RuntimeError:
        check(True, "olmayan model icin anlamli hata verildi")
    profs = h.list_profiles()
    check(len(profs) == 8, f"8 mod profili listelendi (bulunan: {len(profs)})")
    check([p["slug"] for p in profs][:2] == ["kup", "gemi"], "profil adlari dogru (kup, gemi, ...)")
    check(all(not p["exists"] for p in profs), "henuz kayitli beyin profili yok")

    print("TUM TESTLER GECTI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
