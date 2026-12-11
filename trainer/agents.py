"""RL ajanları.

PPO  : asenkron aktör-öğrenen. Env thread'leri CPU'daki 'act_model' kopyasıyla karar verir,
       öğrenen thread rollout dolunca günceller -> güncelleme sırasında oyun donmaz.
       GAE, clip, değer clip, avantaj norm., ödül norm., entropi azaltma, KL ile erken durdurma,
       ortogonal init, grad clip, gözlem normalizasyonu.
DQN  : Double DQN + Dueling + Prioritized Replay + n-step + soft target (Rainbow-lite).
"""
from __future__ import annotations

import copy
import math
import struct
import threading
import time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn.functional as F

from model import ActorCritic, DuelingQ, RunningMeanStd


def pick_device(name: str) -> torch.device:
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


class BaseAgent:
    algo = "base"

    def __init__(self, cfg, vec_dim: int, gh: int, gw: int):
        self.cfg = cfg
        self.vec_dim, self.gh, self.gw = vec_dim, gh, gw
        self.device = pick_device(cfg["device"])
        self.obs_rms = RunningMeanStd(vec_dim)
        self.rms_lock = threading.Lock()
        self.act_lock = threading.Lock()
        self.env_steps = 0
        self.updates = 0
        self.weights_version = 1
        self._blob = (0, b"")
        # 0 = cfg["rollout_steps"] kullan; mod başına beyinlerde daha küçük eşik konabilir
        self.min_rollout = 0
        # yapıyı belirleyen ayarlar oluşturma anında sabitlenir (UI'dan değişse bile)
        self.fixed = {k: cfg[k] for k in ("algo", "hidden", "conv_ch", "frame_stack", "n_step", "buffer_size")}

    # ---- gözlem
    def preprocess(self, vec: np.ndarray, train: bool) -> np.ndarray:
        with self.rms_lock:
            if train:
                self.obs_rms.update(vec)
            return self.obs_rms.normalize(vec)

    def _infer(self, model, obs):
        vec, grid = obs
        with self.act_lock, torch.no_grad():
            return model(torch.from_numpy(vec)[None], torch.from_numpy(grid)[None])

    def _sync_act_model(self):
        sd = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
        with self.act_lock:
            self.act_model.load_state_dict(sd)
            self.weights_version += 1

    # ---- moda gönderilen ağırlıklar (oyun içinde karar vermek için)
    HEAD_PPO, HEAD_DQN = 0, 1

    def _head_tensors(self, sd) -> list:
        raise NotImplementedError

    def epsilon(self) -> float:
        return 0.0

    def value(self, obs) -> float:
        """Gözlemin V(s) değeri (oyun modu değişiminde bootstrap için kullanılır)."""
        out = self._infer(self.act_model, obs)
        if self.algo == "dqn":
            return float(np.asarray(out[0]).reshape(-1).max())
        return float(np.asarray(out[1]).reshape(-1)[0])

    def weights_blob(self) -> tuple[int, bytes]:
        """(sürüm, ikili veri). Format mod/src/nn.hpp ile birebir aynı olmalı."""
        with self.act_lock:
            ver = self.weights_version
            if self._blob[0] == ver:
                return self._blob
            sd = {k: v.detach().numpy().astype("<f4") for k, v in self.act_model.state_dict().items()}
        with self.rms_lock:
            mean = self.obs_rms.mean.astype("<f4")
            inv_std = (1.0 / np.sqrt(self.obs_rms.var + 1e-8)).astype("<f4")
        fs = self.fixed["frame_stack"]
        head = self.HEAD_DQN if self.algo == "dqn" else self.HEAD_PPO
        parts = [struct.pack("<IBfHHHHHH", ver, head, float(self.epsilon()), fs, self.vec_dim // fs,
                             self.gh, self.gw, self.fixed["conv_ch"], self.fixed["hidden"]),
                 mean.tobytes(), inv_std.tobytes()]
        order = ["enc.conv.0", "enc.conv.2", "enc.conv.4", "enc.grid_fc.0", "enc.vec_fc.0", "enc.vec_fc.2", "enc.fuse.0"]
        order += self._head_tensors(sd)
        for name in order:
            parts.append(sd[name + ".weight"].tobytes())
            parts.append(sd[name + ".bias"].tobytes())
        blob = (ver, b"".join(parts))
        self._blob = blob
        return blob

    def drop_env(self, env_id):
        pass

    def backpressure(self) -> bool:
        """True ise env thread'leri öğrenen yetişene kadar beklemeli."""
        return False

    def meta(self):
        return {**self.fixed, "algo": self.algo, "vec_dim": self.vec_dim, "gh": self.gh, "gw": self.gw}


# =============================================================================== PPO
class PPOAgent(BaseAgent):
    algo = "ppo"

    def __init__(self, cfg, vec_dim, gh, gw):
        super().__init__(cfg, vec_dim, gh, gw)
        self.model = ActorCritic(vec_dim, gh, gw, cfg["conv_ch"], cfg["hidden"]).to(self.device)
        self.act_model = copy.deepcopy(self.model).cpu().eval()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg["lr"], eps=1e-5)
        self.lock = threading.Lock()
        self.buf: dict = defaultdict(list)
        self.boot: dict = {}
        self.n_pending = 0
        self.ret_rms = RunningMeanStd(1)
        self.ret_acc: dict = defaultdict(float)
        self.dropped = 0  # öğrenen yetişemediği için atılan geçişler (son güncellemeden beri)

    def _head_tensors(self, sd):
        return ["actor"]

    def act(self, obs, deterministic=False):
        logits, v = self._infer(self.act_model, obs)
        probs = torch.softmax(logits[0], -1).numpy()
        a = int(np.argmax(probs)) if deterministic else int(np.random.random() < probs[1])
        return a, {"logp": float(np.log(max(probs[a], 1e-8))), "p1": float(probs[1]), "v": float(v[0])}

    def observe(self, env_id, obs, a, extra, r, done, trunc, next_obs):
        gamma = self.cfg["gamma"]
        if self.cfg["reward_norm"]:
            acc = self.ret_acc[env_id] * gamma + r
            self.ret_acc[env_id] = 0.0 if (done or trunc) else acc
            with self.rms_lock:
                self.ret_rms.update(np.array([[acc]]))
                std = math.sqrt(float(self.ret_rms.var[0]) + 1e-8)
            r = float(np.clip(r / std, -10, 10))
        if trunc and not done:  # zaman aşımı: değer ile bootstrap
            _, v = self._infer(self.act_model, next_obs)
            r += gamma * float(v[0])
            done = True
        with self.lock:
            # öğrenen yetişemiyorsa oyunu dondurmak yerine fazla veriyi at (yavaş cihazlarda akıcı oyun)
            if self.n_pending >= int(self.cfg["rollout_steps"] * 2.0):
                self.env_steps += 1
                self.dropped += 1
                return
            self.buf[env_id].append((obs[0], obs[1], a, extra["logp"], r, done, int(extra.get("mode", 0))))
            self.boot[env_id] = None if done else next_obs
            self.n_pending += 1
            self.env_steps += 1

    def backpressure(self) -> bool:
        return False  # PPO beklemez; fazla veri observe() içinde atılır

    def drop_env(self, env_id):
        with self.lock:
            self.n_pending -= len(self.buf.pop(env_id, []))
            self.boot.pop(env_id, None)

    def _values(self, vecs, grids):
        out = []
        with torch.no_grad():
            for i in range(0, len(vecs), 2048):
                v = torch.from_numpy(vecs[i:i + 2048]).to(self.device)
                g = torch.from_numpy(grids[i:i + 2048]).to(self.device)
                out.append(self.model(v, g)[1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def learner_step(self):
        c = self.cfg
        need = int(self.min_rollout or c["rollout_steps"])
        if self.n_pending < need:
            time.sleep(0.02)
            return None
        with self.lock:
            segs = [(list(tr), self.boot.get(e)) for e, tr in self.buf.items() if tr]
            self.buf.clear()
            self.n_pending = 0
            dropped, self.dropped = self.dropped, 0
        t0 = time.time()
        gamma, lam = c["gamma"], c["gae_lambda"]
        V, G, A, LP, ADV, RET, MD = [], [], [], [], [], [], []
        for tr, boot in segs:
            vecs = np.stack([t[0] for t in tr]); grids = np.stack([t[1] for t in tr])
            acts = np.array([t[2] for t in tr]); logps = np.array([t[3] for t in tr], np.float32)
            rews = np.array([t[4] for t in tr], np.float32); dones = np.array([t[5] for t in tr], np.float32)
            MD.append(np.array([t[6] for t in tr], np.int64))
            values = self._values(vecs, grids)
            last_v = 0.0
            if boot is not None and not dones[-1]:
                last_v = float(self._values(boot[0][None], boot[1][None])[0])
            adv = np.zeros_like(rews); gae = 0.0
            for t in reversed(range(len(tr))):
                nv = last_v if t == len(tr) - 1 else values[t + 1]
                nonterm = 1.0 - dones[t]
                delta = rews[t] + gamma * nv * nonterm - values[t]
                gae = delta + gamma * lam * nonterm * gae
                adv[t] = gae
            V.append(vecs); G.append(grids); A.append(acts); LP.append(logps); ADV.append(adv); RET.append(adv + values)
        vecs = torch.from_numpy(np.concatenate(V)).to(self.device)
        grids = torch.from_numpy(np.concatenate(G)).to(self.device)
        acts = torch.from_numpy(np.concatenate(A)).long().to(self.device)
        old_lp = torch.from_numpy(np.concatenate(LP)).to(self.device)
        advs = torch.from_numpy(np.concatenate(ADV)).to(self.device)
        rets = torch.from_numpy(np.concatenate(RET)).to(self.device)
        old_v = rets - advs
        n = len(acts)
        advs_n = (advs - advs.mean()) / (advs.std() + 1e-8)  # tüm batch üzerinde normalize
        # seyrek oyun modlarına (ör. ship) daha güçlü keşif: entropi ağırlığı ~ 1/sqrt(sıklık)
        modes = np.concatenate(MD)
        cnt = np.bincount(modes, minlength=8).astype(np.float64)
        present = max(1, int((cnt > 0).sum()))
        wm = np.sqrt(n / (present * np.maximum(cnt, 1)))[modes]
        wm = np.clip(wm, 1.0, max(1.0, float(c.get("mode_explore", 3.0))))
        ent_w = torch.from_numpy(wm.astype(np.float32)).to(self.device)
        mode_frac = {int(m): round(float(cnt[m] / n), 3) for m in np.nonzero(cnt)[0]}

        frac = min(1.0, self.env_steps / max(1, c["ent_anneal_steps"])) if c["ent_anneal_steps"] else 1.0
        ent_coef = c["ent_coef"] + (c["ent_final"] - c["ent_coef"]) * frac
        for g in self.opt.param_groups:
            g["lr"] = c["lr"]

        stats = defaultdict(list)
        stop = False
        mb = min(c["minibatch"], n)
        for _ in range(c["epochs"]):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, mb):
                idx = perm[i:i + mb]
                if len(idx) < max(8, mb // 4):  # çok küçük artık minibatch'i atla
                    continue
                logits, v = self.model(vecs[idx], grids[idx])
                logp_all = torch.log_softmax(logits, -1)
                lp = logp_all.gather(1, acts[idx, None]).squeeze(1)
                ent_s = -(logp_all.exp() * logp_all).sum(-1)
                ent = ent_s.mean()
                ent_bonus = (ent_w[idx] * ent_s).mean()
                ratio = (lp - old_lp[idx]).exp()
                adv = advs_n[idx]
                pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - c["clip"], 1 + c["clip"])).mean()
                v_clip = old_v[idx] + (v - old_v[idx]).clamp(-c["clip"] * 10, c["clip"] * 10)
                vl = 0.5 * torch.max((v - rets[idx]) ** 2, (v_clip - rets[idx]) ** 2).mean()
                loss = pg + c["vf_coef"] * vl - ent_coef * ent_bonus
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), c["max_grad_norm"])
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (lp - old_lp[idx])).mean().item()
                    stats["kl"].append(kl)
                    stats["clipfrac"].append(((ratio - 1).abs() > c["clip"]).float().mean().item())
                stats["pg_loss"].append(pg.item()); stats["v_loss"].append(vl.item()); stats["entropy"].append(ent.item())
                if c["target_kl"] and kl > 1.5 * c["target_kl"]:
                    stop = True
                    break
            if stop:
                break
        self.updates += 1
        self._sync_act_model()
        ev = 1 - torch.var(rets - old_v) / (torch.var(rets) + 1e-8)
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out.update(batch=n, ent_coef=ent_coef, expl_var=float(ev), update_sec=time.time() - t0, early_stop=stop,
                   dropped=dropped, modes=mode_frac)
        return out

    def state_dict(self):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "obs_rms": self.obs_rms.state(),
                "ret_rms": self.ret_rms.state(), "env_steps": self.env_steps, "updates": self.updates}

    def load_state_dict(self, s):
        self.model.load_state_dict(s["model"])
        try:
            self.opt.load_state_dict(s["opt"])
        except Exception:
            pass
        self.obs_rms.load(s["obs_rms"])
        if "ret_rms" in s:
            self.ret_rms.load(s["ret_rms"])
        self.env_steps, self.updates = s.get("env_steps", 0), s.get("updates", 0)
        self._sync_act_model()


# =============================================================================== DQN
class PERBuffer:
    """Prioritized replay; vektörleştirilmiş toplam ağacı (sum tree)."""

    def __init__(self, n: int, vec_dim: int, gh: int, gw: int):
        self.n = n
        self.cap = 1 << (n - 1).bit_length()
        self.depth = self.cap.bit_length() - 1
        self.tree = np.zeros(2 * self.cap, np.float64)
        self.vec = np.zeros((n, vec_dim), np.float32); self.nvec = np.zeros((n, vec_dim), np.float32)
        self.grid = np.zeros((n, gh, gw), np.uint8); self.ngrid = np.zeros((n, gh, gw), np.uint8)
        self.act = np.zeros(n, np.int64); self.rew = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.float32); self.disc = np.zeros(n, np.float32)
        self.ptr = 0; self.size = 0; self.max_p = 1.0
        self.lock = threading.Lock()

    def _set(self, idx: np.ndarray, p: np.ndarray):
        leaf = idx + self.cap
        self.tree[leaf] = p
        node = np.unique(leaf // 2)
        while node.size and node[0] >= 1:
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            if node[0] == 1:
                break
            node = np.unique(node // 2)

    def add(self, obs, a, R, nobs, done, disc, alpha):
        with self.lock:
            i = self.ptr
            self.vec[i], self.grid[i] = obs; self.nvec[i], self.ngrid[i] = nobs
            self.act[i], self.rew[i], self.done[i], self.disc[i] = a, R, done, disc
            self._set(np.array([i]), np.array([self.max_p ** alpha]))
            self.ptr = (i + 1) % self.n; self.size = min(self.size + 1, self.n)

    def sample(self, b: int, beta: float):
        with self.lock:
            total = self.tree[1]
            v = (np.arange(b) + np.random.random(b)) / b * total
            idx = np.ones(b, np.int64)
            for _ in range(self.depth):
                left = 2 * idx
                go_right = v > self.tree[left]
                v = np.where(go_right, v - self.tree[left], v)
                idx = left + go_right
            idx = np.minimum(idx - self.cap, self.size - 1)
            p = self.tree[idx + self.cap] / total
            w = (self.size * np.maximum(p, 1e-12)) ** (-beta)
            w /= w.max()
            batch = (self.vec[idx], self.grid[idx], self.act[idx], self.rew[idx],
                     self.nvec[idx], self.ngrid[idx], self.done[idx], self.disc[idx])
            return idx, [x.copy() for x in batch], w.astype(np.float32)

    def update(self, idx, td, alpha):
        p = (np.abs(td) + 1e-3)
        with self.lock:
            self.max_p = max(self.max_p, float(p.max()))
            self._set(idx, p ** alpha)


class DQNAgent(BaseAgent):
    algo = "dqn"

    def __init__(self, cfg, vec_dim, gh, gw):
        super().__init__(cfg, vec_dim, gh, gw)
        self.model = DuelingQ(vec_dim, gh, gw, cfg["conv_ch"], cfg["hidden"]).to(self.device)
        self.target = copy.deepcopy(self.model).eval()
        self.act_model = copy.deepcopy(self.model).cpu().eval()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg["dqn_lr"], eps=1.5e-4)
        self.buf = PERBuffer(cfg["buffer_size"], vec_dim, gh, gw)
        self.n_step = self.fixed["n_step"]
        self.nq: dict = defaultdict(deque)
        self.step_lock = threading.Lock()

    def _head_tensors(self, sd):
        return ["adv.0", "adv.2"]

    def epsilon(self):
        c = self.cfg
        f = min(1.0, self.env_steps / max(1, c["eps_decay_steps"]))
        return c["eps_start"] + (c["eps_end"] - c["eps_start"]) * f

    def preprocess(self, vec, train):
        # obs istatistiklerini öğrenme başlayınca dondur (replay'deki eski örnekler tutarlı kalsın)
        if self.env_steps >= self.cfg["learning_starts"]:
            self.obs_rms.frozen = True
        return super().preprocess(vec, train)

    def act(self, obs, deterministic=False):
        q = self._infer(self.act_model, obs)[0].numpy()
        eps = 0.0 if deterministic else self.epsilon()
        a = int(np.random.randint(2)) if np.random.random() < eps else int(np.argmax(q))
        return a, {"q0": float(q[0]), "q1": float(q[1]), "eps": eps}

    def _emit(self, q: deque, next_obs, done: bool):
        """q[0] için n-step geçişi üret (q uzunluğu <= n_step)."""
        gamma = self.cfg["gamma"]
        R = sum((gamma ** k) * r for k, (_, _, r) in enumerate(q))
        obs, a, _ = q[0]
        self.buf.add(obs, a, R, next_obs, float(done), gamma ** len(q), self.cfg["per_alpha"])

    def observe(self, env_id, obs, a, extra, r, done, trunc, next_obs):
        q = self.nq[env_id]
        q.append((obs, a, r))
        with self.step_lock:
            self.env_steps += 1
        if done or trunc:  # trunc'ta done=False -> hedefte bootstrap yapılır
            while q:
                self._emit(q, next_obs, done)
                q.popleft()
        elif len(q) >= self.n_step:
            self._emit(q, next_obs, False)
            q.popleft()

    def drop_env(self, env_id):
        self.nq.pop(env_id, None)

    def backpressure(self) -> bool:
        # öğrenen replay oranının çok gerisinde kalırsa env'leri yavaşlat
        c = self.cfg
        if self.buf.size < c["learning_starts"]:
            return False
        return self.updates + 2000 < c["replay_ratio"] * (self.env_steps - c["learning_starts"])

    def learner_step(self):
        c = self.cfg
        ready = self.buf.size >= c["learning_starts"]
        budget = c["replay_ratio"] * (self.env_steps - c["learning_starts"])
        if not ready or self.updates >= budget:
            time.sleep(0.005)
            return None
        beta = c["per_beta0"] + (1 - c["per_beta0"]) * min(1.0, self.env_steps / max(1, c["eps_decay_steps"] * 3))
        idx, (v, g, a, r, nv, ng, d, disc), w = self.buf.sample(c["batch_size"], beta)
        dev = self.device
        v, g, nv, ng = (torch.from_numpy(x).to(dev) for x in (v, g, nv, ng))
        a = torch.from_numpy(a).to(dev); r = torch.from_numpy(r).to(dev)
        d = torch.from_numpy(d).to(dev); disc = torch.from_numpy(disc).to(dev); w = torch.from_numpy(w).to(dev)
        for gp in self.opt.param_groups:
            gp["lr"] = c["dqn_lr"]
        with torch.no_grad():
            na = self.model(nv, ng).argmax(1, keepdim=True)          # Double DQN: seçim online
            nq = self.target(nv, ng).gather(1, na).squeeze(1)        # değer hedef ağdan
            y = r + disc * (1 - d) * nq
        q = self.model(v, g).gather(1, a[:, None]).squeeze(1)
        td = y - q
        loss = (w * F.smooth_l1_loss(q, y, reduction="none")).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.opt.step()
        self.buf.update(idx, td.detach().cpu().numpy(), c["per_alpha"])
        tau = c["target_tau"]
        with torch.no_grad():
            for tp, p in zip(self.target.parameters(), self.model.parameters()):
                tp.mul_(1 - tau).add_(p, alpha=tau)
        self.updates += 1
        if self.updates % 50 == 0:
            self._sync_act_model()
        return {"loss": loss.item(), "q_mean": q.mean().item(), "td_abs": td.abs().mean().item(),
                "eps": self.epsilon(), "beta": beta, "buffer": self.buf.size}

    def state_dict(self):
        return {"model": self.model.state_dict(), "target": self.target.state_dict(), "opt": self.opt.state_dict(),
                "obs_rms": self.obs_rms.state(), "env_steps": self.env_steps, "updates": self.updates}

    def load_state_dict(self, s):
        self.model.load_state_dict(s["model"])
        self.target.load_state_dict(s.get("target", s["model"]))
        try:
            self.opt.load_state_dict(s["opt"])
        except Exception:
            pass
        self.obs_rms.load(s["obs_rms"])
        self.env_steps, self.updates = s.get("env_steps", 0), s.get("updates", 0)
        # replay buffer kaydedilmez: yeniden ısınma gerekir
        self.updates = int(self.cfg["replay_ratio"] * max(0, self.env_steps - self.cfg["learning_starts"]))
        self._sync_act_model()


def make_agent(cfg, vec_dim, gh, gw) -> BaseAgent:
    return (DQNAgent if cfg["algo"] == "dqn" else PPOAgent)(cfg, vec_dim, gh, gw)


def migrate_agent(old: BaseAgent, new_raw: int, n_obj: int) -> BaseAgent:
    """Gözleme yeni skaler(ler) eklendiyse eğitilmiş modeli kaybetmeden genişlet.
    Yeni skalerler eski skalerlerin sonuna (obje listesinden önce) eklenmiş sayılır; ağın ilk katmanında
    bu girişlerin ağırlıkları 0 başlar, yani model başta eskisi gibi davranır ve yeni bilgiyi zamanla öğrenir."""
    fs = old.fixed["frame_stack"]
    old_raw = old.vec_dim // fs
    old_s, new_s = old_raw - n_obj, new_raw - n_obj
    if new_raw <= old_raw or old_s <= 0 or new_s <= old_s:
        raise RuntimeError(f"model genişletilemez ({old_raw} -> {new_raw})")
    k = new_s - old_s
    idx = []  # eski giriş i -> yeni giriş
    for f in range(fs):
        for i in range(old_raw):
            idx.append(f * new_raw + (i if i < old_s else i + k))
    idx = np.array(idx)
    new = make_agent(old.cfg, new_raw * fs, old.gh, old.gw)
    new.fixed = dict(old.fixed)

    def expand_sd(sd):
        sd = {kk: v.clone() for kk, v in sd.items()}
        w = sd["enc.vec_fc.0.weight"]
        nw = torch.zeros(w.shape[0], new_raw * fs, dtype=w.dtype)
        nw[:, torch.from_numpy(idx)] = w
        sd["enc.vec_fc.0.weight"] = nw
        return sd

    new.model.load_state_dict(expand_sd(old.model.state_dict()))
    if hasattr(old, "target"):
        new.target.load_state_dict(expand_sd(old.target.state_dict()))
    m, v = np.zeros(new_raw * fs), np.ones(new_raw * fs)
    m[idx], v[idx] = old.obs_rms.mean, old.obs_rms.var
    new.obs_rms.mean, new.obs_rms.var, new.obs_rms.count = m, v, old.obs_rms.count
    new.obs_rms.frozen = old.obs_rms.frozen
    if hasattr(old, "ret_rms"):
        new.ret_rms = old.ret_rms
    new.env_steps, new.updates = old.env_steps, old.updates
    new.weights_version = old.weights_version + 1
    new._sync_act_model()
    return new
