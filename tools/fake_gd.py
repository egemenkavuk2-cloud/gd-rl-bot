"""Sahte Geometry Dash ortamı — trainer'ı oyun olmadan test etmek için.

Mod ile aynı protokolü ve gözlem formatını kullanır (küp modu, dikenler, practice/checkpoint).
    python tools/fake_gd.py --host 127.0.0.1 --port 8765 --seed 1
"""
from __future__ import annotations

import argparse
import math
import random
import select
import socket
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "trainer"))
import protocol as P  # noqa: E402

GW, GH, CELL, GX0, GY0, KOBJ, FLOOR = 32, 24, 15.0, -60.0, -180.0, 12, 90.0
C_SOLID, C_HAZARD, C_FLOOR = 1, 2, 64
N_SUB = 26                 # mod ile aynı alt tür sayısı (S_SOLID=0, S_HAZARD=2)
OBJ_FEAT = 5 + N_SUB + 1
VX, JUMP_V, GRAV = 1.3, 3.0, 0.06  # birim/tick


C_PORTAL = 16
CEIL = FLOOR + 270.0          # ship koridorunun tavanı
S_PORTAL_MODE = 19            # mod ile aynı alt tür numarası


class FakeLevel:
    """Dikenli küp bölümü; ship=True ise %40'tan sonra bloklardan engelli bir ship koridoru."""

    def __init__(self, seed: int, length: float = 5000, ship: bool = False, ship_at: float = 0.4):
        rng = random.Random(seed)
        self.length = length
        self.ship_x = length * ship_at if ship else float("inf")
        self.objs = []  # (x0, x1, y0, y1, cls)
        x = 350.0
        end_cube = min(length - 200, self.ship_x - 150)
        while x < end_cube:
            n = rng.choice([1, 1, 1, 2, 2, 3])
            for i in range(n):
                cx = x + i * 30
                self.objs.append((cx - 3, cx + 3, FLOOR, FLOOR + 12, C_HAZARD))
            if rng.random() < 0.25:  # bazen blok
                bx = x + n * 30 + rng.uniform(80, 120)
                self.objs.append((bx, bx + 30, FLOOR, FLOOR + 30, C_SOLID))
                x = bx + 30
            x += rng.uniform(170, 380)
        if ship:
            self.objs.append((self.ship_x - 10, self.ship_x + 10, FLOOR, CEIL, C_PORTAL))
            x = self.ship_x + 250
            while x < length - 150:
                gap = rng.uniform(FLOOR + 70, CEIL - 70)   # boşluğun merkezi
                half = 52.0                                # ~3,5 blok boşluk
                self.objs.append((x, x + 30, FLOOR, gap - half, C_SOLID))
                self.objs.append((x, x + 30, gap + half, CEIL, C_SOLID))
                x += rng.uniform(170, 260)
        self.objs.sort()


class Sim:
    def __init__(self, level: FakeLevel):
        self.L = level
        self.reset()
        self.checkpoints: list[tuple] = []

    def reset(self, state=None):
        if state:
            self.x, self.y, self.vy, self.ground = state
        else:
            self.x, self.y, self.vy, self.ground = 0.0, FLOOR + 15, 0.0, True
        self.dead = self.win = False

    @property
    def ship(self) -> bool:
        return self.x >= self.L.ship_x

    def state(self):
        return (self.x, self.y, self.vy, self.ground)

    def clearance(self):
        """Mod ile aynı: (tehlikeye boşluk, bloğa boşluk, öndeki ilk engele yatay mesafe)."""
        ch = cs = ca = 1e9
        for (x0, x1, y0, y1, c) in self.L.objs:
            if x1 < self.x - 200 or x0 > self.x + 400:
                continue
            gx = max(0.0, x0 - (self.x + 15), (self.x - 15) - x1)
            gy = max(0.0, y0 - (self.y + 15), (self.y - 15) - y1)
            gap = max(gx, gy)
            if c == C_HAZARD:
                ch = min(ch, gap)
            elif c == C_SOLID:
                cs = min(cs, gap)
            dx, dy0, dy1 = x0 - self.x, y0 - self.y, y1 - self.y
            if c in (C_HAZARD, C_SOLID) and dx > 15 and dy0 < 60 and dy1 > -60:
                ca = min(ca, dx - 15)
        return ch, cs, ca

    def step(self, hold: bool):
        if self.dead or self.win:
            return
        self.x += VX
        if self.ship:
            self.vy = max(-2.4, min(2.4, self.vy + (0.12 if hold else -0.10)))
            self.y += self.vy
            if self.y <= FLOOR + 15:
                self.y, self.vy = FLOOR + 15, max(0.0, self.vy)
            if self.y >= CEIL - 15:
                self.y, self.vy = CEIL - 15, min(0.0, self.vy)
            self.ground = self.y <= FLOOR + 15.01
        else:
            if hold and self.ground:
                self.vy, self.ground = JUMP_V, False
            self.vy -= GRAV
            ny = self.y + self.vy
            land = FLOOR + 15
            for (x0, x1, y0, y1, c) in self.L.objs:
                if c != C_SOLID or x1 < self.x - 15 or x0 > self.x + 15:
                    continue
                if self.y - 15 >= y1 - 1 and ny - 15 <= y1:
                    land = max(land, y1 + 15)
            if ny <= land and self.vy <= 0:
                ny, self.vy = land, 0.0
                self.ground = True
            else:
                self.ground = ny <= land + 0.01
            self.y = ny
        pr = (self.x - 15, self.x + 15, self.y - 15, self.y + 15)
        for (x0, x1, y0, y1, c) in self.L.objs:
            if x1 < pr[0] or x0 > pr[1] or c == C_PORTAL:
                continue
            inner = (pr[0] + 3, pr[1] - 3, pr[2] + 3, pr[3] - 3) if (c == C_SOLID and not self.ship) else pr
            if inner[0] < x1 and inner[1] > x0 and inner[2] < y1 and inner[3] > y0:
                self.dead = True
        if self.x >= self.L.length:
            self.win = True

    def obs(self, holding: bool, practice: bool, ep: int = 0, terminal: bool = False) -> bytes:
        """Aksiyon kuyruğu (son bayt) OLMADAN gözlem baytları."""
        px, py = self.x, self.y
        grid = np.zeros((GH, GW), np.uint8)

        def mark(x0, x1, y0, y1, bits):
            c0 = max(0, math.floor((x0 - GX0) / CELL)); c1 = min(GW - 1, math.floor((x1 - GX0 - 0.01) / CELL))
            r0 = max(0, math.floor((y0 - GY0) / CELL)); r1 = min(GH - 1, math.floor((y1 - GY0 - 0.01) / CELL))
            if c0 <= c1 and r0 <= r1:
                grid[r0:r1 + 1, c0:c1 + 1] |= bits

        if not self.ship:  # mod gibi: zemin sadece küp/robotta çizilir
            mark(GX0, GX0 + GW * CELL, GY0, FLOOR - py, C_FLOOR)
        near = []
        for (x0, x1, y0, y1, c) in self.L.objs:
            rx0, rx1, ry0, ry1 = x0 - px, x1 - px, y0 - py, y1 - py
            if rx1 < GX0 or rx0 > GX0 + GW * CELL:
                continue
            mark(rx0, rx1, ry0, ry1, c)
            if rx1 > -15:
                near.append((rx0, ry0, rx1 - rx0, ry1 - ry0, c))
        near.sort(key=lambda n: max(n[0], 0) + abs(n[1]) * 0.25)
        objf = []
        for i in range(KOBJ):
            f = [0.0] * OBJ_FEAT
            if i < len(near):
                dx, dy, w, h, c = near[i]
                f[:5] = [1, dx / 300, dy / 300, w / 60, h / 60]
                if c == C_PORTAL:
                    f[5 + S_PORTAL_MODE] = 1.0; f[5 + N_SUB] = 2 / 8
                else:
                    f[5 + (0 if c == C_SOLID else 2)] = 1.0
            objf += f
        portal_y = (FLOOR + CEIL) / 2 if self.ship else FLOOR + 15
        scal = [self.vy, (py - FLOOR) / 300, float(self.ground), 0, 0, 1.0,
                float(not self.ship), float(self.ship), 0, 0, 0, 0, 0, 0, float(holding), 0, 0, 0,
                min(1.2, px / self.L.length), (portal_y - py) / 300]
        cpx = max((x for x, _ in self.checkpoints), default=0.0)
        o = P.Obs(self.dead, self.win, holding, practice, px, py, self.L.length, min(100, px / self.L.length * 100),
                  len(self.checkpoints), cpx, np.array(scal, np.float32), np.array(objf, np.float32), grid,
                  ep, [x for x, _ in self.checkpoints] if terminal else [])
        return P.build_obs(o)[:-1]


class Conn:
    """Moddaki rlnet::Client gibi: tamponlu, bloklamayan okuma."""

    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.buf = bytearray()

    def send(self, t, p=b""):
        P.send_frame(self.sock, t, p)

    def _pop(self):
        if len(self.buf) < 5:
            return None
        n = struct.unpack_from("<I", self.buf)[0]
        if len(self.buf) < 4 + n:
            return None
        t, p = self.buf[4], bytes(self.buf[5:4 + n])
        del self.buf[:4 + n]
        return t, p

    def _pump(self, timeout):
        r, _, _ = select.select([self.sock], [], [], timeout)
        if r:
            d = self.sock.recv(1 << 20)
            if not d:
                raise P.ConnClosed()
            self.buf += d

    def poll(self):
        f = self._pop()
        if f is None:
            self._pump(0)
            f = self._pop()
        return f

    def recv(self):
        while True:
            f = self._pop()
            if f is not None:
                return f
            self._pump(1.0)


class LocalPolicy:
    """Ağırlık paketini (MSG_WEIGHTS) okuyup modun yaptığı gibi karar verir."""

    def __init__(self, blob: bytes):
        import torch
        from model import ActorCritic, DuelingQ
        ver, head, eps, fs, raw, gh, gw, ch, hid = struct.unpack_from("<IBfHHHHHH", blob, 0)
        off = struct.calcsize("<IBfHHHHHH")
        self.version, self.head, self.eps, self.fs, self.raw = ver, head, eps, fs, raw
        vd = fs * raw
        self.mean = np.frombuffer(blob, "<f4", vd, off); off += 4 * vd
        self.inv = np.frombuffer(blob, "<f4", vd, off); off += 4 * vd
        self.net = (ActorCritic if head == 0 else DuelingQ)(vd, gh, gw, ch, hid).eval()
        names = ["enc.conv.0", "enc.conv.2", "enc.conv.4", "enc.grid_fc.0", "enc.vec_fc.0", "enc.vec_fc.2", "enc.fuse.0"]
        names += ["actor"] if head == 0 else ["adv.0", "adv.2"]
        sd = self.net.state_dict()
        for nm in names:
            for suf in (".weight", ".bias"):
                t = sd[nm + suf]
                cnt = t.numel()
                t.copy_(torch.from_numpy(np.frombuffer(blob, "<f4", cnt, off).reshape(t.shape).copy()))
                off += 4 * cnt
        assert off == len(blob), "agirlik paketi boyutu uyusmuyor"
        self.torch = torch

    def act(self, stack, grid, deterministic):
        torch = self.torch
        x = np.clip((np.concatenate(stack) - self.mean) * self.inv, -5, 5).astype(np.float32)
        with torch.no_grad():
            v, g = torch.from_numpy(x)[None], torch.from_numpy(grid)[None]
            if self.head == 0:
                out = self.net(v, g)[0][0].numpy()
            else:
                h = self.net.enc(v, g)
                out = self.net.adv(h)[0].numpy()
        if self.head == 0:
            p1 = float(1 / (1 + np.exp(out[0] - out[1])))
            a = int(p1 > 0.5) if deterministic else int(random.random() < p1)
        else:
            a = random.randint(0, 1) if (not deterministic and random.random() < self.eps) else int(out[1] > out[0])
            p1 = float(a)
        return a, p1


# Simüle cihaz modelleri: (kare çizim ms, fizik adımı ms, karar ms)
DEVICES = {"yavas": (12.0, 0.08, 3.0), "hizli": (6.0, 0.03, 1.0), "pc": (3.0, 0.01, 0.4)}


def device_fps(dev, repeat, ts, heavy=1.0):
    R, Pm, D = dev
    tick_s = 240 * ts
    dec_s = tick_s / max(1, repeat)
    fps = max(1.0, min(60.0, (1000 - tick_s * Pm - dec_s * D) / (R * heavy)))
    return fps, dec_s * D, tick_s, dec_s


def run(host, port, seed, max_episodes, allow_local=True, device=None, heavy_after=None, ship=False, ship_at=0.4):
    lvl = FakeLevel(seed, ship=ship, ship_at=ship_at)
    sim = Sim(lvl)
    c = Conn(host, port)
    c.send(P.MSG_HELLO, P.build_hello(99, 1000 + seed, lvl.length, f"Fake Level {seed}"))
    cfg = {"repeat": 3, "practice": False, "cp_spacing": 0.0, "local": False, "deterministic": False}
    policy = None
    stack: list = []
    holding, tick, episodes, ep = False, 0, 0, 0
    pending = None  # (mode, drop, target)
    bad_cp: list = []
    stats = {"local": 0, "sync": 0, "weights": 0, "perf": 0}
    import time as _time
    t_begin = last_perf = _time.time()

    def misc(t, p):
        nonlocal policy
        if t == P.MSG_CFG:
            cfg.update(P.parse_cfg(p))
            if not cfg["practice"]:
                sim.checkpoints.clear()
        elif t == P.MSG_WEIGHTS:
            policy = LocalPolicy(p)
            stats["weights"] += 1

    def obs(terminal):
        raw_bytes = sim.obs(holding, cfg["practice"], ep, terminal)
        o = P.parse_obs(raw_bytes + b"\x00")
        fs = policy.fs if policy else 1
        if len(stack) != fs:
            stack[:] = [o.vec] * fs
        else:
            stack.pop(0); stack.append(o.vec)
        return raw_bytes, o

    def exchange(terminal):
        nonlocal pending
        rb, _ = obs(terminal)
        c.send(P.MSG_OBS, rb + b"\x00")
        stats["sync"] += 1
        while True:
            t, p = c.recv()
            if t == P.MSG_ACT:
                return p[0]
            if t == P.MSG_RESET:
                pending = P.parse_reset(p)
                return None
            misc(t, p)

    while max_episodes <= 0 or episodes < max_episodes:
        # saniyede bir performans ölçümü (gerçek modda rlFrame içinde)
        if device is not None and _time.time() - last_perf >= 1.0:
            last_perf = _time.time()
            heavy = 2.5 if (heavy_after and heavy_after[0] <= last_perf - t_begin < heavy_after[1]) else 1.0
            fps, bot_ms, ticks, decs = device_fps(DEVICES[device], cfg["repeat"], cfg.get("timescale", 1.0), heavy)
            c.send(P.MSG_PERF, P.build_perf(P.Perf(fps, 60.0, bot_ms, ticks, decs, cfg.get("timescale", 1.0),
                                                   cfg["repeat"], 1000 / fps, False)))
            stats["perf"] += 1
        # bekleyen mesajlar (modda her kare)
        while True:
            f = c.poll()
            if f is None:
                break
            if f[0] == P.MSG_RESET:
                pending = P.parse_reset(f[1])
            else:
                misc(*f)
        if (sim.dead or sim.win) and pending is None:
            exchange(True)
            if pending is None:
                pending = (0, P.NO_INDEX, 0)
        if pending is not None:
            mode, drop, target = pending
            pending = None
            if cfg["practice"] and drop != P.NO_INDEX and drop < len(sim.checkpoints):
                bad_cp.append(sim.checkpoints[drop][0])
                sim.checkpoints.pop(drop)
            if cfg["practice"] and mode == 2 and target < len(sim.checkpoints):
                sim.reset(sim.checkpoints[target][1])
            elif cfg["practice"] and mode == 1 and sim.checkpoints:
                sim.reset(sim.checkpoints[-1][1])
            else:
                sim.reset(None)
            holding, tick = False, 0
            stack.clear()
            ep = (ep + 1) & 0xFFFF
            episodes += 1
            continue
        if tick % cfg["repeat"] == 0:
            if allow_local and cfg["local"] and policy is not None:
                rb, o = obs(False)
                if len(o.vec) != policy.raw:
                    a = exchange(False)
                else:
                    a, p1 = policy.act(stack, o.grid, cfg["deterministic"])
                    c.send(P.MSG_OBS, rb + struct.pack("<BBf", 1, a, p1))
                    stats["local"] += 1
                if a is not None:
                    holding = bool(a)
            else:
                a = exchange(False)
                if a is not None:
                    holding = bool(a)
            if pending is not None:
                continue
        sim.step(holding)
        tick += 1
        if cfg["practice"] and cfg["cp_spacing"] > 0 and not sim.dead and tick > 120:
            last = max((x for x, _ in sim.checkpoints), default=0.0)
            if sim.x > last + cfg["cp_spacing"]:
                ch, cs, ca = sim.clearance()
                safe = (ch > 45 and cs > 45 and ca > 120) if sim.ship else (sim.ground and ch > 20)
                if safe and not any(abs(sim.x - b) < 90 for b in bad_cp):
                    sim.checkpoints.append((sim.x, sim.state()))
    print("istatistik:", stats, flush=True)
    c.sock.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--no-local", action="store_true", help="yerel karar vermeyi kapat (eski senkron mod)")
    ap.add_argument("--device", choices=list(DEVICES), default=None, help="FPS ölçümü gönder (otomatik ayar testi)")
    ap.add_argument("--heavy", default=None, help="ağır bölge, saniye aralığı: '60,100'")
    ap.add_argument("--ship", action="store_true", help="ship koridoru ekle")
    ap.add_argument("--ship-at", type=float, default=0.4, help="ship'in başladığı yer (0-1)")
    a = ap.parse_args()
    hv = tuple(float(x) for x in a.heavy.split(",")) if a.heavy else None
    run(a.host, a.port, a.seed, a.episodes, allow_local=not a.no_local, device=a.device, heavy_after=hv, ship=a.ship, ship_at=a.ship_at)
