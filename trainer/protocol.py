"""Mod <-> trainer ikili protokolü.

Çerçeve: [u32 len][u8 type][payload]  (len = 1 + len(payload)), little-endian.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field

import numpy as np

PROTO_VERSION = 4

MSG_HELLO = 1
MSG_OBS = 2
MSG_ACT = 10
MSG_RESET = 11
MSG_CFG = 12
MSG_TEXT = 13
MSG_PING = 14
MSG_WEIGHTS = 15
MSG_PERF = 16

NO_INDEX = 0xFFFF

PLATFORMS = {1: "Android", 2: "Windows", 3: "macOS", 4: "Diğer", 99: "Sahte env"}


class ConnClosed(Exception):
    pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnClosed()
        buf += chunk
    return bytes(buf)


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    (length,) = struct.unpack("<I", _recv_exact(sock, 4))
    if length == 0 or length > (1 << 24):
        raise ConnClosed()
    data = _recv_exact(sock, length)
    return data[0], data[1:]


def send_frame(sock: socket.socket, mtype: int, payload: bytes = b"") -> None:
    sock.sendall(struct.pack("<IB", len(payload) + 1, mtype) + payload)


# ------------------------------------------------------------------ mesajlar
@dataclass
class Hello:
    version: int
    platform: str
    level_id: int
    level_length: float
    level_name: str


def parse_hello(p: bytes) -> Hello:
    ver, plat, lid, length = struct.unpack_from("<HBif", p, 0)
    off = struct.calcsize("<HBif")
    (n,) = struct.unpack_from("<H", p, off)
    name = p[off + 2: off + 2 + n].decode("utf-8", "replace")
    return Hello(ver, PLATFORMS.get(plat, "?"), lid, length, name)


def build_hello(platform: int, level_id: int, length: float, name: str) -> bytes:
    nb = name.encode()
    return struct.pack("<HBif", PROTO_VERSION, platform, level_id, length) + struct.pack("<H", len(nb)) + nb


@dataclass
class Obs:
    dead: bool
    win: bool
    holding: bool
    practice: bool
    x: float
    y: float
    level_length: float
    percent: float
    cp_count: int
    cp_x: float
    scalars: np.ndarray   # float32
    objects: np.ndarray   # float32
    grid: np.ndarray      # uint8 [GH, GW], bit maskesi
    ep: int = 0                       # modun bölüm sayacı (eski bölümden kalan gözlemleri ayırmak için)
    cp_list: list = field(default_factory=list)   # checkpoint x'leri (sadece terminal gözlemde dolu)
    action: int | None = None         # yerel çıkarımda modun seçtiği aksiyon
    p1: float = 0.5                   # yerel çıkarımda "bas" olasılığı

    @property
    def vec(self) -> np.ndarray:
        return np.concatenate([self.scalars, self.objects]).astype(np.float32)

    @property
    def local(self) -> bool:
        return self.action is not None


_HEAD = struct.Struct("<BHffffHf")


def parse_obs(p: bytes) -> Obs:
    flags, ep, x, y, length, pct, cpn, cpx = _HEAD.unpack_from(p, 0)
    off = _HEAD.size
    (ns,) = struct.unpack_from("<H", p, off); off += 2
    scal = np.frombuffer(p, dtype="<f4", count=ns, offset=off).copy(); off += 4 * ns
    (no,) = struct.unpack_from("<H", p, off); off += 2
    objs = np.frombuffer(p, dtype="<f4", count=no, offset=off).copy(); off += 4 * no
    gw, gh = p[off], p[off + 1]; off += 2
    grid = np.frombuffer(p, dtype=np.uint8, count=gw * gh, offset=off).reshape(gh, gw).copy(); off += gw * gh
    (ncp,) = struct.unpack_from("<H", p, off); off += 2
    cps = np.frombuffer(p, dtype="<f4", count=ncp, offset=off).astype(float).tolist(); off += 4 * ncp
    action, p1 = None, 0.5
    if off < len(p) and p[off]:
        action, p1 = struct.unpack_from("<Bf", p, off + 1)
    return Obs(bool(flags & 1), bool(flags & 2), bool(flags & 4), bool(flags & 8),
               x, y, length, pct, cpn, cpx, scal, objs, grid, ep, cps, action, p1)


def build_obs(o: Obs) -> bytes:
    flags = (1 if o.dead else 0) | (2 if o.win else 0) | (4 if o.holding else 0) | (8 if o.practice else 0)
    gh, gw = o.grid.shape
    out = (_HEAD.pack(flags, o.ep & 0xFFFF, o.x, o.y, o.level_length, o.percent, o.cp_count, o.cp_x)
           + struct.pack("<H", len(o.scalars)) + o.scalars.astype("<f4").tobytes()
           + struct.pack("<H", len(o.objects)) + o.objects.astype("<f4").tobytes()
           + bytes([gw, gh]) + o.grid.astype(np.uint8).tobytes()
           + struct.pack("<H", len(o.cp_list)) + np.asarray(o.cp_list, "<f4").tobytes())
    if o.action is not None:
        out += struct.pack("<BBf", 1, o.action, o.p1)
    else:
        out += b"\x00"
    return out


def build_act(a: int) -> bytes:
    return struct.pack("<B", 1 if a else 0)


def build_reset(mode: int, drop_index: int = NO_INDEX, target: int = 0) -> bytes:
    """mode: 0 = baştan, 1 = son checkpoint, 2 = target sıradaki checkpoint.
    drop_index: başlatmadan önce silinecek checkpoint'in sırası (NO_INDEX = yok)."""
    return struct.pack("<BBHH", mode, 0, drop_index, target)


def parse_reset(p: bytes) -> tuple[int, int, int]:
    mode, _, drop, target = struct.unpack_from("<BBHH", p, 0)
    return mode, drop, target


_CFG = struct.Struct("<HfBfBBB")


def build_cfg(repeat: int, timescale: float, practice: bool, cp_spacing: float,
              local: bool = False, deterministic: bool = False, fast_render: bool = False) -> bytes:
    return _CFG.pack(int(repeat), float(timescale), 1 if practice else 0, float(cp_spacing),
                     1 if local else 0, 1 if deterministic else 0, 1 if fast_render else 0)


def parse_cfg(p: bytes) -> dict:
    r, ts, pr, cp, loc, det, fast = _CFG.unpack_from(p, 0)
    return {"repeat": r, "timescale": ts, "practice": bool(pr), "cp_spacing": cp,
            "local": bool(loc), "deterministic": bool(det), "fast_render": bool(fast)}


_PERF = struct.Struct("<ffffffHfB")


@dataclass
class Perf:
    fps: float            # gerçek FPS
    target_fps: float     # oyunun hedef FPS'i (1 / animation interval)
    bot_ms: float         # botun saniyede harcadığı ms (gözlem + karar + ağ)
    ticks: float          # saniyedeki fizik adımı
    decisions: float      # saniyedeki karar
    timescale: float
    repeat: int
    worst_frame_ms: float # son saniyedeki en uzun kare (takılma ölçüsü)
    fast: bool
    valid: bool = True    # duraklatma / arka plan sırasında False: ayar için kullanılmaz


def parse_perf(p: bytes) -> Perf:
    v = _PERF.unpack_from(p, 0)
    valid = p[_PERF.size] != 0 if len(p) > _PERF.size else True
    return Perf(*v[:8], bool(v[8]), valid)


def build_perf(x: Perf) -> bytes:
    return _PERF.pack(x.fps, x.target_fps, x.bot_ms, x.ticks, x.decisions, x.timescale, x.repeat,
                      x.worst_frame_ms, 1 if x.fast else 0) + bytes([1 if x.valid else 0])


def build_text(s: str) -> bytes:
    b = s.encode("ascii", "replace")[:500]
    return struct.pack("<H", len(b)) + b
