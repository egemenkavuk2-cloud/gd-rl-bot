"""Cihaz başına otomatik performans ayarı.

Her oyun saniyede bir FPS ve yük ölçümü (MSG_PERF) gönderir. Ayarlayıcı iki düğmeyi çevirir:
  - karar aralığı (action_repeat): küçük = hassas ama pahalı
  - oyun hızı (timescale): büyük = saniyede daha çok deneme ama kare başına daha çok iş

Hedef: FPS sabit kalsın (kasma olmasın) ve trainer gelen veriye rahatça yetişsin; bu sınırlar
içinde önce hassasiyet (kullanıcının seçtiği en küçük aralık), sonra hız en yükseğe çıksın.
Kalibrasyon ayrı bir aşama değildir: aynı döngü başta sınırı bulur, sonra bölüm boyunca izler
(ağır bölgede geri çekilir, rahatlayınca tekrar dener). Başarısız denenen ayarlar hatırlanır ve
her başarısızlıkta tekrar deneme süresi ikiye katlanır, böylece sürekli "dene-kas" döngüsü olmaz.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

FPS_UP = 0.985       # artırmak için FPS hedefin en az bu oranı olmalı (çok rahat)
FPS_OK = 0.95        # bunun altı = hafif kasma (hız 1x'in üstündeyse geri çekil); arası = bekle
FPS_BAD = 0.85       # bunun altı = belirgin kasma
BOT_SIG = 0.05       # bot saniyenin bu oranından fazlasını harcıyorsa FPS düşüşünde payı var
UTIL_OK = 0.60       # trainer bu orandan az meşgulse artırılabilir (model eğitimine de pay kalsın)
UTIL_BAD = 0.85      # trainer yetişemiyor
SETTLE_S = 2.0       # değişiklikten sonra ölçmeye başlamadan bekle
WINDOW_S = 3         # karar için kaç saniyelik ölçüm
HOLD_S, HOLD_MAX_S = 45.0, 600.0   # başarısız ayarı tekrar deneme bekleme süresi (her seferinde x2)
TS_STEP = 1.25
TS_MIN, REPEAT_MAX = 0.5, 10


def _round_ts(x: float) -> float:
    return max(TS_MIN, round(x * 4) / 4)


@dataclass
class TuneState:
    repeat: int
    timescale: float
    phase: str = "kalibrasyon"      # kalibrasyon -> sabit (izleme sürer; değişince "ayarlanıyor")
    reason: str = "başlıyor"
    changed_at: float | None = None
    stable_since: float | None = None
    fails: dict = field(default_factory=dict)      # repeat -> (tavan hız, zaman, sayı)
    probing: bool = False                          # son değişiklik bir artırma denemesi miydi
    prev_good: tuple | None = None                 # denemeden önceki çalışan ayar
    samples: deque = field(default_factory=lambda: deque(maxlen=12))
    last: dict = field(default_factory=dict)


class AutoTuner:
    def __init__(self, repeat_min: int, ts_max: float):
        self.repeat_min = max(1, int(repeat_min))
        self.ts_max = max(TS_MIN, float(ts_max))
        self.s = TuneState(repeat=self.repeat_min, timescale=min(1.0, self.ts_max))

    def limits(self, repeat_min: int, ts_max: float):
        """Kullanıcı panelden sınırları değiştirirse uygula."""
        self.repeat_min = max(1, int(repeat_min))
        self.ts_max = max(TS_MIN, float(ts_max))
        s = self.s
        if s.repeat < self.repeat_min or s.timescale > self.ts_max:
            self._set(max(s.repeat, self.repeat_min), min(s.timescale, self.ts_max), "sınır değişti", time.time())

    @property
    def values(self) -> tuple[int, float]:
        return self.s.repeat, self.s.timescale

    # ---------------------------------------------------------------- başarısızlık hafızası
    # Her karar aralığı için tek bir "tavan" hız: o hızda (veya üstünde) kasmıştı.
    # Tavana yakın her yeni başarısızlıkta tekrar deneme süresi ikiye katlanır.
    def _fail(self, r: int, ts: float, now: float):
        ceil, t, n = self.s.fails.get(r, (float("inf"), 0.0, 0))
        if self.s.probing:
            # artırma denemesi tuttu mu? tutmadıysa aynı tavanı tekrar denemeyi giderek seyrekleştir
            self.s.fails[r] = (min(ceil, ts), now, n + 1)
        else:
            # ayar değişmeden kasma başladı (ağır bölge vb.): kısa bekleme, sayaç katlanmaz
            active = now - t < min(HOLD_MAX_S, HOLD_S * 2 ** (max(1, n) - 1))
            self.s.fails[r] = (min(ceil, ts) if active else ts, now, n if active else 1)

    def _blocked(self, r: int, ts: float, now: float) -> bool:
        """(r, ts) ya da ondan daha 'hafif' bir ayar yakın zamanda başarısız olduysa denenmez.
        Daha hafif = aralık >= r ve hız <= ts (yükü daha az olduğu halde kasmışsa bu da kasar)."""
        for fr, (ceil, t, n) in self.s.fails.items():
            if fr >= r and ceil <= ts and now - t < min(HOLD_MAX_S, HOLD_S * 2 ** (n - 1)):
                return True
        return False

    def _set(self, repeat: int, ts: float, reason: str, now: float, probing: bool = False):
        s = self.s
        s.prev_good = (s.repeat, s.timescale) if probing else None
        s.probing = probing
        s.repeat, s.timescale = int(repeat), _round_ts(ts)
        s.reason, s.changed_at = reason, now
        s.samples.clear()

    # ---------------------------------------------------------------- ana döngü
    def feed(self, fps: float, target_fps: float, bot_ms: float, util: float,
             applied: tuple[int, float], now: float | None = None) -> bool:
        """Bir saniyelik ölçüm. Ayar değiştiyse True döner (yeni değerler oyuna gönderilmeli)."""
        now = time.time() if now is None else now
        s = self.s
        if s.changed_at is None:
            s.changed_at = s.stable_since = now
        # oyun henüz yeni ayarı uygulamadıysa (CFG yolda) bu ölçüm eski ayara ait
        if (int(applied[0]), _round_ts(applied[1])) != (s.repeat, s.timescale) or now - s.changed_at < SETTLE_S:
            return False
        s.samples.append((fps, target_fps, bot_ms, util))
        if len(s.samples) < WINDOW_S:
            return False

        win = list(s.samples)[-WINDOW_S:]
        med = lambda i: sorted(x[i] for x in win)[len(win) // 2]
        fps_m, tgt, bot_frac, util_m = med(0), max(x[1] for x in win), med(2) / 1000.0, med(3)
        ratio = fps_m / max(1.0, tgt)
        r, ts = s.repeat, s.timescale
        s.last = {"fps": round(fps_m, 1), "target": round(tgt, 1), "ratio": round(ratio, 2),
                  "util": round(util_m, 2), "bot": round(bot_frac, 3)}

        def back_off(why: str) -> bool:
            was_probe, good = s.probing, s.prev_good
            self._fail(r, ts, now)
            if was_probe and good is not None:
                self._set(good[0], good[1], f"{why}: deneme tutmadı, önceki ayara dönüldü", now)
            elif ts > 1.0:
                # sert kasmada orantılı ve tek adımda, hafif kasmada bir kademe geri çekil
                factor = max(0.4, ratio) if ratio < FPS_BAD else 1 / TS_STEP
                self._set(r, max(1.0, ts * factor), f"{why}: hız azaltıldı", now)
            elif r < REPEAT_MAX:
                self._set(r + 1, ts, f"{why}: karar aralığı artırıldı", now)
            elif ts > TS_MIN:
                self._set(r, ts - 0.25, f"{why}: gerçek zamandan yavaş", now)
            else:
                s.reason = "cihaz en hafif ayarda bile zorlanıyor"
                return False
            if s.phase == "sabit":
                s.phase = "ayarlanıyor"
            s.stable_since = now
            return True

        # ---- kötü durumlar
        if util_m > UTIL_BAD:
            return back_off("trainer yetişemiyor")
        device_limit = False
        if ratio < FPS_OK and ts > 1.0:
            return back_off("FPS düştü")  # hız artırmanın bedeli: gerçek zamana kadar geri çekil
        if ratio < FPS_OK and ts <= 1.0:
            if bot_frac >= BOT_SIG and r < REPEAT_MAX:
                return back_off("FPS düştü")
            if bot_frac < BOT_SIG:
                # botun payı yok denecek kadar az: cihazın/bölümün kendi sınırı, ayar değiştirmek fayda etmez
                device_limit = True
                s.reason = f"cihaz sınırı (~{fps_m:.0f} FPS), bot yükü düşük"

        # ---- rahat: önce hassasiyet, sonra hız
        if ratio >= FPS_UP and util_m < UTIL_OK:
            if r > self.repeat_min and not self._blocked(r - 1, ts, now):
                self._set(r - 1, ts, "rahat: karar aralığı azaltıldı", now, probing=True)
                s.stable_since = now
                return True
            if ts < self.ts_max:
                nxt = _round_ts(min(self.ts_max, ts * TS_STEP))
                if nxt <= ts:
                    nxt = _round_ts(ts + 0.25)
                # sınıra yaklaşınca daha küçük adımlarla dene
                for _ in range(8):
                    if not self._blocked(r, nxt, now):
                        break
                    half = _round_ts(ts + (nxt - ts) / 2)
                    nxt = half if half < nxt else ts  # 0.25 adımdan küçüğü yok: vazgeç
                if nxt > ts and not self._blocked(r, nxt, now):
                    self._set(r, nxt, "rahat: hız artırıldı", now, probing=True)
                    return True

        # ---- değişiklik yok
        if s.probing and now - s.changed_at > 20.0:
            s.probing = False  # deneme tuttu: bundan sonraki kasma ortamdan kaynaklı sayılır
        if s.phase != "sabit" and now - s.stable_since > 10.0 and now - s.changed_at > 10.0:
            s.phase = "sabit"
            if not device_limit:
                s.reason = "en iyi ayar bulundu"
        return False

    def info(self) -> dict:
        s = self.s
        return {"phase": s.phase, "reason": s.reason, "repeat": s.repeat, "timescale": s.timescale, **s.last}
