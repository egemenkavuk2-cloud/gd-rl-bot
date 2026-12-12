"""Eğitim ayarları + arayüz şeması.

live=True  -> eğitim sürerken anında uygulanır
live=False -> "Yeni model" oluşturunca (veya yeniden başlatınca) geçerli olur
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA: list[dict] = [
    # ---------------------------------------------------------------- Genel
    dict(key="algo", group="Genel", label="Algoritma", type="choice", choices=["ppo", "dqn"], default="ppo", live=False,
         help="PPO: kararlı, varsayılan. DQN: Double+Dueling+PER+n-step (Rainbow-lite), örnek verimliliği yüksek."),
    dict(key="device", group="Genel", label="Cihaz", type="choice", choices=["auto", "cpu", "cuda"], default="auto", live=False,
         help="auto: NVIDIA GPU varsa cuda, yoksa cpu."),
    dict(key="autosave_min", group="Genel", label="Otomatik kayıt (dk)", type="int", min=0, max=120, step=1, default=10, live=True,
         help="0 = kapalı. Modeli models/autosave.pt dosyasına kaydeder."),
    dict(key="per_mode_brains", group="Genel", label="Her oyun modu için ayrı beyin", type="bool", default=True, live=False,
         help="Küp, gemi, top, UFO, dalga, robot, örümcek ve swing modlarının her biri kendi ağıyla, "
              "sıfırdan öğrenir; birbirinin verisini karıştırmaz. Kapatırsan tüm modlar tek ağı paylaşır (eski davranış)."),

    # ---------------------------------------------------------------- Oyun
    dict(key="target_fps", group="Oyun", label="Hedef FPS", type="choice",
         choices=["otomatik", "30", "45", "60", "75", "90", "120"], default="otomatik", live=True,
         help="Otomatik performans ayarı oyunu bu FPS'in altına düşürmemeye çalışır: "
              "hedefi tutturmak için oyun hızını (speedhack) düşürür, hedefin üstüne çıkarsa hızı artırır. "
              "Otomatik = oyuncunun kendi hedefi (genelde 60). Örn. 45 seçersen oyun ~45 FPS'te "
              "sabitlenir ve o hız için daha çok yer kalır."),
    dict(key="auto_tune", group="Oyun", label="Otomatik performans ayarı", type="bool", default=True, live=True,
         help="Her cihaz için FPS'i ölçer; kasmayacak en hassas karar aralığını ve en yüksek oyun hızını kendisi bulur, "
              "bölüm boyunca izler. İlk bağlantıda ~1 dk kalibre eder, sonra cihazı hatırlar. Oyun içi karar açıkken çalışır."),
    dict(key="min_repeat", group="Oyun", label="Otomatik: en küçük karar aralığı", type="int", min=1, max=10, step=1, default=2, live=True,
         help="Otomatik ayar bundan daha hassasa inmez."),
    dict(key="max_timescale", group="Oyun", label="Otomatik: en yüksek oyun hızı", type="float", min=1, max=30, step=0.25, default=10.0, live=True,
         help="Otomatik ayar bundan hızlıya çıkmaz. Otomatik ayar açıkken elle seçilen \"Oyun hızı\" kullanılmaz."),
    dict(key="action_repeat", group="Oyun", label="Karar aralığı (tick, elle)", type="int", min=1, max=16, step=1, default=3, live=True,
         help="Her kaç fizik adımında bir karar verilsin. Küçük = hassas ama yavaş. PC'de 2-3, telefon→PC 4, telefon→telefon 6-8 önerilir."),
    dict(key="timescale", group="Oyun", label="Oyun hızı (elle)", type="float", min=0.25, max=30, step=0.25, default=1.0, live=True,
         help="Speedhack. Yalnızca \"Otomatik performans ayarı\" KAPALIYKEN kullanılır; o durumda değer birebir uygulanır (0.25x-30x). "
              "Otomatik ayar açıkken hızı ayarlayıcı kendisi seçer (elle değer yok sayılır). PC'de 4-10x, telefonda 1-2x önerilir."),
    dict(key="local_inference", group="Oyun", label="Kararı oyunun içinde ver", type="bool", default=True, live=True,
         help="Mod, ağın bir kopyasıyla kararı kendisi verir; her adımda trainer'ı beklemez (kasma biter). Ağırlıklar birkaç saniyede bir güncellenir."),
    dict(key="fast_render", group="Oyun", label="Hızlı mod (çizimi azalt)", type="bool", default=False, live=True,
         help="Bölüm objeleri çizilmez ve ekran saniyede 20 kare yenilenir; fizik etkilenmez. Yüksek oyun hızıyla birlikte kullan."),
    dict(key="max_episode_steps", group="Oyun", label="Bölüm başına max adım", type="int", min=200, max=100000, step=100, default=20000, live=True,
         help="Aşılırsa bölüm kesilir (truncation, değer ile bootstrap edilir)."),
    dict(key="frame_stack", group="Oyun", label="Kare yığını", type="int", min=1, max=4, step=1, default=2, live=False,
         help="Son N skaler gözlemi birleştir (hız/ivme bilgisi)."),

    # ---------------------------------------------------------------- Ödül
    dict(key="r_progress", group="Ödül", label="İlerleme (her %1)", type="float", min=0, max=10, step=0.1, default=1.0, live=True),
    dict(key="r_alive", group="Ödül", label="Hayatta kalma (adım başı)", type="float", min=-0.1, max=0.1, step=0.001, default=0.0, live=True),
    dict(key="r_death", group="Ödül", label="Ölüm cezası", type="float", min=0, max=50, step=0.5, default=5.0, live=True),
    dict(key="r_win", group="Ödül", label="Bölüm bitirme ödülü", type="float", min=0, max=500, step=5, default=50.0, live=True),
    dict(key="r_jump", group="Ödül", label="Basma cezası (spam önler)", type="float", min=0, max=1, step=0.005, default=0.01, live=True,
         help="Sadece küp/top/UFO/robot/örümcek modlarında uygulanır; ship, wave ve swing'de uygulanmaz."),
    dict(key="r_best", group="Ödül", label="Yeni rekor bonusu (her %1)", type="float", min=0, max=10, step=0.1, default=0.5, live=True,
         help="Bot daha önce hiç gitmediği yere ulaşınca ekstra ödül (keşif)."),
    dict(key="reward_norm", group="Ödül", label="Ödül normalizasyonu (PPO)", type="bool", default=True, live=True),

    # ---------------------------------------------------------------- Müfredat
    dict(key="curriculum", group="Müfredat", label="Checkpoint müfredatı", type="bool", default=True, live=True,
         help="Practice modunda otomatik checkpoint koyar, zor yerleri tekrar tekrar çalıştırır (Go-Explore tarzı)."),
    dict(key="cp_spacing", group="Müfredat", label="Checkpoint aralığı (birim)", type="float", min=90, max=3000, step=30, default=450, live=True,
         help="30 birim = 1 blok."),
    dict(key="cp_strategy", group="Müfredat", label="Başlangıç noktası seçimi", type="choice", choices=["akilli", "son"], default="akilli", live=True,
         help="akilli: son zamanlarda en çok ölünen bölgelerin öncesindeki checkpoint'ler daha sık seçilir. son: hep en ileri checkpoint."),
    dict(key="frontier_bonus", group="Müfredat", label="En ileri checkpoint bonusu", type="float", min=0, max=5, step=0.1, default=1.0, live=True,
         help="Akıllı seçimde en ileri checkpoint'in ağırlığı (1 + bu değer) ile çarpılır."),
    dict(key="p_from_start", group="Müfredat", label="Baştan başlama olasılığı", type="float", min=0, max=1, step=0.05, default=0.25, live=True),
    dict(key="stuck_deaths", group="Müfredat", label="Takılma eşiği (ölüm)", type="int", min=2, max=100, step=1, default=8, live=True,
         help="Son checkpoint'in hemen ardından üst üste bu kadar ölürse o checkpoint silinir (kötü checkpoint)."),
    dict(key="stuck_window", group="Müfredat", label="Takılma mesafesi (birim)", type="float", min=10, max=600, step=10, default=60, live=True),

    # ---------------------------------------------------------------- PPO
    dict(key="lr", group="PPO", label="Öğrenme oranı", type="float", min=1e-6, max=1e-2, step=1e-5, default=2.5e-4, live=True, log=True),
    dict(key="gamma", group="PPO", label="Gamma (indirim)", type="float", min=0.9, max=0.9999, step=0.0005, default=0.995, live=True),
    dict(key="gae_lambda", group="PPO", label="GAE λ", type="float", min=0.8, max=1.0, step=0.005, default=0.95, live=True),
    dict(key="clip", group="PPO", label="Clip ε", type="float", min=0.05, max=0.5, step=0.01, default=0.2, live=True),
    dict(key="ent_coef", group="PPO", label="Entropi katsayısı (başlangıç)", type="float", min=0, max=0.1, step=0.001, default=0.02, live=True),
    dict(key="ent_final", group="PPO", label="Entropi katsayısı (son)", type="float", min=0, max=0.1, step=0.001, default=0.008, live=True,
         help="Çok düşük olursa bot ileride karşılaştığı yeni modlarda (ship vb.) deneme yapmayı bırakır."),
    dict(key="mode_explore", group="PPO", label="Seyrek modlarda ekstra keşif", type="float", min=1, max=6, step=0.5, default=3.0, live=True,
         help="Batch'te az görülen oyun modlarının (ör. ship) entropi ağırlığı en fazla bu kadar katına çıkar; 1 = kapalı."),
    dict(key="ent_anneal_steps", group="PPO", label="Entropi azaltma süresi (adım)", type="int", min=0, max=20_000_000, step=50_000, default=2_000_000, live=True),
    dict(key="mode_rollout", group="PPO", label="Mod başına rollout", type="int", min=256, max=65536, step=256, default=1024, live=True,
         help="Her modun kendi beyni varken bir güncelleme için toplaması gereken adım. Düşük tutmak seyrek "
              "modların (ör. swing) çok daha çabuk ilk güncellemesini yapar."),
    dict(key="vf_coef", group="PPO", label="Değer kaybı katsayısı", type="float", min=0.1, max=2, step=0.05, default=0.5, live=True),
    dict(key="rollout_steps", group="PPO", label="Rollout boyutu", type="int", min=256, max=65536, step=256, default=4096, live=True),
    dict(key="epochs", group="PPO", label="Epoch", type="int", min=1, max=20, step=1, default=4, live=True),
    dict(key="minibatch", group="PPO", label="Minibatch", type="int", min=32, max=8192, step=32, default=512, live=True),
    dict(key="max_grad_norm", group="PPO", label="Max grad norm", type="float", min=0.1, max=10, step=0.1, default=0.5, live=True),
    dict(key="target_kl", group="PPO", label="Hedef KL (erken durdurma)", type="float", min=0, max=0.2, step=0.005, default=0.03, live=True,
         help="0 = kapalı"),

    # ---------------------------------------------------------------- DQN
    dict(key="dqn_lr", group="DQN", label="Öğrenme oranı", type="float", min=1e-6, max=1e-2, step=1e-5, default=1e-4, live=True, log=True),
    dict(key="n_step", group="DQN", label="n-step", type="int", min=1, max=10, step=1, default=3, live=False),
    dict(key="buffer_size", group="DQN", label="Replay buffer", type="int", min=10_000, max=1_000_000, step=10_000, default=150_000, live=False,
         help="RAM: ~2.6 KB/örnek (150k ≈ 400 MB)."),
    dict(key="batch_size", group="DQN", label="Batch", type="int", min=32, max=2048, step=32, default=256, live=True),
    dict(key="learning_starts", group="DQN", label="Öğrenme başlangıcı (adım)", type="int", min=500, max=200_000, step=500, default=10_000, live=True),
    dict(key="replay_ratio", group="DQN", label="Replay oranı (güncelleme/adım)", type="float", min=0.05, max=4, step=0.05, default=0.25, live=True),
    dict(key="target_tau", group="DQN", label="Hedef ağ τ (soft update)", type="float", min=0.0005, max=1, step=0.0005, default=0.005, live=True),
    dict(key="eps_start", group="DQN", label="ε başlangıç", type="float", min=0, max=1, step=0.01, default=1.0, live=True),
    dict(key="eps_end", group="DQN", label="ε son", type="float", min=0, max=1, step=0.005, default=0.02, live=True),
    dict(key="eps_decay_steps", group="DQN", label="ε azaltma süresi", type="int", min=1000, max=5_000_000, step=10_000, default=300_000, live=True),
    dict(key="per_alpha", group="DQN", label="PER α", type="float", min=0, max=1, step=0.05, default=0.6, live=True),
    dict(key="per_beta0", group="DQN", label="PER β (başlangıç)", type="float", min=0, max=1, step=0.05, default=0.4, live=True),

    # ---------------------------------------------------------------- Ağ
    dict(key="hidden", group="Ağ", label="Gizli katman", type="choice", choices=[128, 256, 512], default=256, live=False),
    dict(key="conv_ch", group="Ağ", label="Conv kanal", type="choice", choices=[16, 32, 64], default=32, live=False),
]

DEFAULTS = {s["key"]: s["default"] for s in SCHEMA}
_BY_KEY = {s["key"]: s for s in SCHEMA}

# Android'de (Termux) çalışırken varsayılanların üzerine yazılan telefon ayarları
PHONE_DEFAULTS = {
    "hidden": 128,
    "conv_ch": 16,
    "rollout_steps": 2048,
    "minibatch": 256,
    "action_repeat": 4,
    "frame_stack": 2,
    "ent_anneal_steps": 1_500_000,
    "epochs": 3,
    "autosave_min": 5,
    "max_timescale": 4.0,
}


def platform_defaults(android: bool) -> dict:
    d = dict(DEFAULTS)
    if android:
        d.update(PHONE_DEFAULTS)
    return d


def coerce(key: str, value):
    """UI'dan gelen değeri doğrula ve tipine çevir. Geçersizse ValueError."""
    s = _BY_KEY.get(key)
    if s is None:
        raise ValueError(f"bilinmeyen ayar: {key}")
    t = s["type"]
    if t == "bool":
        if isinstance(value, str):
            return value.lower() in ("1", "true", "on", "yes", "evet")
        return bool(value)
    if t == "choice":
        for c in s["choices"]:
            if str(c) == str(value):
                return c
        raise ValueError(f"{key}: geçersiz seçim {value}")
    v = float(value)
    v = max(s.get("min", v), min(s.get("max", v), v))
    return int(round(v)) if t == "int" else v


class Config(dict):
    def __init__(self, path: Path, android: bool = False):
        self.defaults = platform_defaults(android)
        super().__init__(self.defaults)
        self.path = path
        self.version = 0
        if path.exists():
            try:
                for k, v in json.loads(path.read_text("utf-8")).items():
                    if k in _BY_KEY:
                        self[k] = coerce(k, v)
            except Exception as e:  # bozuk dosya: varsayılanlarla devam
                print("config okunamadı:", e)

    def update_from(self, changes: dict) -> list[str]:
        """Değişiklikleri uygula; yeniden başlatma gerektirenlerin listesini döndür."""
        restart = []
        for k, v in changes.items():
            nv = coerce(k, v)
            if self.get(k) != nv:
                self[k] = nv
                if not _BY_KEY[k]["live"]:
                    restart.append(k)
        self.version += 1
        self.save()
        return restart

    def reset(self):
        """Platformun varsayılanlarına dön (telefonda telefon ayarları)."""
        self.clear()
        self.update(self.defaults)
        self.version += 1
        self.save()

    def save(self):
        # sadece varsayılandan farklı olanları yaz: varsayılanlar güncellenirse dosya engel olmasın
        changed = {k: v for k, v in self.items() if self.defaults.get(k) != v}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(changed, indent=2, ensure_ascii=False), "utf-8")
