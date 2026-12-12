# GD RL Bot — Geometry Dash için pekiştirmeli öğrenme botu

Hedef sürümler: **Geometry Dash 2.2091 · Geode v6.1.0 · Android (arm64-v8a) + Windows**

```
┌──────────── Telefon (GD + mod) ─────────────┐        ┌──────────── PC ────────────────────────────┐
│ her N tick: gözlem ──TCP 8765──────────────────────▶ │ trainer (Python + PyTorch)                 │
│            ◀──────────── aksiyon (bas/bırak) ─────── │  • PPO veya Rainbow-lite DQN               │
└─────────────────────────────────────────────┘        │  • ödül şekillendirme, checkpoint müfredatı│
┌──────────── PC (GD + mod) ──────────────────┐        │  • web arayüz :8080                        │
│ aynı protokol, 127.0.0.1 ───────────────────────────▶ │     /desktop  → PC paneli                  │
└─────────────────────────────────────────────┘        │     /mobile   → telefon paneli             │
                                                       └────────────────────────────────────────────┘
```

Telefonda ve PC'de açık olan her GD, eğiticiye ayrı bir "ortam" olarak bağlanır. İkisini aynı anda
açarsan iki kat veri toplanır. Sinir ağı PC'de çalışır, çünkü telefonda PyTorch ile eğitim yapmak
pratik değil. Telefon oyunu oynar, PC öğrenir. Ayarları telefonun tarayıcısından da yapabilirsin.

---

## 1) Modu derle

### Kolay yol: GitHub Actions (önerilir)
1. Bu repo zaten derleme akışı içerir: **Actions → Build Mod** sekmesine git.
2. İş bitince **Build Output** artifact'ini indir (sağ üstte **Artifacts** → *Build Output* → indir).
   İçindeki `cihan.gd-rl-bot.geode` dosyası Windows + macOS + Android64 + Android32 için birleşik paket.
3. `mod/` klasöründe değişiklik yaparsan workflow otomatik yeniden çalışır;
   elle tetiklemek için **Actions → Build Mod → Run workflow** kullan.

> Not: `.github/workflows/build.yml` dosyası `mod/` klasörünü derler (action'ın `path: mod` girdisi).

### Yerel derleme
Geode CLI ve SDK kurulu olmalı (`geode sdk install`, `geode sdk install-binaries`):
```bash
cd mod
geode build                 # Windows
geode build -p android64    # Android (NDK gerekir)
```

### Kurulum
- **Android:** `.geode` dosyasını `Android/media/com.geode.launcher/game/geode/mods/` klasörüne kopyala
  (dosya yöneticisiyle veya USB ile), sonra GD'yi yeniden başlat.
- **Windows:** `Geometry Dash/geode/mods/` klasörüne kopyala.

### Mod ayarları (Geode → GD RL Bot → ⚙)
| Ayar | Değer |
|---|---|
| Trainer IP | PC'de oynarken `127.0.0.1`. Telefondaysan PC'nin yerel IP'si (trainer açılışta yazar) |
| Trainer port | `8765` |
| Bot aktif | açık |

---

## 2) Eğiticiyi çalıştır (PC)

Python 3.10 veya üstü gerekir.
```bash
cd trainer
pip install -r requirements.txt
# NVIDIA GPU varsa CUDA'lı PyTorch: https://pytorch.org/get-started/locally/
python main.py
```
Windows'ta `start_trainer.bat` dosyasına çift tıklaman yeterli.

Açılışta şöyle bir çıktı görürsün:
```
 PC arayüzü     : http://127.0.0.1:8080/desktop
 Telefon arayüzü: http://192.168.1.35:8080/mobile
 Mod ayarı (telefonda GD) : Trainer IP = 192.168.1.35, port = 8765
```
**Windows Güvenlik Duvarı** soru sorarsa "Özel ağlar" için izin ver. Sormazsa 8765 ve 8080 TCP portlarını
elle aç. Telefonla PC aynı Wi-Fi'de olmalı.

Arayüze şifre koymak istersen: `python main.py --token gizli`, sonra adrese `?token=gizli` ekle.

---

## 3) Eğitim

1. Trainer'ı aç, GD'de bir bölüme gir. Ekranda "RL Bot bağlandı" bildirimi çıkar, sol üstte de durum yazısı görünür.
2. Bot ilk başta rastgele oynar. Zamanla ilerleme (%) grafiği yükselir.
3. **Ölüm haritası** botun bölümün neresinde takıldığını gösterir.
4. Bot bölümü bitirince **Test** (değerlendirme) moduna geç. Bu modda öğrenme durur, bot en iyi bildiği hamleyi yapar ve her seferinde baştan başlar.
5. Modeli **Kaydet** ile `trainer/models/` klasörüne kaydet. Otomatik kayıt varsayılan olarak 10 dakikada bir yapılır.

### Uygulanan yöntemler
- **PPO (varsayılan):** GAE(λ), clipped surrogate, değer clipping, tüm batch üzerinde avantaj normalizasyonu,
  ödül normalizasyonu, entropi katsayısının zamanla azaltılması, hedef KL ile erken durdurma, ortogonal init,
  gradient clipping, gözlem normalizasyonu (running mean/std). Asenkron çalışır: güncelleme sürerken oyun
  eski politikayla oynamaya devam eder, veri fazla birikirse kısa süre bekler.
- **DQN (Rainbow-lite):** Double DQN, Dueling, Prioritized Replay (sum-tree), n-step dönüş, soft target update, ε-greedy.
- **Gözlem:** oyuncunun önündeki 32×24'lük ızgara (8 kanal: zemin/blok/diken/orb/dash orb/pad/portal/eğim) için CNN,
  en yakın 12 objenin tam koordinatları ve ayrıntılı türü (26 tür: her orb/pad/portal çeşidi ayrı, hız portalları dahil), oyuncu durumu (y hızı, yerde mi, mod, yerçekimi, mini, hız) ve
  frame stack için MLP. Ters yerçekiminde ızgara dikey çevrilir, böylece bot aynı şeyi öğrenir.
- **Ödül:** ilerleme (her %1), ölüm cezası, bitirme ödülü, rekor bonusu (keşif), basma cezası (spam önler).
- **Checkpoint müfredatı (Go-Explore tarzı):** practice modunda otomatik checkpoint konur, bölümlerin
  %75'i son checkpoint'ten başlar. Bot aynı checkpoint'in hemen ardından sürekli ölüyorsa o checkpoint silinir
  (kurtarılamaz bir anda konmuş olabilir). Bu sayede bot bölümün sonunu da başını kadar çok çalışır.
- **Deterministik fizik:** GD 240 tick/s sabit fizikle çalışır, aynı girdi her zaman aynı sonucu verir. Bot
  bölümü bir anlamda ezberler. Bu yüzden öğrenilen model büyük ölçüde o bölüme özeldir.

### Her oyun modu için ayrı beyin (varsayılan)

Küp, gemi, top, UFO, dalga, robot, örümcek ve swing modlarının **her biri kendi ağına, kendi
optimizer'ına ve kendi gözlem istatistiğine sahip bir beyin** kullanır. Yani:

- Her mod **sıfırdan kendi başına öğrenir**; bir modun verisi diğerini kirletmez.
- Mod değişince (ör. küp → gemi) eski beyinin o adımdaki geçişi terminal olarak kapatılır ve
  yeni beyin **temiz bir kare yığınıyla** başlar.
- Her beyinin kendi adım sayacı, güncelleme sayısı ve ε değeri vardır; panelde
  **"Mod beyinleri"** tablosunda ayrı ayrı görünür.
- Model dosyası (`.pt`) bütün beyinleri tek dosyada saklar. Eski (tek beyinli) modeller
  yüklenirse küp beynine gider, diğer modlar sıfırdan başlar.

Ayarlar → Genel → **"Her oyun modu için ayrı beyin"** kapatılırsa tüm modlar yeniden tek bir ağı
paylaşır (eski davranış). Kapatmak/yakmak için bir kez **Yeni model** oluşturulması gerekir.

Seyrek modlar (ör. swing) düşük veriyle geldiği için **PPO → "Mod başına rollout"** değeri
varsayılan olarak 1024'tür: tek bir mod az veriyle de ilk güncellemesini yapabilsin.

### Yeni özellikler
- **Oyun içi karar (varsayılan açık):** Trainer ağın bir kopyasını oyuna gönderir, mod kararı kendisi verir
  (C++, karar başına ~1 ms) ve deneyimi beklemeden yollar. Her adımda trainer'a sorma ve cevap bekleme
  olmadığı için kasma kalkar. Ağırlıklar her güncellemede (en sık 3 saniyede bir) yenilenir. İlk ağırlıklar
  gelene kadar mod eski usulle trainer'a sorar. Panelde oyun kartında "yerel vN" yazar.
- **Hızlı mod:** Ayarlar → Oyun → "Hızlı mod". Bölüm objeleri çizilmez, ekran saniyede 20 kare yenilenir,
  fizik aynı kalır. Oyun hızını (en fazla 30x) yükselterek eğitimi hızlandırmak için.
- **Akıllı checkpoint seçimi:** Bot artık sadece son checkpoint'ten değil, son zamanlarda en çok ölünen
  bölgenin hemen öncesindeki checkpoint'ten daha sık başlar. Kötü checkpoint'ler hangi sırada olursa olsun silinir.
- **Otomatik performans ayarı (varsayılan açık):** Mod saniyede bir gerçek FPS'i ve botun harcadığı süreyi
  bildirir. Trainer her cihaz için ayrı ayrı, FPS'i düşürmeyecek en hassas karar aralığını ve en yüksek oyun
  hızını bulur. Önce hassasiyete (Ayarlar → Oyun → "en küçük karar aralığı"), sonra hıza ("en yüksek oyun hızı")
  öncelik verir. İlk bağlantıda yaklaşık 1 dakika kalibre eder, sonra o cihazı hatırlar. Bölüm boyunca izler:
  ağır bir bölgede FPS düşerse hızı hemen azaltır, bölge bitince geri artırır. Tutmayan denemeleri hatırlar ve
  her seferinde daha seyrek dener (45 sn → 90 sn → ... en fazla 10 dk). Trainer'ın yükü %85'i geçerse de geri
  çekilir. Oyun duraklatıldığında veya uygulama arka plandayken yapılan ölçümler yok sayılır. Panelde her oyun
  için FPS, aralık, hız ve ayarlayıcının durumu görünür. Kapatırsan "elle" ayarlar geçerli olur.
- **Uçan modlar (ship/UFO/wave/swing):** Bu modlarda da otomatik checkpoint konur (havadayken, etrafta
  1,5 blok boşluk varsa). Basma cezası ship/wave/swing'de uygulanmaz. Bu modlarda sabit zemin çizilmez,
  son portalın yüksekliği ayrı bir bilgi olarak verilir. Batch'te az görülen modların entropi ağırlığı
  artırılır (Ayarlar → PPO → "Seyrek modlarda ekstra keşif"), böylece bot ship'e ilk geldiğinde de dener.
- **Otomatik yeniden bağlanma:** Trainer kapanıp açılırsa (Termux'un kapanması gibi) mod 3 saniyede bir
  tekrar bağlanmayı dener, bölümden çıkmak gerekmez.
- **Model genişletme:** Yeni sürüm gözleme bilgi eklerse eski model sıfırlanmaz. İlk katman genişletilir,
  model kaldığı yerden devam eder.
- **Canlı görüntü:** Panelde botun "gördüğü" ızgara, o anki kararı ve bas olasılığı 4 kez/saniye güncellenir.

### İpuçları
- Trainer Android'de (Termux) çalıştığını kendisi anlar ve telefon ayarlarını varsayılan yapar: küçük ağ (128/16), rollout 2048, karar aralığı 4, 2 iş parçacığı. `settings.json` dosyasında sadece senin değiştirdiğin ayarlar tutulur.
- **Telefon:** "Karar aralığı" 3-4, "Oyun hızı" 1 olsun. Wi-Fi gecikmesi bundan fazlasına izin vermez.
- **PC (localhost):** oyun hızını 2-4x yapabilirsin. Asıl hızlı öğrenme PC'de olur.
- Önce kolay bir bölümde (Stereo Madness gibi) dene. Kolay bölümler tahminen birkaç yüz bin ile birkaç
  milyon adım arasında öğrenilir. Zor bölümler çok daha uzun sürer.
- Platformer bölümler desteklenmez (aksiyon uzayı sadece bas/bırak).
- Ayarların yanında **yeni model** etiketi varsa o ayar ancak "Yeni model oluştur" dedikten sonra geçerli olur
  (ağ boyutu, algoritma, frame stack). Diğer ayarlar eğitim sürerken anında uygulanır.

---

## Oyun hızı (speedhack)

İki ayrı ayar var, hangisinin geçerli olduğu **Otomatik performans ayarı** seçeneğine bağlı:

| Durum | Hangi değer uygulanır |
|---|---|
| **Otomatik performans ayarı AÇIK** (varsayılan) | Ayarlayıcı 1.0x'ten başlar, cihaz rahatça yetiyorsa **Otomatik: en yüksek oyun hızı** değerine kadar (PC'de 10x, telefonda 4x) kendisi çıkar. Elle seçilen **Oyun hızı (elle)** bu modda yok sayılır. |
| **Otomatik performans ayarı KAPALI** | **Oyun hızı (elle)** slider'ı birebir uygulanır (0.25x - 30x). Sabit hız istiyorsan bu seçeneği kapat. |

Hız artık "yazıyor ama oyunda olmuyor" durumuna düşmez:

- Mod zaman ölçeğini (scheduler time scale) **her karede** korur. GD bölümü yeniden başlattığında
  veya oyunu duraklattığında ölçeği 1x'e düşürüyordu; eskiden hız kalıcı olarak ölüyordu.
- Mod artık trainer'a **gerçek** kullandığı hızı raporluyor (hedefi değil). Böylece ayarlayıcı gerçeği görüyor.
- Trainer her saniye oyunun hızını kontrol ediyor; hedef uygulanmamışsa ayarı **yeniden gönderiyor**
  (panelde "ayar yeniden gönderildi (oyun hedefi uygulamadı)" yazar).

PC'de hızlı öğrenmek istiyorsan: **Otomatik performans ayarı** açık kalsın, bot 1x'ten başlayıp
kendiliğinden 4-8x'e çıkacaktır. Tam sabit 4x istiyorsan otomatik ayarı kapat, elle slider'ı 4.0 yap.
Telefonda (Termux) otomatik ayar açık kalsın; cihaz zorlanırsa ayarlayıcı kendisi geri çeker.

### Hangi FPS'te sabit tutuyoruz?

Ayarlar → Oyun → **"Hedef FPS"** (otomatik / 30 / 45 / 60 / 75 / 90 / 120). Varsayılan **otomatik** =
oyunun kendi hedefi (genelde 60 FPS).

Ayarlayıcı bu FPS'i referans alır: gerçek FPS hedefin üstündeyse **oyun hızını (speedhack) artırır**,
hedefin altına düşerse **hızı azaltıp** oyunu hedefe geri çeker. Yani hedefi 45 seçersen oyun
kaçınılmaz olarak ~45 FPS'te oturur ve o FPS için oyuna daha çok yer kalır (telefonda özellikle
faydalı: 60 FPS zorlanan bir telefonda 30-45 hedefi kasmayı ve düşen FPS'i önler).

Oyunun FPS'ini **sert tavanlamak** istersen (FPS 30'a düşsün bile), Geode'nin kendi FPS ayarını kullan;
bu ayar yalnızca ayarlayıcının hedefini değiştirir, oyunun kare hızını zorlamaz.

---

## Modeller ve beyin profilleri

### Model silme
Panelde **Model** sekmesinde her kayıtlı modelin yanında **Sil** butonu var (onay ister, geri alınamaz).
Terminalden de silinebilir:

    cd trainer
    rm models/*.pt            # tum modeller
    rm models/autosave.pt     # sadece otomatik kayit
    rm models/beyinler/*.pt   # mod beyin profilleri

**Otomatik kayıt** (models/autosave.pt) "Otomatik kayıt (dk)" ayarı sayesinde düzenli yazılır;
silersen bir sonraki otomatik kayıtta yeniden oluşur.

### Her oyun modu için ayrı beyin profili
"Mod beyinleri" tablosunda her modun satırında **Kaydet / Yükle / Sil** butonları var.
Bunlar o modun beynini tek başına bir dosyaya yazar:

    models/beyinler/kup.pt      (Küp)
    models/beyinler/gemi.pt     (Gemi)
    models/beyinler/top.pt      ... vb.

Böylece sadece Gemi modunun beynini yedekleyip yükleyebilirsin; tüm modelli kaydetmek zorunda kalmazsın.
Profil yüklenirken gözlem boyutu aynı olmalıdır (aksi hâlde "profil bu beyinle uyuşmuyor" hatası verir).

## Obje desteği
| Grup | Bot ne görüyor |
|---|---|
| Blok, kırılabilir blok, eğim | ızgara + obje listesi (eğim kutu olarak yaklaşık) |
| Dikenler / testereler (animasyonlu dahil, görünmezler dahil) | ayrı "tehlike" kanalı |
| Orblar: sarı, pembe, kırmızı, mavi, yeşil, siyah, **dash**, **yerçekimi dash**, örümcek, teleport, özel | her biri ayrı tür; dash orbları ızgarada ayrı kanal. Dash için basılı tutmayı aksiyon (bas/bırak) zaten destekliyor |
| Padler: sarı, pembe, kırmızı, mavi, örümcek | her biri ayrı tür |
| Portallar: 8 oyun modu, yerçekimi (normal/ters/toggle), boyut, ayna, dual/solo, teleport | her biri ayrı tür + hangi mod/yön bilgisi |
| Hız portalları (0.5x–4x) | obje ID'sinden tanınır, hız değeriyle |
| Dekor, trigger, collision block | yok sayılır |
| Toggle ile gizlenen gruplar | kapalıyken görülmez |

Sınırlar: move trigger ile çok uzağa taşınan objeler (~400 birimden fazla) ve spawn trigger ile sonradan oluşan
objeler eksik görülebilir. Teleport'un varış noktası görünmez. Dual modda sadece 1. oyuncunun durumu gözlemlenir.
Platformer desteklenmez.

## 4) Oyunsuz test
```bash
cd trainer && python main.py
# başka terminalde (iki tane açarsan iki ortam olur):
python tools/fake_gd.py --seed 1
```
`fake_gd.py` dikenli basit bir küp bölümünü simüle eder ve modla aynı protokolü kullanır.

Mod başına beyin yönlendirmesini tek başına test etmek için (PyTorch gerekmez):
```bash
cd trainer && python test_per_mode.py
```
Test; gözlemlerin doğru beyine gittiğini, mod değişiminde eski beyine terminal geçiş yazıldığını,
yeni beyinin temiz kare yığınıyla başladığını ve tek beyinli (eski) davranışın çalıştığını doğrular.

## Dosyalar
```
mod/        Geode modu (C++): gözlem çıkarma, input, reset/checkpoint, TCP istemci
trainer/    main.py · hub.py (env + ödül + müfredat) · agents.py (PPO/DQN) · model.py · web.py · webui/
           test_per_mode.py (mod başına beyin yönlendirme testi, torch gerektirmez)
tools/      fake_gd.py
```

## Bilinen sınırlar / notlar
- Mod, ekran görüntüsündeki sürüme göre GD 2.2091 + Geode v6.1.0 binding'leriyle yazıldı. GD güncellenirse
  `mod.json` içindeki `gd` sürümlerini ve binding'leri güncellemen gerekir.
- Bot aktifken ölüm animasyonu ve bitiş ekranı atlanır, reset'i trainer yönetir. Bot bir bölümü bitirse bile
  oyun bunu tamamlanmış olarak kaydetmez. Normal oynamak için mod ayarlarından **Bot aktif** seçeneğini kapat.
- Trainer'ı sadece kendi yerel ağında çalıştır (arayüz varsayılan olarak şifresiz).
