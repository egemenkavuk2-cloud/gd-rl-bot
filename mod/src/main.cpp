// GD RL Bot — Geode modu (GD 2.2091, Geode v6.1.0)
// Oyun = ortam (environment). Mod her N fizik adımında bir gözlem gönderir.
// Trainer'dan ağırlıklar geldiyse kararı oyunun içinde kendisi verir (yerel çıkarım) ve
// deneyimi beklemeden gönderir; gelmediyse trainer'a sorar ve cevabı bekler.

#include <Geode/Geode.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <random>

#include "net.hpp"
#include "nn.hpp"

using namespace geode::prelude;

namespace {

// ---------------------------------------------------------------- protokol
constexpr uint16_t PROTO_VERSION = 4;
enum : uint8_t {
    MSG_HELLO = 1,
    MSG_OBS = 2,
    MSG_ACT = 10,
    MSG_RESET = 11,
    MSG_CFG = 12,
    MSG_TEXT = 13,
    MSG_PING = 14,
    MSG_WEIGHTS = 15,
    MSG_PERF = 16,
};
constexpr uint16_t NO_INDEX = 0xFFFF;
constexpr int RECV_TIMEOUT_MS = 20000; // trainer duraklatıldığında PING gönderir

// ---------------------------------------------------------------- gözlem
constexpr int GW = 32;          // ızgara sütun (ileri)
constexpr int GH = 24;          // ızgara satır
constexpr float CELL = 15.f;    // yarım blok
constexpr float GX0 = -60.f;    // oyuncunun 2 blok gerisinden başla
constexpr float GY0 = -180.f;   // oyuncunun 6 blok altından başla
constexpr int KOBJ = 12;        // en yakın K obje listesi
constexpr float FLOOR_Y = 90.f; // zemin üst yüzeyi

enum Cls : uint8_t {
    C_SOLID = 1, C_HAZARD = 2, C_ORB = 4, C_PAD = 8, C_PORTAL = 16, C_SLOPE = 32, C_FLOOR = 64, C_DASH = 128,
};

// Obje listesinde kullanılan ayrıntılı alt türler (one-hot). Trainer tarafı N_SUB ile aynı olmalı.
enum Sub : uint8_t {
    S_SOLID, S_SLOPE, S_HAZARD,
    S_ORB_YELLOW, S_ORB_PINK, S_ORB_RED, S_ORB_BLUE, S_ORB_GREEN, S_ORB_BLACK,
    S_ORB_DASH, S_ORB_GRAVDASH, S_ORB_SPIDER, S_ORB_TELEPORT, S_ORB_CUSTOM,
    S_PAD_YELLOW, S_PAD_PINK, S_PAD_RED, S_PAD_BLUE, S_PAD_SPIDER,
    S_PORTAL_MODE, S_PORTAL_GRAVITY, S_PORTAL_SIZE, S_PORTAL_MIRROR, S_PORTAL_DUAL,
    S_PORTAL_TELEPORT, S_PORTAL_SPEED,
    N_SUB
};
constexpr int OBJ_FEAT = 5 + N_SUB + 1;  // var, dx, dy, w, h, alt tür one-hot, ek değer

struct ObjInfo {
    uint8_t cls = 0;   // ızgara bitleri
    uint8_t sub = 0;   // alt tür
    float extra = 0.f; // portal modu / yerçekimi yönü / boyut / hız
};

// Hız portalları obje ID'si ile tanınır (tipleri "Modifier")
float speedPortalValue(int id) {
    switch (id) {
        case 200: return 0.5f;   // yavaş
        case 201: return 1.0f;   // normal
        case 202: return 2.0f;   // hızlı
        case 203: return 3.0f;   // çok hızlı
        case 1334: return 4.0f;  // en hızlı
        default: return 0.f;
    }
}

ObjInfo classify(GameObject* o) {
    ObjInfo r;
    if (!o || o->m_isNoTouch) return r;
    if (float sp = speedPortalValue(o->m_objectID); sp > 0.f) {
        r.cls = C_PORTAL; r.sub = S_PORTAL_SPEED; r.extra = sp;
        return r;
    }
    using T = GameObjectType;
    auto set = [&](uint8_t c, uint8_t sub, float extra = 0.f) { r.cls = c; r.sub = sub; r.extra = extra; };
    switch (o->m_objectType) {
        case T::Solid: case T::Breakable:   set(C_SOLID, S_SOLID); break;
        case T::Slope:                      set(C_SLOPE, S_SLOPE); break;
        case T::Hazard: case T::AnimatedHazard: set(C_HAZARD, S_HAZARD); break;

        case T::YellowJumpRing:  set(C_ORB, S_ORB_YELLOW); break;
        case T::PinkJumpRing:    set(C_ORB, S_ORB_PINK); break;
        case T::RedJumpRing:     set(C_ORB, S_ORB_RED); break;
        case T::GravityRing:     set(C_ORB, S_ORB_BLUE); break;
        case T::GreenRing:       set(C_ORB, S_ORB_GREEN); break;
        case T::DropRing:        set(C_ORB, S_ORB_BLACK); break;
        case T::DashRing:        set(C_ORB | C_DASH, S_ORB_DASH); break;
        case T::GravityDashRing: set(C_ORB | C_DASH, S_ORB_GRAVDASH); break;
        case T::SpiderOrb:       set(C_ORB, S_ORB_SPIDER); break;
        case T::TeleportOrb:     set(C_ORB, S_ORB_TELEPORT); break;
        case T::CustomRing:      set(C_ORB, S_ORB_CUSTOM); break;

        case T::YellowJumpPad: set(C_PAD, S_PAD_YELLOW); break;
        case T::PinkJumpPad:   set(C_PAD, S_PAD_PINK); break;
        case T::RedJumpPad:    set(C_PAD, S_PAD_RED); break;
        case T::GravityPad:    set(C_PAD, S_PAD_BLUE); break;
        case T::SpiderPad:     set(C_PAD, S_PAD_SPIDER); break;

        // oyun modu portalları: ek değer = hangi mod
        case T::CubePortal:   set(C_PORTAL, S_PORTAL_MODE, 1.f / 8); break;
        case T::ShipPortal:   set(C_PORTAL, S_PORTAL_MODE, 2.f / 8); break;
        case T::BallPortal:   set(C_PORTAL, S_PORTAL_MODE, 3.f / 8); break;
        case T::UfoPortal:    set(C_PORTAL, S_PORTAL_MODE, 4.f / 8); break;
        case T::WavePortal:   set(C_PORTAL, S_PORTAL_MODE, 5.f / 8); break;
        case T::RobotPortal:  set(C_PORTAL, S_PORTAL_MODE, 6.f / 8); break;
        case T::SpiderPortal: set(C_PORTAL, S_PORTAL_MODE, 7.f / 8); break;
        case T::SwingPortal:  set(C_PORTAL, S_PORTAL_MODE, 8.f / 8); break;

        case T::InverseGravityPortal: set(C_PORTAL, S_PORTAL_GRAVITY, 1.f); break;
        case T::NormalGravityPortal:  set(C_PORTAL, S_PORTAL_GRAVITY, -1.f); break;
        case T::GravityTogglePortal:  set(C_PORTAL, S_PORTAL_GRAVITY, 0.f); break;
        case T::MiniSizePortal:       set(C_PORTAL, S_PORTAL_SIZE, 1.f); break;
        case T::RegularSizePortal:    set(C_PORTAL, S_PORTAL_SIZE, -1.f); break;
        case T::InverseMirrorPortal:  set(C_PORTAL, S_PORTAL_MIRROR, 1.f); break;
        case T::NormalMirrorPortal:   set(C_PORTAL, S_PORTAL_MIRROR, -1.f); break;
        case T::DualPortal:           set(C_PORTAL, S_PORTAL_DUAL, 1.f); break;
        case T::SoloPortal:           set(C_PORTAL, S_PORTAL_DUAL, -1.f); break;
        case T::TeleportPortal:       set(C_PORTAL, S_PORTAL_TELEPORT); break;
        default: break;  // dekor, trigger, collision block vb. -> yok say
    }
    return r;
}

struct ObjEntry {
    GameObject* obj;
    float x0;
    ObjInfo info;
};

// ---------------------------------------------------------------- bot durumu
struct Bot {
    rlnet::Client net;
    bool active = false;

    // trainer ayarları (CFG ile değişir)
    int repeat = 3;
    float timescale = 1.f;
    bool practice = false;
    float cpSpacing = 0.f;
    bool local = false;          // ağırlıklar varsa oyunda karar ver
    bool deterministic = false;  // değerlendirme modu: rastgelelik yok
    bool fastRender = false;     // hızlı mod: objeleri çizme, FPS düşür
    bool cfgDirty = false;

    // hızlı mod geri alma bilgisi
    bool fastApplied = false;
    double oldInterval = 1.0 / 60.0;

    // yerel çıkarım
    rlnn::PolicyNet policy;
    std::deque<std::vector<float>> stack;
    std::mt19937 rng{std::random_device{}()};
    float lastP1 = 0.5f;
    float clearHazard = 1e9f;   // oyuncu kutusundan en yakın tehlikeye boşluk (birim)
    float clearSolid = 1e9f;    // en yakın bloğa boşluk
    float clearAhead = 1e9f;    // önündeki (aynı yükseklik bandındaki) ilk engele yatay mesafe
    std::vector<float> badCpX;  // silinen (kurtarılamaz) checkpoint'lerin x'leri: buralara tekrar konmaz

    // bölüm durumu
    uint16_t ep = 0;
    int tick = 0;
    bool holding = false;
    bool dead = false;
    bool win = false;
    bool pendingReset = false;
    uint8_t resetMode = 0;            // 0 = baştan, 1 = son checkpoint, 2 = resetTarget sıradaki checkpoint
    uint16_t resetDrop = NO_INDEX;    // başlamadan önce silinecek checkpoint sırası
    uint16_t resetTarget = 0;

    std::vector<ObjEntry> objs;
    bool built = false;

    CCLabelBMFont* label = nullptr;
    std::string text = "AI: baglaniyor...";

    // bağlantı (koparsa otomatik yeniden bağlanmak için)
    bool wantConnect = false;
    std::string host;
    uint16_t port = 0;
    int32_t levelID = 0;
    std::string levelName;
    float levelLength = 0.f;
    double nextReconnectMs = 0.0;

    // performans ölçümü (otomatik ayar için saniyede bir trainer'a gider)
    using Clock = std::chrono::steady_clock;
    Clock::time_point perfStart = Clock::now();
    Clock::time_point lastFrame = Clock::now();
    int perfFrames = 0, perfTicks = 0, perfDecisions = 0;
    double perfBotMs = 0.0, perfWorstFrameMs = 0.0;
    bool perfInvalid = false;  // duraklatma / arka plan: bu saniyenin ölçümü ayar için kullanılmaz
};

Bot g;

void resetBotState() {
    g.net.close();
    g.active = false;
    g.repeat = 3; g.timescale = 1.f; g.practice = false; g.cpSpacing = 0.f;
    g.local = false; g.deterministic = false; g.fastRender = false; g.cfgDirty = false;
    g.fastApplied = false;
    g.policy = rlnn::PolicyNet{};
    g.stack.clear(); g.lastP1 = 0.5f;
    g.badCpX.clear();
    g.ep = 0; g.tick = 0; g.holding = false; g.dead = false; g.win = false;
    g.pendingReset = false; g.resetMode = 0; g.resetDrop = NO_INDEX; g.resetTarget = 0;
    g.objs.clear(); g.built = false;
    g.label = nullptr; g.text = "AI: baglaniyor...";
    g.perfStart = g.lastFrame = Bot::Clock::now();
    g.perfFrames = g.perfTicks = g.perfDecisions = 0;
    g.perfBotMs = g.perfWorstFrameMs = 0.0;
    g.perfInvalid = false;
    g.wantConnect = false;
    g.nextReconnectMs = 0.0;
}

double msSince(Bot::Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Bot::Clock::now() - t).count();
}

// Saniyede bir: gerçek FPS, hedef FPS, botun harcadığı süre, fizik adımı ve karar sayısı
void sendPerf() {
    double el = msSince(g.perfStart);
    if (el < 1000.0) return;
    double sec = el / 1000.0;
    rlnet::Writer w;
    w.put<float>(static_cast<float>(g.perfFrames / sec));                                     // gerçek FPS
    w.put<float>(static_cast<float>(1.0 / std::max(1e-4, CCDirector::get()->getAnimationInterval())));  // hedef FPS
    w.put<float>(static_cast<float>(g.perfBotMs / sec));                                      // bot ms / saniye
    w.put<float>(static_cast<float>(g.perfTicks / sec));                                      // fizik adımı / saniye
    w.put<float>(static_cast<float>(g.perfDecisions / sec));                                  // karar / saniye
    // Oyunun GERCEK kullandigi zaman olcegi (hedef degil): GD bilesen reset'te olcegi 1x'e
    // dondurebiliyor; trainer'a hedefi raporlersek ayarlayici yanlis bilgi alir ve hiz
    // oyunda hic uygulanmiyor sanilir. Bu yuzden scheduler'dan okuyoruz.
    w.put<float>(CCDirector::get()->getScheduler()->getTimeScale());
    w.put<uint16_t>(static_cast<uint16_t>(g.repeat));
    w.put<float>(static_cast<float>(g.perfWorstFrameMs));                                     // en uzun kare (takılma)
    w.put<uint8_t>(g.fastApplied ? 1 : 0);
    // geçersiz: duraklatıldı ya da uygulama arka plandaydı (250 ms'den uzun kare)
    w.put<uint8_t>((g.perfInvalid || g.perfWorstFrameMs > 250.0) ? 0 : 1);
    g.net.sendFrame(MSG_PERF, w.buf);
    g.perfStart = Bot::Clock::now();
    g.perfFrames = g.perfTicks = g.perfDecisions = 0;
    g.perfBotMs = g.perfWorstFrameMs = 0.0;
    g.perfInvalid = false;
}

void restoreRender(GJBaseGameLayer* layer) {
    if (!g.fastApplied) return;
    CCDirector::get()->setAnimationInterval(g.oldInterval);
    if (layer && layer->m_objectLayer) layer->m_objectLayer->setVisible(true);
    g.fastApplied = false;
}

void stopBot(char const* reason) {
    if (g.active && reason) {
        Notification::create(fmt::format("RL Bot: {} - yeniden baglaniliyor", reason), NotificationIcon::Warning)->show();
    }
    g.active = false;
    g.net.close();
    g.policy = rlnn::PolicyNet{};  // yeni trainer kendi ağırlıklarını gönderecek
    g.stack.clear();
    g.nextReconnectMs = 0.0;
    CCDirector::get()->getScheduler()->setTimeScale(1.f);
}

// Trainer'a bağlan ve HELLO gönder. timeoutMs: bölüm girişinde uzun, yeniden denemede kısa (kare takılmasın)
bool connectTrainer(int timeoutMs) {
    if (!g.net.connect(g.host, g.port, timeoutMs)) return false;
    rlnet::Writer w;
    w.put<uint16_t>(PROTO_VERSION);
#if defined(GEODE_IS_ANDROID)
    w.put<uint8_t>(1);
#elif defined(GEODE_IS_WINDOWS)
    w.put<uint8_t>(2);
#elif defined(GEODE_IS_MACOS)
    w.put<uint8_t>(3);
#else
    w.put<uint8_t>(4);
#endif
    w.put<int32_t>(g.levelID);
    w.put<float>(g.levelLength);
    w.putStr(g.levelName);
    if (!g.net.sendFrame(MSG_HELLO, w.buf)) { g.net.close(); return false; }
    g.active = true;
    g.perfStart = g.lastFrame = Bot::Clock::now();
    g.perfFrames = g.perfTicks = g.perfDecisions = 0;
    g.perfBotMs = g.perfWorstFrameMs = 0.0;
    return true;
}

void buildObjects(PlayLayer* pl) {
    g.objs.clear();
    g.built = true;
    if (!pl->m_objects) return;
    g.objs.reserve(pl->m_objects->count());
    for (auto* o : CCArrayExt<GameObject*>(pl->m_objects)) {
        auto info = classify(o);
        if (!info.cls) continue;
        g.objs.push_back({o, o->getPositionX(), info});
    }
    std::sort(g.objs.begin(), g.objs.end(), [](auto& a, auto& b) { return a.x0 < b.x0; });
    log::info("RL Bot: {} ilgili obje indekslendi", g.objs.size());
}

// ---------------------------------------------------------------- checkpoint yardımcıları
float cpXOf(CCObject* o) {
    auto* cp = static_cast<CheckpointObject*>(o);
    return (cp && cp->m_player1Checkpoint) ? cp->m_player1Checkpoint->m_position.x : 0.f;
}

int cpCount(PlayLayer* pl) {
    return pl->m_checkpointArray ? static_cast<int>(pl->m_checkpointArray->count()) : 0;
}

float lastCheckpointX(PlayLayer* pl, int& count) {
    count = cpCount(pl);
    float x = -1e9f;
    for (int i = 0; i < count; ++i) x = std::max(x, cpXOf(pl->m_checkpointArray->objectAtIndex(i)));
    return x;
}

// checkpoint dizisini x'e göre sırala (yer değiştirme ile; nesneler serbest bırakılmaz)
void sortCheckpoints(PlayLayer* pl) {
    int n = cpCount(pl);
    auto* arr = pl->m_checkpointArray;
    for (int i = 1; i < n; ++i)
        for (int j = i; j > 0 && cpXOf(arr->objectAtIndex(j - 1)) > cpXOf(arr->objectAtIndex(j)); --j)
            arr->exchangeObjectAtIndex(j - 1, j);
}

// k. checkpoint'i sil (GD sadece sondakini silebildiği için önce sona taşı)
void removeCheckpointAt(PlayLayer* pl, int k) {
    int n = cpCount(pl);
    if (k < 0 || k >= n) return;
    if (k != n - 1) pl->m_checkpointArray->exchangeObjectAtIndex(k, n - 1);
    pl->removeCheckpoint(false);
    sortCheckpoints(pl);
}

// ---------------------------------------------------------------- gözlem
// Gözlemi ikili olarak yaz. Ham vektör (skaler + obje listesi) kare yığınına da eklenir.
std::vector<uint8_t> buildObs(PlayLayer* pl, bool terminal) {
    if (!g.built) buildObjects(pl);

    auto* p = pl->m_player1;
    float px = p->m_position.x;
    float py = p->m_position.y;
    bool flip = p->m_isUpsideDown;

    uint8_t grid[GW * GH] = {};
    struct Near { float dx, dy, w, h; ObjInfo info; };
    std::vector<Near> nearObjs;
    nearObjs.reserve(64);

    auto mark = [&](float x0, float x1, float y0, float y1, uint8_t bits) {
        int c0 = static_cast<int>(std::floor((x0 - GX0) / CELL));
        int c1 = static_cast<int>(std::floor((x1 - GX0 - 0.01f) / CELL));
        int r0 = static_cast<int>(std::floor((y0 - GY0) / CELL));
        int r1 = static_cast<int>(std::floor((y1 - GY0 - 0.01f) / CELL));
        c0 = std::max(c0, 0); r0 = std::max(r0, 0);
        c1 = std::min(c1, GW - 1); r1 = std::min(r1, GH - 1);
        for (int r = r0; r <= r1; ++r)
            for (int c = c0; c <= c1; ++c) grid[r * GW + c] |= bits;
    };

    // zemin (yerçekimi ters ise ızgara dikey çevrilir). Sadece küp/robotta sabit; diğer modlarda zemin ve
    // tavan portala göre konumlanır, yanlış bilgi vermemek için çizilmez (portal yüksekliği skaler olarak gider)
    bool groundMode = !(p->m_isShip || p->m_isBird || p->m_isBall || p->m_isDart || p->m_isSpider || p->m_isSwing);
    if (groundMode) {
        float fy = FLOOR_Y - py;
        if (!flip) mark(GX0, GX0 + GW * CELL, GY0, fy, C_FLOOR);
        else mark(GX0, GX0 + GW * CELL, -fy, -GY0, C_FLOOR);
    }

    constexpr float MARGIN = 400.f;
    float qx0 = px + GX0 - MARGIN;
    float qx1 = px + GX0 + GW * CELL + MARGIN;
    auto it = std::lower_bound(g.objs.begin(), g.objs.end(), qx0, [](ObjEntry const& e, float v) { return e.x0 < v; });
    for (; it != g.objs.end() && it->x0 <= qx1; ++it) {
        auto* o = it->obj;
        if (o->m_isGroupDisabled) continue;
        auto const& r = o->getObjectRect();
        float x0 = r.getMinX() - px, x1 = r.getMaxX() - px;
        float y0 = r.getMinY() - py, y1 = r.getMaxY() - py;
        if (flip) { float a = -y1, b = -y0; y0 = a; y1 = b; }
        if (x1 < GX0 || x0 > GX0 + GW * CELL) continue;
        mark(x0, x1, y0, y1, it->info.cls);
        if (x1 > -15.f && std::abs(y0 + y1) * 0.5f < 300.f) {
            nearObjs.push_back({x0, y0, x1 - x0, y1 - y0, it->info});
        }
    }
    // checkpoint güvenliği için: oyuncunun 30x30 kutusu ile en yakın tehlike/blok arasındaki boşluk
    g.clearHazard = g.clearSolid = g.clearAhead = 1e9f;
    for (auto const& n : nearObjs) {
        float gx = std::max({0.f, n.dx - 15.f, -15.f - (n.dx + n.w)});
        float gy = std::max({0.f, n.dy - 15.f, -15.f - (n.dy + n.h)});
        float gap = std::max(gx, gy);
        bool danger = n.info.cls & (C_HAZARD | C_SOLID | C_SLOPE);
        if (n.info.cls & C_HAZARD) g.clearHazard = std::min(g.clearHazard, gap);
        if (n.info.cls & (C_SOLID | C_SLOPE)) g.clearSolid = std::min(g.clearSolid, gap);
        // önümüzde, oyuncunun ±2 blok yükseklik bandına giren ilk engel
        if (danger && n.dx > 15.f && n.dy < 60.f && n.dy + n.h > -60.f)
            g.clearAhead = std::min(g.clearAhead, n.dx - 15.f);
    }

    std::sort(nearObjs.begin(), nearObjs.end(), [](Near const& a, Near const& b) {
        return std::max(a.dx, 0.f) + std::abs(a.dy) * 0.25f < std::max(b.dx, 0.f) + std::abs(b.dy) * 0.25f;
    });

    // skaler özellikler
    std::vector<float> s;
    bool cube = !(p->m_isShip || p->m_isBird || p->m_isBall || p->m_isDart || p->m_isRobot || p->m_isSpider || p->m_isSwing);
    float yv = static_cast<float>(p->m_yVelocity) * (flip ? -1.f : 1.f);
    s.push_back(yv);
    s.push_back((py - FLOOR_Y) / 300.f);
    s.push_back(p->m_isOnGround ? 1.f : 0.f);
    s.push_back(flip ? 1.f : 0.f);
    s.push_back(p->m_vehicleSize < 0.9f ? 1.f : 0.f);
    s.push_back(p->m_playerSpeed);
    s.push_back(cube ? 1.f : 0.f);
    s.push_back(p->m_isShip ? 1.f : 0.f);
    s.push_back(p->m_isBall ? 1.f : 0.f);
    s.push_back(p->m_isBird ? 1.f : 0.f);
    s.push_back(p->m_isDart ? 1.f : 0.f);
    s.push_back(p->m_isRobot ? 1.f : 0.f);
    s.push_back(p->m_isSpider ? 1.f : 0.f);
    s.push_back(p->m_isSwing ? 1.f : 0.f);
    s.push_back(g.holding ? 1.f : 0.f);
    s.push_back(pl->m_gameState.m_isDualMode ? 1.f : 0.f);
    s.push_back(p->m_isDashing ? 1.f : 0.f);
    s.push_back(p->m_isOnSlope ? 1.f : 0.f);
    float len = std::max(pl->m_levelLength, 1.f);
    s.push_back(std::clamp(px / len, 0.f, 1.2f));
    // son oyun modu portalının yüksekliği (uçan modlarda zemin/tavan buna göre)
    s.push_back((pl->m_gameState.m_portalY - py) / 300.f * (flip ? -1.f : 1.f));

    std::vector<float> objf;
    objf.reserve(KOBJ * OBJ_FEAT);
    for (int i = 0; i < KOBJ; ++i) {
        size_t base = objf.size();
        objf.insert(objf.end(), OBJ_FEAT, 0.f);
        if (i >= static_cast<int>(nearObjs.size())) continue;
        auto& n = nearObjs[i];
        float* f = objf.data() + base;
        f[0] = 1.f;
        f[1] = n.dx / 300.f; f[2] = n.dy / 300.f; f[3] = n.w / 60.f; f[4] = n.h / 60.f;
        f[5 + n.info.sub] = 1.f;
        f[5 + N_SUB] = n.info.extra;
    }

    // kare yığını (trainer ile aynı kural: bölüm başında ilk vektörle doldur)
    {
        std::vector<float> raw(s);
        raw.insert(raw.end(), objf.begin(), objf.end());
        size_t fs = g.policy.ready() ? static_cast<size_t>(g.policy.fs) : 1;
        if (g.stack.size() != fs) {
            g.stack.clear();
            for (size_t i = 0; i < fs; ++i) g.stack.push_back(raw);
        } else {
            g.stack.pop_front();
            g.stack.push_back(std::move(raw));
        }
    }

    int nCp = 0;
    float cpX = lastCheckpointX(pl, nCp);

    rlnet::Writer w;
    uint8_t flags = (g.dead ? 1 : 0) | (g.win ? 2 : 0) | (g.holding ? 4 : 0) | (pl->m_isPracticeMode ? 8 : 0);
    w.put<uint8_t>(flags);
    w.put<uint16_t>(g.ep);
    w.put<float>(px);
    w.put<float>(py);
    w.put<float>(pl->m_levelLength);
    w.put<float>(pl->getCurrentPercent());
    w.put<uint16_t>(static_cast<uint16_t>(nCp));
    w.put<float>(nCp ? cpX : 0.f);
    w.put<uint16_t>(static_cast<uint16_t>(s.size()));
    for (float v : s) w.put<float>(v);
    w.put<uint16_t>(static_cast<uint16_t>(objf.size()));
    for (float v : objf) w.put<float>(v);
    w.put<uint8_t>(GW);
    w.put<uint8_t>(GH);
    w.putBytes(grid, sizeof(grid));
    // checkpoint listesi: sadece terminal gözlemde (trainer başlangıç noktası seçer)
    if (terminal && nCp > 0) {
        w.put<uint16_t>(static_cast<uint16_t>(nCp));
        for (int i = 0; i < nCp; ++i) w.put<float>(cpXOf(pl->m_checkpointArray->objectAtIndex(i)));
    } else {
        w.put<uint16_t>(0);
    }
    return std::move(w.buf);
}

// ---------------------------------------------------------------- gelen mesajlar
void applyCfg(std::vector<uint8_t> const& payload) {
    rlnet::Reader r(payload);
    g.repeat = std::max<int>(1, r.get<uint16_t>(3));
    g.timescale = std::clamp(r.get<float>(1.f), 0.1f, 50.f);
    g.practice = r.get<uint8_t>(0) != 0;
    g.cpSpacing = r.get<float>(0.f);
    g.local = r.get<uint8_t>(0) != 0;
    g.deterministic = r.get<uint8_t>(0) != 0;
    g.fastRender = r.get<uint8_t>(0) != 0;
    g.cfgDirty = true;
}

void readReset(std::vector<uint8_t> const& payload) {
    rlnet::Reader r(payload);
    g.resetMode = r.get<uint8_t>(0);
    r.get<uint8_t>(0);
    g.resetDrop = r.get<uint16_t>(NO_INDEX);
    g.resetTarget = r.get<uint16_t>(0);
}

// ACT/RESET dışındaki mesajlar (her yerde aynı şekilde işlenir)
void handleMisc(uint8_t type, std::vector<uint8_t> const& payload) {
    rlnet::Reader r(payload);
    switch (type) {
        case MSG_CFG: applyCfg(payload); break;
        case MSG_TEXT: g.text = r.getStr(); break;
        case MSG_WEIGHTS: {
            bool first = !g.policy.ready();
            if (g.policy.load(payload.data(), payload.size())) {
                if (first) log::info("RL Bot: agirliklar alindi (v{}), oyun ici karar aktif", g.policy.version);
            } else {
                log::warn("RL Bot: agirlik paketi okunamadi ({} bayt)", payload.size());
            }
            break;
        }
        default: break;
    }
}

bool useLocal() {
    return g.local && g.policy.ready() && !g.stack.empty()
        && static_cast<int>(g.stack.front().size()) == g.policy.rawDim
        && static_cast<int>(g.stack.size()) == g.policy.fs;
}

// Trainer'a gözlem gönder ve ACT veya RESET gelene kadar bekle.
// Dönüş: -1 hata, 0 bırak, 1 bas, 2 reset
int exchange(PlayLayer* pl, bool terminal) {
    auto payload = buildObs(pl, terminal);
    payload.push_back(0);  // aksiyon yok: trainer karar versin
    if (!g.net.sendFrame(MSG_OBS, payload)) {
        stopBot(g.net.lastError().c_str());
        return -1;
    }
    while (true) {
        uint8_t type = 0;
        std::vector<uint8_t> in;
        if (!g.net.recvFrame(type, in, RECV_TIMEOUT_MS)) {
            stopBot(g.net.lastError().c_str());
            return -1;
        }
        if (type == MSG_ACT) return rlnet::Reader(in).get<uint8_t>(0) ? 1 : 0;
        if (type == MSG_RESET) { readReset(in); return 2; }
        handleMisc(type, in);
    }
}

// Kararı oyunun içinde ver, gözlemi + kararı beklemeden gönder. Dönüş: -1 hata, 0/1 aksiyon
int localStep(PlayLayer* pl) {
    auto payload = buildObs(pl, false);
    if (!useLocal()) {  // boyut uyuşmazlığı vb: bu adımı trainer'a sor
        payload.push_back(0);
        if (!g.net.sendFrame(MSG_OBS, payload)) { stopBot(g.net.lastError().c_str()); return -1; }
        while (true) {
            uint8_t type = 0;
            std::vector<uint8_t> in;
            if (!g.net.recvFrame(type, in, RECV_TIMEOUT_MS)) { stopBot(g.net.lastError().c_str()); return -1; }
            if (type == MSG_ACT) return rlnet::Reader(in).get<uint8_t>(0) ? 1 : 0;
            if (type == MSG_RESET) { readReset(in); g.pendingReset = true; return 0; }
            handleMisc(type, in);
        }
    }
    std::vector<float> vec;
    vec.reserve(static_cast<size_t>(g.policy.vecDim));
    for (auto const& v : g.stack) vec.insert(vec.end(), v.begin(), v.end());
    // ızgara buildObs çıktısının içinde: başlıktan sonra skaler + obje + 2 bayt boyut
    size_t gridOff = payload.size() - 2 - GW * GH;  // sondaki u16 checkpoint sayısı (0)
    float out[2];
    g.policy.forward(vec.data(), payload.data() + gridOff, out);

    std::uniform_real_distribution<float> U(0.f, 1.f);
    int a;
    float p1;
    if (g.policy.head == 0) {
        p1 = 1.f / (1.f + std::exp(out[0] - out[1]));
        a = g.deterministic ? (p1 > 0.5f) : (U(g.rng) < p1);
    } else {
        if (!g.deterministic && U(g.rng) < g.policy.epsilon) a = U(g.rng) < 0.5f;
        else a = out[1] > out[0];
        p1 = static_cast<float>(a);
    }
    g.lastP1 = p1;
    payload.push_back(1);
    payload.push_back(static_cast<uint8_t>(a));
    auto pp = reinterpret_cast<uint8_t const*>(&p1);
    payload.insert(payload.end(), pp, pp + 4);
    if (!g.net.sendFrame(MSG_OBS, payload)) { stopBot(g.net.lastError().c_str()); return -1; }
    return a;
}

void setHold(GJBaseGameLayer* layer, bool hold) {
    if (hold == g.holding) return;
    g.holding = hold;
    layer->handleButton(hold, 1, true);
}

} // namespace

// ======================================================================= hooks

class $modify(RLPlayLayer, PlayLayer) {
    bool init(GJGameLevel* level, bool dontCreateObjects) {
        if (!PlayLayer::init(level, dontCreateObjects)) return false;

        resetBotState();  // önceki bölümden kalan durumu temizle
        if (!Mod::get()->getSettingValue<bool>("enabled")) return true;
        if (m_isPlatformer) {
            Notification::create("RL Bot: platformer bolumler desteklenmiyor", NotificationIcon::Warning)->show();
            return true;
        }

        g.host = Mod::get()->getSettingValue<std::string>("host");
        g.port = static_cast<uint16_t>(Mod::get()->getSettingValue<int64_t>("port"));
        g.levelID = level ? level->m_levelID.value() : 0;
        g.levelName = level ? std::string(level->m_levelName) : std::string("?");
        g.levelLength = m_levelLength;
        g.wantConnect = true;
        bool ok = connectTrainer(2500);
        if (!ok) {
            Notification::create(fmt::format("RL Bot: {} ({}:{}) - arka planda denenecek", g.net.lastError(), g.host, g.port),
                                 NotificationIcon::Error)->show();
        }

        if (Mod::get()->getSettingValue<bool>("overlay")) {
            g.label = CCLabelBMFont::create(g.text.c_str(), "chatFont.fnt");
            g.label->setAnchorPoint({0.f, 1.f});
            g.label->setScale(0.55f);
            auto win = CCDirector::get()->getWinSize();
            g.label->setPosition({5.f, win.height - 5.f});
            g.label->setOpacity(200);
            this->addChild(g.label, 1000);
        }
        this->schedule(schedule_selector(RLPlayLayer::rlFrame));
        if (ok) Notification::create(fmt::format("RL Bot baglandi: {}:{}", g.host, g.port), NotificationIcon::Success)->show();
        return true;
    }

    void applyRenderMode() {
        auto* dir = CCDirector::get();
        if (g.fastRender && !g.fastApplied) {
            g.oldInterval = dir->getAnimationInterval();
            dir->setAnimationInterval(1.0 / 20.0);  // saniyede 20 kare çiz, fizik aynı hızda sürer
            if (m_objectLayer) m_objectLayer->setVisible(false);
            g.fastApplied = true;
        } else if (!g.fastRender && g.fastApplied) {
            restoreRender(this);
        }
    }

    void doReset() {
        g.pendingReset = false;
        setHold(this, false);
        int n = cpCount(this);
        if (m_isPracticeMode && n > 0) {
            if (g.resetDrop != NO_INDEX && g.resetDrop < n) {
                g.badCpX.push_back(cpXOf(m_checkpointArray->objectAtIndex(g.resetDrop)));
                removeCheckpointAt(this, g.resetDrop);
            }
            sortCheckpoints(this);
            n = cpCount(this);
        }
        g.dead = g.win = false;
        if (m_isPracticeMode && g.resetMode == 2 && g.resetTarget < n) {
            // GD her zaman SON checkpoint'ten başlatır: hedefi geçici olarak sona taşı
            int k = g.resetTarget, last = n - 1;
            if (k != last) m_checkpointArray->exchangeObjectAtIndex(k, last);
            this->resetLevel();
            if (k != last) m_checkpointArray->exchangeObjectAtIndex(k, last);
        } else if (m_isPracticeMode && g.resetMode >= 1 && n > 0) {
            this->resetLevel();
        } else if (m_isPracticeMode) {
            this->resetLevelFromStart();
        } else {
            this->resetLevel();
        }
        g.holding = false;
        g.dead = g.win = false;  // reset sırasında tetiklenen sahte ölümleri yok say
        g.tick = 0;
        g.stack.clear();
        ++g.ep;
        g.resetMode = 0; g.resetDrop = NO_INDEX; g.resetTarget = 0;
    }

    // Her karede bir kez: gelen mesajlar, reset, checkpoint, ayar uygulama, overlay
    void rlFrame(float) {
        if (!g.active) {
            restoreRender(this);
            if (g.holding) setHold(this, false);
            // trainer kapandı/yeniden başladı: 3 sn'de bir kısa zaman aşımıyla tekrar dene
            if (g.wantConnect) {
                double now = std::chrono::duration<double, std::milli>(Bot::Clock::now().time_since_epoch()).count();
                if (now >= g.nextReconnectMs) {
                    g.nextReconnectMs = now + 3000.0;
                    if (connectTrainer(300)) {
                        Notification::create("RL Bot yeniden baglandi", NotificationIcon::Success)->show();
                        g.resetMode = 0; g.resetDrop = NO_INDEX; g.resetTarget = 0;
                        g.dead = g.win = false;
                        g.pendingReset = true;  // temiz bir bölümle başla
                    }
                }
            }
            if (g.label) { g.label->setString(g.wantConnect ? "AI: trainer bekleniyor..." : "AI: bagli degil"); }
            if (!g.active) return;
        }
        if (m_isPaused) g.perfInvalid = true;
        auto frameT0 = Bot::Clock::now();
        g.perfWorstFrameMs = std::max(g.perfWorstFrameMs, std::chrono::duration<double, std::milli>(frameT0 - g.lastFrame).count());
        g.lastFrame = frameT0;
        ++g.perfFrames;

        // bekleyen mesajları bloklamadan oku (ağırlıklar, ayar, zaman aşımı reset'i, yazı)
        for (int i = 0; i < 32; ++i) {
            uint8_t type = 0;
            std::vector<uint8_t> in;
            if (!g.net.pollFrame(type, in)) {
                if (!g.net.isOpen()) { stopBot(g.net.lastError().c_str()); restoreRender(this); return; }
                break;
            }
            if (type == MSG_RESET) { readReset(in); g.pendingReset = true; }
            else handleMisc(type, in);
        }

        if (g.cfgDirty) {
            g.cfgDirty = false;
            CCDirector::get()->getScheduler()->setTimeScale(g.timescale);
            if (g.practice != m_isPracticeMode) this->togglePracticeMode(g.practice);
            applyRenderMode();
        }
        // Speedhack (zaman olcegi): oyun seviye yeniden baslatmada veya pause/resume'da
        // scheduler olcegini 1x'e donebiliyor. Hedef olcegi her karede koruyoruz,
        // yoksa hiz bir anda 1x'e dusuyor ve "hizhack calismiyor" gibi gorunuyor.
        {
            auto* sch = CCDirector::get()->getScheduler();
            if (std::fabs(sch->getTimeScale() - g.timescale) > 1e-3f) {
                sch->setTimeScale(g.timescale);
            }
        }

        // Ölüm/bitiş: terminal gözlemi gönder, trainer'dan reset bekle (bölüm başına bir kez)
        if ((g.dead || g.win) && !g.pendingReset) {
            int r = exchange(this, true);
            if (r < 0) { restoreRender(this); return; }
            if (r != 2) { g.resetMode = 0; g.resetDrop = NO_INDEX; }
            g.pendingReset = true;
        }

        if (g.pendingReset) doReset();

        // Otomatik checkpoint (Go-Explore tarzı müfredat için)
        auto* p = m_player1;
        if (m_isPracticeMode && g.cpSpacing > 0.f && p && !p->m_isDead && !g.dead && !g.win) {
            int n = 0;
            float last = lastCheckpointX(this, n);
            float base = n ? last : 0.f;
            // son reset'ten en az ~0.5 sn sonra, dash sırasında değil ve:
            //  - zıplama modlarında: yerdeyken, yakında diken yokken
            //  - uçan modlarda (ship/UFO/wave/swing): havadayken de olur, ama etrafta 1,5 blok boşluk varsa
            bool flying = p->m_isShip || p->m_isBird || p->m_isDart || p->m_isSwing;
            bool safe = flying ? (g.clearHazard > 45.f && g.clearSolid > 45.f && g.clearAhead > 120.f)
                               : (p->m_isOnGround && g.clearHazard > 20.f);
            // daha önce kurtarılamaz çıkan bir checkpoint'in 3 blok yakınına tekrar koyma
            float px = p->m_position.x;
            bool nearBad = std::any_of(g.badCpX.begin(), g.badCpX.end(), [px](float b) { return std::abs(px - b) < 90.f; });
            bool stable = safe && !nearBad && !p->m_isDashing && g.tick > 120;
            if (p->m_position.x > base + g.cpSpacing && stable) this->markCheckpoint();
        }

        g.perfBotMs += msSince(frameT0);
        if (g.active) sendPerf();

        if (g.label) {
            std::string t = g.text;
            if (useLocal()) t += fmt::format(" | yerel v{}", g.policy.version);
            if (g.fastApplied) t += " | HIZLI MOD";
            g.label->setString(t.c_str());
        }
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        if (!g.active || object == m_anticheatSpike) return PlayLayer::destroyPlayer(player, object);
        // Ölüm animasyonu/gecikmesi yok: bayrağı kaldır, reset'i biz yapacağız
        if (player == m_player1 || player == m_player2) g.dead = true;
    }

    void levelComplete() {
        if (!g.active) return PlayLayer::levelComplete();
        g.win = true;
    }

    void delayedResetLevel() {
        if (g.active) return;  // reset kontrolü bizde
        PlayLayer::delayedResetLevel();
    }

    void onQuit() {
        restoreRender(this);
        g.wantConnect = false;
        stopBot(nullptr);
        g.label = nullptr;
        g.objs.clear();
        g.built = false;
        PlayLayer::onQuit();
    }
};

class $modify(RLBaseLayer, GJBaseGameLayer) {
    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        auto* pl = PlayLayer::get();
        if (g.active && pl && static_cast<GJBaseGameLayer*>(pl) == this && !g.dead && !g.win && !g.pendingReset && m_started) {
            // bitiş için yedek kontrol
            if (m_player1 && m_player1->m_position.x >= m_levelLength && m_levelLength > 0.f) {
                g.win = true;
            } else if (g.tick % g.repeat == 0) {
                auto t0 = Bot::Clock::now();
                ++g.perfDecisions;
                if (g.local && g.policy.ready()) {
                    int a = localStep(pl);
                    if (a >= 0 && !g.pendingReset) setHold(this, a == 1);
                } else {
                    int a = exchange(pl, false);
                    if (a == 2) g.pendingReset = true;
                    else if (a >= 0) setHold(this, a == 1);
                }
                g.perfBotMs += msSince(t0);
            }
            ++g.tick;
            ++g.perfTicks;
        }
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }
};
