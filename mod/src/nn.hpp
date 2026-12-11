#pragma once
// Oyun içinde karar vermek için politika ağının ileri geçişi (inference).
// Mimari trainer/model.py ile birebir aynı; ağırlıklar trainer'dan MSG_WEIGHTS ile gelir
// (format: trainer/agents.py -> BaseAgent.weights_blob). Geode'dan bağımsızdır, ayrı test edilebilir.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rlnn {

constexpr int N_BITS = 8;

class PolicyNet {
public:
    uint32_t version = 0;
    uint8_t head = 0;  // 0 = PPO (logits), 1 = DQN (avantaj)
    float epsilon = 0.f;
    int fs = 1, rawDim = 0, vecDim = 0, gh = 0, gw = 0, ch = 0, hid = 0;

    bool ready() const { return version != 0; }

    // Başarısız olursa false; önceki ağırlıklar korunur.
    bool load(uint8_t const* p, size_t n) {
        size_t off = 0;
        auto rd = [&](void* dst, size_t sz) {
            if (off + sz > n) return false;
            std::memcpy(dst, p + off, sz);
            off += sz;
            return true;
        };
        uint32_t ver; uint8_t hd; float eps; uint16_t h[6];  // fs, rawDim, gh, gw, ch, hidden
        if (!rd(&ver, 4) || !rd(&hd, 1) || !rd(&eps, 4) || !rd(h, sizeof(h))) return false;
        PolicyNet t;
        t.version = ver; t.head = hd; t.epsilon = eps;
        t.fs = h[0]; t.rawDim = h[1]; t.gh = h[2]; t.gw = h[3]; t.ch = h[4]; t.hid = h[5];
        t.vecDim = t.fs * t.rawDim;
        if (t.vecDim <= 0 || t.gh <= 0 || t.gw <= 0 || t.ch <= 0 || t.hid <= 1) return false;
        t.h2 = (t.gh - 1) / 2 + 1; t.w2 = (t.gw - 1) / 2 + 1;
        t.h3 = (t.h2 - 1) / 2 + 1; t.w3 = (t.w2 - 1) / 2 + 1;
        t.flat = 2 * t.ch * t.h3 * t.w3;
        auto vec = [&](std::vector<float>& v, size_t cnt) {
            v.resize(cnt);
            return rd(v.data(), cnt * 4);
        };
        int c = t.ch, c2 = 2 * t.ch, H = t.hid;
        bool ok = vec(t.mean, t.vecDim) && vec(t.invStd, t.vecDim)
            && vec(t.c1w, size_t(c) * N_BITS * 9) && vec(t.c1b, c)
            && vec(t.c2w, size_t(c2) * c * 9) && vec(t.c2b, c2)
            && vec(t.c3w, size_t(c2) * c2 * 9) && vec(t.c3b, c2)
            && vec(t.gfw, size_t(H) * t.flat) && vec(t.gfb, H)
            && vec(t.v1w, size_t(H) * t.vecDim) && vec(t.v1b, H)
            && vec(t.v2w, size_t(H) * H) && vec(t.v2b, H)
            && vec(t.fw, size_t(H) * 2 * H) && vec(t.fb, H);
        if (!ok) return false;
        if (t.head == 0) {
            ok = vec(t.a1w, size_t(2) * H) && vec(t.a1b, 2);
        } else {
            int h2 = H / 2;
            ok = vec(t.a1w, size_t(h2) * H) && vec(t.a1b, h2) && vec(t.a2w, size_t(2) * h2) && vec(t.a2b, 2);
        }
        if (!ok || off != n) return false;
        *this = std::move(t);
        return true;
    }

    // vecRaw: fs*rawDim ham (normalize edilmemiş) değer, grid: gh*gw bit maskesi. out: 2 değer
    void forward(float const* vecRaw, uint8_t const* grid, float out[2]) {
        int c = ch, c2 = 2 * ch, H = hid;
        // ---- conv1 (seyrek: sadece dolu hücrelerden dağıt)
        b1.assign(size_t(c) * gh * gw, 0.f);
        for (int o = 0; o < c; ++o) std::fill_n(&b1[size_t(o) * gh * gw], gh * gw, c1b[o]);
        for (int r = 0; r < gh; ++r) {
            for (int col = 0; col < gw; ++col) {
                uint8_t bits = grid[r * gw + col];
                if (!bits) continue;
                for (int k = 0; k < N_BITS; ++k) {
                    if (!(bits & (1 << k))) continue;
                    for (int dy = 0; dy < 3; ++dy) {
                        int y = r - dy + 1;
                        if (y < 0 || y >= gh) continue;
                        for (int dx = 0; dx < 3; ++dx) {
                            int x = col - dx + 1;
                            if (x < 0 || x >= gw) continue;
                            float* dst = &b1[size_t(y) * gw + x];
                            float const* w = &c1w[(size_t(k) * 3 + dy) * 3 + dx];
                            size_t ostride = size_t(N_BITS) * 9, pstride = size_t(gh) * gw;
                            for (int o = 0; o < c; ++o) dst[o * pstride] += w[o * ostride];
                        }
                    }
                }
            }
        }
        relu(b1);
        conv_s2(b1, c, gh, gw, c2w, c2b, c2, h2, w2, b2);
        conv_s2(b2, c2, h2, w2, c3w, c3b, c2, h3, w3, b3);
        // ---- grid fc
        gfeat.resize(H);
        linear(gfw, gfb, b3.data(), flat, H, gfeat.data(), true);
        // ---- vektör yolu
        xin.resize(vecDim);
        for (int i = 0; i < vecDim; ++i) xin[i] = std::clamp((vecRaw[i] - mean[i]) * invStd[i], -5.f, 5.f);
        v1.resize(H); v2.resize(H);
        linear(v1w, v1b, xin.data(), vecDim, H, v1.data(), true);
        linear(v2w, v2b, v1.data(), H, H, v2.data(), true);
        // ---- birleştir
        cat.resize(2 * H);
        std::copy(gfeat.begin(), gfeat.end(), cat.begin());
        std::copy(v2.begin(), v2.end(), cat.begin() + H);
        fused.resize(H);
        linear(fw, fb, cat.data(), 2 * H, H, fused.data(), true);
        if (head == 0) {
            linear(a1w, a1b, fused.data(), H, 2, out, false);
        } else {
            int hh = H / 2;
            adv.resize(hh);
            linear(a1w, a1b, fused.data(), H, hh, adv.data(), true);
            linear(a2w, a2b, adv.data(), hh, 2, out, false);
        }
    }

private:
    int h2 = 0, w2 = 0, h3 = 0, w3 = 0, flat = 0;
    std::vector<float> mean, invStd, c1w, c1b, c2w, c2b, c3w, c3b, gfw, gfb, v1w, v1b, v2w, v2b, fw, fb, a1w, a1b, a2w, a2b;
    std::vector<float> b1, b2, b3, gfeat, xin, v1, v2, cat, fused, adv;

    static void relu(std::vector<float>& v) {
        for (auto& x : v) x = x > 0.f ? x : 0.f;
    }

    static void linear(std::vector<float> const& W, std::vector<float> const& b, float const* x, int in, int out,
                       float* y, bool doRelu) {
        for (int j = 0; j < out; ++j) {
            float const* w = &W[size_t(j) * in];
            float s = b[j];
            for (int i = 0; i < in; ++i) s += w[i] * x[i];
            y[j] = doRelu ? (s > 0.f ? s : 0.f) : s;
        }
    }

    // 3x3, stride 2, padding 1 konvolüsyon + ReLU. Döngü sırası iç döngü vektörleşsin diye seçildi.
    static void conv_s2(std::vector<float> const& in, int cin, int H, int W, std::vector<float> const& w,
                        std::vector<float> const& b, int cout, int Ho, int Wo, std::vector<float>& out) {
        out.resize(size_t(cout) * Ho * Wo);
        for (int o = 0; o < cout; ++o) {
            float* dst = &out[size_t(o) * Ho * Wo];
            std::fill_n(dst, Ho * Wo, b[o]);
            for (int i = 0; i < cin; ++i) {
                float const* src = &in[size_t(i) * H * W];
                float const* k = &w[(size_t(o) * cin + i) * 9];
                for (int dy = 0; dy < 3; ++dy) {
                    for (int dx = 0; dx < 3; ++dx) {
                        float kv = k[dy * 3 + dx];
                        if (kv == 0.f) continue;
                        // geçerli çıktı aralığı: 0 <= 2y+dy-1 < H, 0 <= 2x+dx-1 < W
                        int y0 = dy == 0 ? 1 : 0, x0 = dx == 0 ? 1 : 0;
                        int y1 = std::min(Ho, (H - dy) / 2 + 1), x1 = std::min(Wo, (W - dx) / 2 + 1);
                        for (int y = y0; y < y1; ++y) {
                            float const* srow = src + (2 * y + dy - 1) * W + (dx - 1);
                            float* drow = dst + y * Wo;
                            for (int x = x0; x < x1; ++x) drow[x] += kv * srow[2 * x];
                        }
                    }
                }
            }
            for (int j = 0; j < Ho * Wo; ++j) dst[j] = dst[j] > 0.f ? dst[j] : 0.f;
        }
    }
};

} // namespace rlnn
