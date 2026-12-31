#pragma once
// Native C++ inference for CardNetV5 card-play & belief models:
//   - BeliefModelV5 ("BV5B" v1): Zero-GRU per-card [4,13,28+3] + rank/suit emb + shared per-suit MLP + global ResNet + delta head
//   - DualQModelV5  ("BRQ3" v2): Zero-GRU per-card [4,13,28]   + rank/suit emb + shared per-suit MLP + global ResNet + dual V + A
//   - DualQModelV5  ("BRQ3" v3): Unified Public Auction->13-Trick GRU (world-invariant) + 10 derived tactical feats + separate IMP/MP ResBlock heads
//
// Matches python/bridge/play_model_v5.py bit-for-bit with zero GRU overhead and AVX2+FMA acceleration.

#include "bridge/card.h"
#include "bridge/encoder.h"
#include "bridge/nn_batch.h"
#include "cardbot/nn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bridge {

/** Peek 4-byte magic tag of a binary model file without loading weights. */
inline std::string peekBinaryMagic(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    char magic[4]{};
    if (!in.read(magic, 4)) return "";
    return std::string(magic, 4);
}

namespace detail {

inline void applyLinearRows(const cardbot::nn::Linear& l, const float* x, float* y, int row_start, int n_rows) {
    const int in_d = l.in_dim;
    const float* w = l.w.data();
    const float* b = l.b.data();
    for (int o = 0; o < n_rows; ++o) {
        const int idx = row_start + o;
        const float* row = w + std::size_t(idx) * std::size_t(in_d);
        y[o] = b[idx] + cardbot::nn::dotProduct(row, x, in_d);
    }
}

/** Batched row-slice linear layer: Y[b * out_stride + o] = l.b[row_start + o] + dot(X[b], l.w[row_start + o]). */
inline void applyLinearRowsBatch(const cardbot::nn::Linear& l, const float* X, float* Y,
                                 int B, int row_start, int n_rows, int out_stride) {
    if (B <= 0 || n_rows <= 0) return;
    if (B == 1) {
        applyLinearRows(l, X, Y, row_start, n_rows);
        return;
    }
    const int in_d = l.in_dim;

#if defined(__AVX2__) && defined(__FMA__)
    const float* W = l.w.data() + std::size_t(row_start) * std::size_t(in_d);
    const float* bias = l.b.data() + std::size_t(row_start);
    constexpr int kOB = 64;
    for (int ob = 0; ob < n_rows; ob += kOB) {
        const int o_end = std::min(ob + kOB, n_rows);
        int b = 0;
        for (; b + 4 <= B; b += 4) {
            const float* x0 = X + std::size_t(b + 0) * std::size_t(in_d);
            const float* x1 = X + std::size_t(b + 1) * std::size_t(in_d);
            const float* x2 = X + std::size_t(b + 2) * std::size_t(in_d);
            const float* x3 = X + std::size_t(b + 3) * std::size_t(in_d);
            float* y0 = Y + std::size_t(b + 0) * std::size_t(out_stride);
            float* y1 = Y + std::size_t(b + 1) * std::size_t(out_stride);
            float* y2 = Y + std::size_t(b + 2) * std::size_t(out_stride);
            float* y3 = Y + std::size_t(b + 3) * std::size_t(out_stride);

            int o = ob;
            for (; o + 3 <= o_end; o += 3) {
                const float* w0 = W + std::size_t(o + 0) * std::size_t(in_d);
                const float* w1 = W + std::size_t(o + 1) * std::size_t(in_d);
                const float* w2 = W + std::size_t(o + 2) * std::size_t(in_d);
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= in_d; k += 8) {
                    const __m256 vw0 = _mm256_loadu_ps(w0 + k);
                    const __m256 vw1 = _mm256_loadu_ps(w1 + k);
                    const __m256 vw2 = _mm256_loadu_ps(w2 + k);
                    __m256 vx = _mm256_loadu_ps(x0 + k);
                    c00 = _mm256_fmadd_ps(vw0, vx, c00);
                    c10 = _mm256_fmadd_ps(vw1, vx, c10);
                    c20 = _mm256_fmadd_ps(vw2, vx, c20);
                    vx = _mm256_loadu_ps(x1 + k);
                    c01 = _mm256_fmadd_ps(vw0, vx, c01);
                    c11 = _mm256_fmadd_ps(vw1, vx, c11);
                    c21 = _mm256_fmadd_ps(vw2, vx, c21);
                    vx = _mm256_loadu_ps(x2 + k);
                    c02 = _mm256_fmadd_ps(vw0, vx, c02);
                    c12 = _mm256_fmadd_ps(vw1, vx, c12);
                    c22 = _mm256_fmadd_ps(vw2, vx, c22);
                    vx = _mm256_loadu_ps(x3 + k);
                    c03 = _mm256_fmadd_ps(vw0, vx, c03);
                    c13 = _mm256_fmadd_ps(vw1, vx, c13);
                    c23 = _mm256_fmadd_ps(vw2, vx, c23);
                }
                float s00 = hsum256(c00), s01 = hsum256(c01), s02 = hsum256(c02), s03 = hsum256(c03);
                float s10 = hsum256(c10), s11 = hsum256(c11), s12 = hsum256(c12), s13 = hsum256(c13);
                float s20 = hsum256(c20), s21 = hsum256(c21), s22 = hsum256(c22), s23 = hsum256(c23);
                for (; k < in_d; ++k) {
                    const float fw0 = w0[k], fw1 = w1[k], fw2 = w2[k];
                    const float fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
                    s00 += fw0 * fx0; s01 += fw0 * fx1; s02 += fw0 * fx2; s03 += fw0 * fx3;
                    s10 += fw1 * fx0; s11 += fw1 * fx1; s12 += fw1 * fx2; s13 += fw1 * fx3;
                    s20 += fw2 * fx0; s21 += fw2 * fx1; s22 += fw2 * fx2; s23 += fw2 * fx3;
                }
                const float bo0 = bias[o + 0], bo1 = bias[o + 1], bo2 = bias[o + 2];
                y0[o + 0] = bo0 + s00; y1[o + 0] = bo0 + s01; y2[o + 0] = bo0 + s02; y3[o + 0] = bo0 + s03;
                y0[o + 1] = bo1 + s10; y1[o + 1] = bo1 + s11; y2[o + 1] = bo1 + s12; y3[o + 1] = bo1 + s13;
                y0[o + 2] = bo2 + s20; y1[o + 2] = bo2 + s21; y2[o + 2] = bo2 + s22; y3[o + 2] = bo2 + s23;
            }
            for (; o < o_end; ++o) {
                const float* w0 = W + std::size_t(o) * std::size_t(in_d);
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= in_d; k += 8) {
                    const __m256 vw = _mm256_loadu_ps(w0 + k);
                    c0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + k), c0);
                    c1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + k), c1);
                    c2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + k), c2);
                    c3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + k), c3);
                }
                float s0 = hsum256(c0), s1 = hsum256(c1), s2 = hsum256(c2), s3 = hsum256(c3);
                for (; k < in_d; ++k) {
                    const float fw = w0[k];
                    s0 += fw * x0[k]; s1 += fw * x1[k]; s2 += fw * x2[k]; s3 += fw * x3[k];
                }
                const float bo = bias[o];
                y0[o] = bo + s0; y1[o] = bo + s1; y2[o] = bo + s2; y3[o] = bo + s3;
            }
        }
        for (; b < B; ++b) {
            const float* xb = X + std::size_t(b) * std::size_t(in_d);
            float* yb = Y + std::size_t(b) * std::size_t(out_stride);
            for (int o = ob; o < o_end; ++o) {
                yb[o] = bias[o] + cardbot::nn::dotProduct(W + std::size_t(o) * std::size_t(in_d), xb, in_d);
            }
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        applyLinearRows(l, X + std::size_t(b) * std::size_t(in_d),
                        Y + std::size_t(b) * std::size_t(out_stride), row_start, n_rows);
    }
#endif
}

inline void applyResBlockBatch(const cardbot::nn::ResBlock& rb, const float* X, float* Out,
                               int B, std::vector<float>& scratch) {
    using namespace cardbot::nn;
    const int d = rb.fc1.out_dim;
    const std::size_t bd = std::size_t(B) * std::size_t(d);
    if (scratch.size() < bd) scratch.resize(bd);
    applyLinearBatch(rb.fc1, X, scratch.data(), B);
    for (int b = 0; b < B; ++b) {
        float* sb = scratch.data() + std::size_t(b) * std::size_t(d);
        applyLN(rb.ln1, sb);
        for (int i = 0; i < d; ++i) sb[i] = silu(sb[i]);
    }
    applyLinearBatch(rb.fc2, scratch.data(), Out, B);
    for (int b = 0; b < B; ++b) {
        const float* xb = X + std::size_t(b) * std::size_t(d);
        float* ob = Out + std::size_t(b) * std::size_t(d);
        applyLN(rb.ln2, ob);
        for (int i = 0; i < d; ++i) ob[i] = silu(xb[i] + ob[i]);
    }
}

inline constexpr int kBridgeV5TacDim = 10;
inline constexpr int kBridgeV5PubDim = 19;
inline constexpr int kBridgeV5AucTokDim = 20;
inline constexpr int kBridgeV5MaxAucToks = 32;
inline constexpr int kBridgeV5V4MaxAucToks = 64;
inline constexpr int kBeliefV5MaxAucToks = 64;
inline constexpr int kBeliefV5PlayDim = 17;
inline constexpr int kBeliefV5MaxPlayToks = 51;

struct PreNormTransformerBlock {
    int d_model = 0;
    int n_heads = 0;
    int ffn_dim = 0;
    cardbot::nn::LayerNorm ln1;
    cardbot::nn::Linear qkv;   // [d_model -> 3 * d_model]
    cardbot::nn::Linear proj;  // [d_model -> d_model]
    cardbot::nn::LayerNorm ln2;
    cardbot::nn::Linear ff1;   // [d_model -> ffn_dim]
    cardbot::nn::Linear ff2;   // [ffn_dim -> d_model]
};

inline bool readTransformerBlock(std::istream& in, PreNormTransformerBlock& b,
                                 int d_model, int n_heads, int ffn_dim) {
    using namespace cardbot::nn;
    b.d_model = d_model;
    b.n_heads = n_heads;
    b.ffn_dim = ffn_dim;
    return readLN(in, b.ln1, d_model) &&
           readLinear(in, b.qkv, d_model, 3 * d_model) &&
           readLinear(in, b.proj, d_model, d_model) &&
           readLN(in, b.ln2, d_model) &&
           readLinear(in, b.ff1, d_model, ffn_dim) &&
           readLinear(in, b.ff2, ffn_dim, d_model);
}

/** In-place Pre-Norm Transformer block on x[L * D] (thread-safe). Matches PyTorch PreNormTransformerBlock bit-for-bit. */
inline void applyTransformerBlock(const PreNormTransformerBlock& blk, float* x, int L, bool causal) {
    using namespace cardbot::nn;
    const int D = blk.d_model;
    const int H = blk.n_heads;
    const int Dh = D / H;
    const int F = blk.ffn_dim;
    const float inv_sqrt_dh = 1.0f / std::sqrt(float(Dh));

    thread_local std::vector<float> h, qkv, attn_out, proj_out, ffn_mid, scores;
    if (h.size() < std::size_t(L * D)) h.resize(std::size_t(L * D));
    if (qkv.size() < std::size_t(L * 3 * D)) qkv.resize(std::size_t(L * 3 * D));
    if (attn_out.size() < std::size_t(L * D)) attn_out.resize(std::size_t(L * D));
    if (proj_out.size() < std::size_t(L * D)) proj_out.resize(std::size_t(L * D));
    if (ffn_mid.size() < std::size_t(L * F)) ffn_mid.resize(std::size_t(L * F));
    if (scores.size() < std::size_t(L)) scores.resize(std::size_t(L));

    // 1. Pre-LN + batched QKV projection
    std::memcpy(h.data(), x, std::size_t(L * D) * sizeof(float));
    for (int t = 0; t < L; ++t) applyLN(blk.ln1, h.data() + std::size_t(t * D));
    applyLinearBatch(blk.qkv, h.data(), qkv.data(), L);

    // 2. Exact scaled dot-product attention per head
    for (int q_t = 0; q_t < L; ++q_t) {
        const int k_end = causal ? (q_t + 1) : L;
        const float* q_base = qkv.data() + std::size_t(q_t * 3 * D);
        float* o_base = attn_out.data() + std::size_t(q_t * D);
        for (int hd = 0; hd < H; ++hd) {
            const float* qv = q_base + std::size_t(hd * Dh);
            float mx = -1e30f;
            for (int k_t = 0; k_t < k_end; ++k_t) {
                const float* kv = qkv.data() + std::size_t(k_t * 3 * D + D + hd * Dh);
                const float sc = dotProduct(qv, kv, Dh) * inv_sqrt_dh;
                scores[std::size_t(k_t)] = sc;
                if (sc > mx) mx = sc;
            }
            float wsum = 0.0f;
            for (int k_t = 0; k_t < k_end; ++k_t) {
                const float w = std::exp(std::max(-60.0f, scores[std::size_t(k_t)] - mx));
                scores[std::size_t(k_t)] = w;
                wsum += w;
            }
            const float inv_ws = 1.0f / std::max(wsum, 1e-12f);
            float* oh = o_base + std::size_t(hd * Dh);
            std::memset(oh, 0, std::size_t(Dh) * sizeof(float));
            for (int k_t = 0; k_t < k_end; ++k_t) {
                const float w = scores[std::size_t(k_t)] * inv_ws;
                const float* vv = qkv.data() + std::size_t(k_t * 3 * D + 2 * D + hd * Dh);
                for (int d = 0; d < Dh; ++d) oh[d] += w * vv[d];
            }
        }
    }

    // 3. Output projection + residual
    applyLinearBatch(blk.proj, attn_out.data(), proj_out.data(), L);
    for (int i = 0; i < L * D; ++i) x[i] += proj_out[std::size_t(i)];

    // 4. Pre-LN + SiLU FFN + residual
    std::memcpy(h.data(), x, std::size_t(L * D) * sizeof(float));
    for (int t = 0; t < L; ++t) applyLN(blk.ln2, h.data() + std::size_t(t * D));
    applyLinearBatch(blk.ff1, h.data(), ffn_mid.data(), L);
    for (int i = 0; i < L * F; ++i) ffn_mid[std::size_t(i)] = silu(ffn_mid[std::size_t(i)]);
    applyLinearBatch(blk.ff2, ffn_mid.data(), proj_out.data(), L);
    for (int i = 0; i < L * D; ++i) x[i] += proj_out[std::size_t(i)];
}

/** Derive 10 zero-cost per-card tactical features matching python derive_card_tactical_feats bit-for-bit.
 *  Writes cf_ext[52 * (28 + 10)] and tac_out[52 * 10] (if non-null). */
inline void deriveCardTacticalFeatsV5(const float* cf, const float* gf, float* cf_ext, float* tac_out) {
    const float is_lead = gf[28];
    const float par_win = gf[286];
    for (int s = 0; s < 4; ++s) {
        const float led_s = gf[24 + s];
        const float off_suit = (1.0f - is_lead) * (1.0f - led_s);
        float own_tot = 0.0f;
        float par_tot = 0.0f;
        float unp_tot = 0.0f;
        float own_arr[13];
        float unp_arr[13];
        for (int r = 0; r < 13; ++r) {
            const float* row = cf + std::size_t(s * 13 + r) * std::size_t(kBridgeV5CardDim);
            const float o = row[0];
            const float p = row[1];
            const float pl = std::min(1.0f, row[4] + row[5] + row[6] + row[7]);
            const float u = 1.0f - pl;
            own_arr[r] = o;
            unp_arr[r] = u;
            own_tot += o;
            par_tot += p;
            unp_tot += u;
        }
        const float own_len = own_tot / 13.0f;
        const float par_len = par_tot / 13.0f;
        float unp_cs = 0.0f;
        float own_cs = 0.0f;
        for (int r = 0; r < 13; ++r) {
            const int cc = s * 13 + r;
            const float* row = cf + std::size_t(cc) * std::size_t(kBridgeV5CardDim);
            unp_cs += unp_arr[r];
            own_cs += own_arr[r];
            const float is_tr = row[24];
            float t[kBridgeV5TacDim];
            t[0] = led_s;
            t[1] = is_lead;
            t[2] = off_suit * is_tr;
            t[3] = off_suit * (1.0f - is_tr);
            t[4] = par_win;
            t[5] = own_len;
            t[6] = par_len;
            t[7] = std::max(0.0f, unp_tot - unp_cs) / 13.0f;
            t[8] = std::max(0.0f, own_tot - own_cs) / 13.0f;
            t[9] = std::max(0.0f, own_cs - own_arr[r]) / 13.0f;
            if (cf_ext) {
                float* dst = cf_ext + std::size_t(cc) * std::size_t(kBridgeV5CardDim + kBridgeV5TacDim);
                std::memcpy(dst, row, std::size_t(kBridgeV5CardDim) * sizeof(float));
                std::memcpy(dst + kBridgeV5CardDim, t, std::size_t(kBridgeV5TacDim) * sizeof(float));
            }
            if (tac_out) {
                std::memcpy(tac_out + std::size_t(cc) * std::size_t(kBridgeV5TacDim), t,
                            std::size_t(kBridgeV5TacDim) * sizeof(float));
            }
        }
    }
}

/** Encode chronological canonical auction tokens in 1..152 (0=pad) + optional caller partnership sys IDs. */
inline int encodeAuctionTokensAndSysV5(const Contract& c, int seat, std::uint8_t* toks_out,
                                       std::uint8_t* sys_out, int max_len = kBridgeV5MaxAucToks) {
    const int n_calls = c.hasAuction() ? int(c.auction.n_calls) : 0;
    const int len = std::min(n_calls, max_len);
    const int start = std::max(0, n_calls - max_len);
    const int strain = c.strain;
    const int dealer = int(c.auction.dealer);
    for (int i = 0; i < len; ++i) {
        const int ci = start + i;
        const int raw = int(c.auction.calls[std::size_t(ci)]);
        const int caller = (dealer + ci) & 3;
        const int rel = (caller - seat) & 3;
        int ccall = raw;
        if (raw >= 3) {
            const int lvl = (raw - 3) / 5;
            const int bs = (raw - 3) % 5;
            const int cbs = (bs == 4) ? 4 : canonSuit(bs, strain);
            ccall = 3 + lvl * 5 + cbs;
        }
        toks_out[i] = static_cast<std::uint8_t>(1 + rel * 38 + ccall);
        if (sys_out) {
            sys_out[i] = ((caller & 1) == 0) ? c.ns_sys : c.ew_sys;
        }
    }
    return len;
}

/** Encode chronological canonical auction tokens in 1..152 (0=pad) matching python encode_auc_tokens_np. */
inline int encodeAuctionTokensV5(const Contract& c, int seat, std::uint8_t* toks_out,
                                 int max_len = kBridgeV5MaxAucToks) {
    return encodeAuctionTokensAndSysV5(c, seat, toks_out, nullptr, max_len);
}

/** Expand token ID in 0..152 to its 20-dim factorized feature vector matching build_auc_token_lookup. */
inline void fillAucTokenFeatV5(std::uint8_t tok, float out[kBridgeV5AucTokDim]) {
    std::memset(out, 0, std::size_t(kBridgeV5AucTokDim) * sizeof(float));
    if (tok == 0 || tok > 152) return;
    const int id = int(tok) - 1;
    const int rel = id / 38;
    const int cc = id % 38;
    out[rel] = 1.0f;
    if (cc == 0) {
        out[16] = 1.0f;
    } else if (cc == 1) {
        out[17] = 1.0f;
    } else if (cc == 2) {
        out[18] = 1.0f;
    } else {
        const int lvl = (cc - 3) / 5;
        const int cbs = (cc - 3) % 5;
        out[4 + lvl] = 1.0f;
        out[11 + cbs] = 1.0f;
        out[19] = 1.0f;
    }
}

/** Single-step GRU advance (h_in may alias h_out). Thread-safe. */
inline void stepGruOneV5(const cardbot::nn::GruLayer& g, const float* x, const float* h_in, float* h_out) {
    using namespace cardbot::nn;
    const int H = g.hidden;
    const int I = g.in_dim;
    thread_local std::vector<float> gi, gh;
    if (gi.size() < std::size_t(3 * H)) gi.resize(std::size_t(3 * H));
    if (gh.size() < std::size_t(3 * H)) gh.resize(std::size_t(3 * H));
    for (int o = 0; o < 3 * H; ++o) {
        const float* wir = g.w_ih.data() + std::size_t(o) * std::size_t(I);
        gi[std::size_t(o)] = g.b_ih[std::size_t(o)] + dotProduct(wir, x, I);
        const float* whr = g.w_hh.data() + std::size_t(o) * std::size_t(H);
        gh[std::size_t(o)] = g.b_hh[std::size_t(o)] + dotProduct(whr, h_in, H);
    }
    for (int j = 0; j < H; ++j) {
        const float r = sigmoid(gi[std::size_t(j)] + gh[std::size_t(j)]);
        const float z = sigmoid(gi[std::size_t(H + j)] + gh[std::size_t(H + j)]);
        const float n = std::tanh(gi[std::size_t(2 * H + j)] + r * gh[std::size_t(2 * H + j)]);
        h_out[j] = (1.0f - z) * n + z * h_in[j];
    }
}

}  // namespace detail

class BeliefModelV5 {
public:
    bool load(const std::string& path) {
        using namespace cardbot::nn;
        loaded_ = false;
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        char magic[4]{};
        std::int32_t hdr[8]{};
        if (!readBytes(in, magic, 4) || std::memcmp(magic, "BV5B", 4) != 0) return false;
        if (!readBytes(in, hdr, sizeof(hdr))) return false;
        version_ = hdr[0];
        card_dim_ = hdr[1];
        glob_dim_ = hdr[2];
        card_hidden_ = hdr[3];
        suit_hidden_ = hdr[4];
        glob_hidden_ = hdr[5];
        width_ = hdr[6];
        depth_ = hdr[7];
        if (version_ != 1 && version_ != 2 && version_ != 3) return false;
        if (card_dim_ != kBridgeV5CardDim || glob_dim_ != kBridgeV5GlobDim ||
            card_hidden_ < 1 || card_hidden_ > 1024 || suit_hidden_ < 1 || suit_hidden_ > 2048 ||
            glob_hidden_ < 1 || glob_hidden_ > 4096 || width_ < 1 || width_ > 4096 ||
            depth_ < 1 || depth_ > 16) {
            return false;
        }
        num_sys_ = 0;
        sys_emb_.clear();
        if (version_ >= 2) {
            std::int32_t hdr2[7]{};
            if (!readBytes(in, hdr2, sizeof(hdr2))) return false;
            seq_dim_ = hdr2[0];
            seq_heads_ = hdr2[1];
            seq_layers_ = hdr2[2];
            seq_ffn_ = hdr2[3];
            card_heads_ = hdr2[4];
            card_layers_ = hdr2[5];
            card_ffn_ = hdr2[6];
            if (version_ >= 3) {
                std::int32_t ns = 0;
                if (!readBytes(in, &ns, sizeof(ns))) return false;
                if (ns < 0 || ns > 256) return false;
                num_sys_ = ns;
            }
            if (seq_dim_ < 1 || seq_dim_ > 2048 || seq_heads_ < 1 || (seq_dim_ % seq_heads_) != 0 ||
                seq_layers_ < 1 || seq_layers_ > 16 || seq_ffn_ < 1 || seq_ffn_ > 8192 ||
                card_heads_ < 1 || (card_hidden_ % card_heads_) != 0 ||
                card_layers_ < 1 || card_layers_ > 16 || card_ffn_ < 1 || card_ffn_ > 4096) {
                return false;
            }
            // 1. Sequence Transformer
            auc_pos_emb_.resize(std::size_t(detail::kBeliefV5MaxAucToks * seq_dim_));
            if (version_ >= 3 && num_sys_ > 0) {
                sys_emb_.resize(std::size_t(num_sys_ * seq_dim_));
            }
            start_play_emb_.resize(std::size_t(seq_dim_));
            play_rank_emb_.resize(std::size_t(13 * seq_dim_));
            play_suit_emb_.resize(std::size_t(4 * seq_dim_));
            play_pos_emb_.resize(std::size_t(detail::kBeliefV5MaxPlayToks * seq_dim_));
            if (!readLinear(in, auc_fc_, detail::kBridgeV5AucTokDim, seq_dim_) ||
                !readBytes(in, auc_pos_emb_.data(), auc_pos_emb_.size() * sizeof(float))) {
                return false;
            }
            if (version_ >= 3 && num_sys_ > 0 &&
                !readBytes(in, sys_emb_.data(), sys_emb_.size() * sizeof(float))) {
                return false;
            }
            if (!readLN(in, auc_ln_, seq_dim_) ||
                !readBytes(in, start_play_emb_.data(), start_play_emb_.size() * sizeof(float)) ||
                !readLinear(in, play_fc_, detail::kBeliefV5PlayDim, seq_dim_) ||
                !readBytes(in, play_rank_emb_.data(), play_rank_emb_.size() * sizeof(float)) ||
                !readBytes(in, play_suit_emb_.data(), play_suit_emb_.size() * sizeof(float)) ||
                !readBytes(in, play_pos_emb_.data(), play_pos_emb_.size() * sizeof(float)) ||
                !readLN(in, play_ln_, seq_dim_)) {
                return false;
            }
            seq_blocks_.resize(std::size_t(seq_layers_));
            for (int i = 0; i < seq_layers_; ++i) {
                if (!detail::readTransformerBlock(in, seq_blocks_[std::size_t(i)], seq_dim_, seq_heads_, seq_ffn_)) {
                    return false;
                }
            }
            if (!readLN(in, seq_out_ln_, seq_dim_)) return false;

            // 2. Card / Suit / Global encoders + ResNet trunk
            rank_emb_.resize(std::size_t(13 * card_hidden_));
            suit_emb_.resize(std::size_t(4 * card_hidden_));
            if (!readLinear(in, card_fc_, card_dim_ + detail::kBridgeV5TacDim + 3, card_hidden_) ||
                !readBytes(in, rank_emb_.data(), rank_emb_.size() * sizeof(float)) ||
                !readBytes(in, suit_emb_.data(), suit_emb_.size() * sizeof(float)) ||
                !readLN(in, card_ln_, card_hidden_) ||
                !readLinear(in, suit_fc_, 13 * card_hidden_, suit_hidden_) || !readLN(in, suit_ln_, suit_hidden_) ||
                !readLinear(in, glob_fc_, glob_dim_, glob_hidden_) || !readLN(in, glob_ln_, glob_hidden_) ||
                !readLinear(in, trunk_in_, 4 * suit_hidden_ + glob_hidden_ + seq_dim_, width_) ||
                !readLN(in, trunk_ln_, width_)) {
                return false;
            }
            blocks_.resize(std::size_t(depth_));
            for (int i = 0; i < depth_; ++i) {
                if (!readResBlock(in, blocks_[std::size_t(i)], width_)) return false;
            }

            // 3. FiLM + 52-card Self-Attention Transformer head
            suit_to_card_w_.resize(std::size_t(card_hidden_ * suit_hidden_));
            if (!readLinear(in, trunk_to_film_, width_, 2 * card_hidden_) ||
                !readBytes(in, suit_to_card_w_.data(), suit_to_card_w_.size() * sizeof(float))) {
                return false;
            }
            card_blocks_.resize(std::size_t(card_layers_));
            for (int i = 0; i < card_layers_; ++i) {
                if (!detail::readTransformerBlock(in, card_blocks_[std::size_t(i)], card_hidden_, card_heads_, card_ffn_)) {
                    return false;
                }
            }
            if (!readLN(in, card_out_ln_, card_hidden_) || !readLinear(in, delta_fc_, card_hidden_, 3)) {
                return false;
            }
            loaded_ = true;
            return true;
        }
        rank_emb_.resize(std::size_t(13 * card_hidden_));
        suit_emb_.resize(std::size_t(4 * card_hidden_));
        if (!readLinear(in, card_fc_, card_dim_ + 3, card_hidden_) ||
            !readBytes(in, rank_emb_.data(), rank_emb_.size() * sizeof(float)) ||
            !readBytes(in, suit_emb_.data(), suit_emb_.size() * sizeof(float)) ||
            !readLN(in, card_ln_, card_hidden_) ||
            !readLinear(in, suit_fc_, 13 * card_hidden_, suit_hidden_) || !readLN(in, suit_ln_, suit_hidden_) ||
            !readLinear(in, glob_fc_, glob_dim_, glob_hidden_) || !readLN(in, glob_ln_, glob_hidden_) ||
            !readLinear(in, trunk_in_, 4 * suit_hidden_ + glob_hidden_, width_) || !readLN(in, trunk_ln_, width_)) {
            return false;
        }
        blocks_.resize(std::size_t(depth_));
        for (int i = 0; i < depth_; ++i) {
            if (!readResBlock(in, blocks_[std::size_t(i)], width_)) return false;
        }
        if (!readLinear(in, trunk_to_suit_, width_, 4 * card_hidden_) ||
            !readLinear(in, trunk_to_rank_, width_, 13 * card_hidden_) ||
            !readLinear(in, head_fc1_, card_hidden_ + suit_hidden_ + card_hidden_ + card_hidden_, card_hidden_) ||
            !readLN(in, head_ln1_, card_hidden_) || !readLinear(in, delta_fc_, card_hidden_, 3)) {
            return false;
        }
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    int version() const { return version_; }
    int cardDim() const { return card_dim_; }
    int globDim() const { return glob_dim_; }
    int cardHidden() const { return card_hidden_; }
    int suitHidden() const { return suit_hidden_; }
    int globHidden() const { return glob_hidden_; }
    int width() const { return width_; }
    int depth() const { return depth_; }

    /** Exact logits[52 * 3] matching PyTorch BeliefNetV5 (v1) bit-for-bit. Thread-safe. */
    void forwardLogits(const float* card_feat, const float* glob_feat, const float* marginals,
                       float* logits_out) const {
        forwardInternal(card_feat, glob_feat, marginals, logits_out, /*probs_out=*/nullptr, 1.0f, /*skip_certain=*/false);
    }

    /** Temperature-scaled calibrated probabilities probs_out[52 * 3] (v1). Thread-safe. */
    void forwardProbs(const float* card_feat, const float* glob_feat, const float* marginals,
                      float* probs_out, float temp = 1.0f) const {
        forwardInternal(card_feat, glob_feat, marginals, /*logits_out=*/nullptr, probs_out, temp, /*skip_certain=*/true);
    }

    /** Exact logits[52 * 3] from live BridgeGame (supports both BV5B v1 and v2 Dual-Transformer). Thread-safe. */
    void forwardLogitsFromGame(const BridgeGame& g, int seat, const float* card_feat, const float* glob_feat,
                               const float* marginals, float* logits_out) const {
        if (version_ >= 2) {
            forwardV2Internal(g, seat, card_feat, glob_feat, marginals, logits_out, nullptr, 1.0f);
        } else {
            forwardInternal(card_feat, glob_feat, marginals, logits_out, nullptr, 1.0f, false);
        }
    }

    /** Calibrated probs[52 * 3] from live BridgeGame (supports both BV5B v1 and v2 Dual-Transformer). Thread-safe. */
    void forwardProbsFromGame(const BridgeGame& g, int seat, const float* card_feat, const float* glob_feat,
                              const float* marginals, float* probs_out, float temp = 1.0f) const {
        if (version_ >= 2) {
            forwardV2Internal(g, seat, card_feat, glob_feat, marginals, nullptr, probs_out, temp);
        } else {
            forwardInternal(card_feat, glob_feat, marginals, nullptr, probs_out, temp, true);
        }
    }

private:
    void forwardV2Internal(const BridgeGame& g, int seat, const float* card_feat, const float* glob_feat,
                           const float* marginals, float* logits_out, float* probs_out, float temp) const {
        using namespace cardbot::nn;
        const int sd = seq_dim_;
        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int W = width_;
        const int c_in = card_dim_ + detail::kBridgeV5TacDim + 3;

        const Contract& ct = g.contract();
        const int strain = ct.strain;
        const auto& hist = g.history();
        const int n_plies = std::min(g.nPlies(), detail::kBeliefV5MaxPlayToks);

        std::uint8_t auc_toks[detail::kBeliefV5MaxAucToks];
        std::uint8_t auc_sys[detail::kBeliefV5MaxAucToks];
        const int auc_len = detail::encodeAuctionTokensAndSysV5(ct, seat, auc_toks, auc_sys, detail::kBeliefV5MaxAucToks);
        const int L = auc_len + 1 + n_plies;

        thread_local std::vector<float> seq_x, auc_f, play_f, tac_buf, card_x, card_h, suit_e, glob_e;
        thread_local std::vector<float> fused, h_a, h_b, scratch, film, sp_buf, card_tok, delta_all;
        seq_x.resize(std::size_t(L * sd));

        // 1a. Auction tokens [0 .. auc_len - 1]
        if (auc_len > 0) {
            auc_f.resize(std::size_t(auc_len * detail::kBridgeV5AucTokDim));
            for (int i = 0; i < auc_len; ++i) {
                detail::fillAucTokenFeatV5(auc_toks[i], auc_f.data() + std::size_t(i * detail::kBridgeV5AucTokDim));
            }
            detail::applyLinearBatch(auc_fc_, auc_f.data(), seq_x.data(), auc_len);
            for (int i = 0; i < auc_len; ++i) {
                float* dst = seq_x.data() + std::size_t(i * sd);
                const float* pe = auc_pos_emb_.data() + std::size_t(i * sd);
                for (int j = 0; j < sd; ++j) dst[j] += pe[j];
                if (version_ >= 3 && num_sys_ > 0) {
                    const int sid = (int(auc_sys[i]) < num_sys_) ? int(auc_sys[i]) : 0;
                    const float* se_sys = sys_emb_.data() + std::size_t(sid * sd);
                    for (int j = 0; j < sd; ++j) dst[j] += se_sys[j];
                }
                applyLN(auc_ln_, dst);
                for (int j = 0; j < sd; ++j) dst[j] = silu(dst[j]);
            }
        }

        // 1b. [START_PLAY] token at index auc_len
        std::memcpy(seq_x.data() + std::size_t(auc_len * sd), start_play_emb_.data(), std::size_t(sd) * sizeof(float));

        // 1c. Chronological played-card tokens [auc_len + 1 .. auc_len + n_plies]
        if (n_plies > 0) {
            play_f.assign(std::size_t(n_plies * detail::kBeliefV5PlayDim), 0.0f);
            int p_cc[detail::kBeliefV5MaxPlayToks];
            for (int p = 0; p < n_plies; ++p) {
                const auto& rec = hist[std::size_t(p)];
                const int cc = canonCard(int(rec.card), strain);
                const int cs = cc / 13;
                const int led_cs = canonSuit(int(rec.led_suit), strain);
                const int rel = (int(rec.seat) - seat) & 3;
                const int pos = p & 3;
                const bool follows = (cs == led_cs);
                const bool is_ruff = (!follows) && (strain != kNT) && (cs == 0);
                const bool is_disc = (!follows) && (!is_ruff);
                p_cc[p] = cc;
                float* pf = play_f.data() + std::size_t(p * detail::kBeliefV5PlayDim);
                pf[rel] = 1.0f;
                pf[4 + pos] = 1.0f;
                pf[8 + led_cs] = 1.0f;
                pf[12] = follows ? 1.0f : 0.0f;
                pf[13] = is_ruff ? 1.0f : 0.0f;
                pf[14] = is_disc ? 1.0f : 0.0f;
                pf[15] = float(p / 4) / 12.0f;
                pf[16] = 1.0f;
            }
            float* px_base = seq_x.data() + std::size_t((auc_len + 1) * sd);
            detail::applyLinearBatch(play_fc_, play_f.data(), px_base, n_plies);
            for (int p = 0; p < n_plies; ++p) {
                const int cs = p_cc[p] / 13;
                const int rk = p_cc[p] % 13;
                float* dst = px_base + std::size_t(p * sd);
                const float* re = play_rank_emb_.data() + std::size_t(rk * sd);
                const float* se_e = play_suit_emb_.data() + std::size_t(cs * sd);
                const float* pe = play_pos_emb_.data() + std::size_t(p * sd);
                for (int j = 0; j < sd; ++j) dst[j] = ((dst[j] + re[j]) + se_e[j]) + pe[j];
                applyLN(play_ln_, dst);
                for (int j = 0; j < sd; ++j) dst[j] = silu(dst[j]);
            }
        }

        // 1d. Causal Sequence Transformer -> read last token (exact ply summary)
        for (int i = 0; i < seq_layers_; ++i) {
            detail::applyTransformerBlock(seq_blocks_[std::size_t(i)], seq_x.data(), L, /*causal=*/true);
        }
        float* seq_h = seq_x.data() + std::size_t((L - 1) * sd);
        applyLN(seq_out_ln_, seq_h);

        // 2. Per-card (+10 tactical +3 marginals) + per-suit + global encoders
        tac_buf.resize(std::size_t(kCards * detail::kBridgeV5TacDim));
        detail::deriveCardTacticalFeatsV5(card_feat, glob_feat, nullptr, tac_buf.data());
        card_x.resize(std::size_t(kCards * c_in));
        card_h.resize(std::size_t(kCards * ch));
        for (int cc = 0; cc < kCards; ++cc) {
            float* cx = card_x.data() + std::size_t(cc * c_in);
            std::memcpy(cx, card_feat + std::size_t(cc * card_dim_), std::size_t(card_dim_) * sizeof(float));
            std::memcpy(cx + card_dim_, tac_buf.data() + std::size_t(cc * detail::kBridgeV5TacDim),
                        std::size_t(detail::kBridgeV5TacDim) * sizeof(float));
            std::memcpy(cx + card_dim_ + detail::kBridgeV5TacDim, marginals + std::size_t(cc * 3), 3 * sizeof(float));
        }
        detail::applyLinearBatch(card_fc_, card_x.data(), card_h.data(), kCards);
        for (int cc = 0; cc < kCards; ++cc) {
            const int s = cc / 13;
            const int r = cc % 13;
            float* dst = card_h.data() + std::size_t(cc * ch);
            const float* re = rank_emb_.data() + std::size_t(r * ch);
            const float* se_e = suit_emb_.data() + std::size_t(s * ch);
            for (int j = 0; j < ch; ++j) dst[j] = (dst[j] + re[j]) + se_e[j];
            applyLN(card_ln_, dst);
            for (int j = 0; j < ch; ++j) dst[j] = silu(dst[j]);
        }

        suit_e.resize(std::size_t(4 * sh));
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), 4);
        for (int s = 0; s < 4; ++s) {
            float* se = suit_e.data() + std::size_t(s * sh);
            applyLN(suit_ln_, se);
            for (int j = 0; j < sh; ++j) se[j] = silu(se[j]);
        }

        glob_e.resize(std::size_t(gh));
        applyLinear(glob_fc_, glob_feat, glob_e.data());
        applyLN(glob_ln_, glob_e.data());
        for (int j = 0; j < gh; ++j) glob_e[std::size_t(j)] = silu(glob_e[std::size_t(j)]);

        // 3. ResNet trunk fusing [4*suit, glob, seq_h]
        fused.resize(std::size_t(4 * sh + gh + sd));
        std::memcpy(fused.data(), suit_e.data(), std::size_t(4 * sh) * sizeof(float));
        std::memcpy(fused.data() + 4 * sh, glob_e.data(), std::size_t(gh) * sizeof(float));
        std::memcpy(fused.data() + 4 * sh + gh, seq_h, std::size_t(sd) * sizeof(float));
        h_a.resize(std::size_t(W));
        h_b.resize(std::size_t(W));
        applyLinear(trunk_in_, fused.data(), h_a.data());
        applyLN(trunk_ln_, h_a.data());
        for (int j = 0; j < W; ++j) h_a[std::size_t(j)] = silu(h_a[std::size_t(j)]);
        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            applyResBlock(blocks_[std::size_t(i)], cur, nxt, scratch);
            std::swap(cur, nxt);
        }

        // 4. FiLM + suit projection -> 52-card Joint Self-Attention Transformer
        film.resize(std::size_t(2 * ch));
        applyLinear(trunk_to_film_, cur, film.data());
        const float* gamma = film.data();
        const float* beta = film.data() + ch;

        sp_buf.resize(std::size_t(4 * ch));
        for (int s = 0; s < 4; ++s) {
            const float* se = suit_e.data() + std::size_t(s * sh);
            float* sp = sp_buf.data() + std::size_t(s * ch);
            for (int o = 0; o < ch; ++o) {
                sp[o] = dotProduct(suit_to_card_w_.data() + std::size_t(o * sh), se, sh);
            }
        }

        card_tok.resize(std::size_t(kCards * ch));
        for (int cc = 0; cc < kCards; ++cc) {
            const int s = cc / 13;
            const float* src = card_h.data() + std::size_t(cc * ch);
            const float* sp = sp_buf.data() + std::size_t(s * ch);
            float* dst = card_tok.data() + std::size_t(cc * ch);
            for (int j = 0; j < ch; ++j) dst[j] = src[j] * (1.0f + gamma[j]) + beta[j] + sp[j];
        }

        for (int i = 0; i < card_layers_; ++i) {
            detail::applyTransformerBlock(card_blocks_[std::size_t(i)], card_tok.data(), kCards, /*causal=*/false);
        }
        for (int cc = 0; cc < kCards; ++cc) applyLN(card_out_ln_, card_tok.data() + std::size_t(cc * ch));

        delta_all.resize(std::size_t(kCards * 3));
        detail::applyLinearBatch(delta_fc_, card_tok.data(), delta_all.data(), kCards);

        // 5. Combine with exact DP sampler marginals
        const float inv_t = 1.0f / std::max(temp, 1e-4f);
        for (int cc = 0; cc < kCards; ++cc) {
            const float* m = marginals + std::size_t(cc * 3);
            const float* delta = delta_all.data() + std::size_t(cc * 3);
            const int n_pos = (m[0] > 0.0f) + (m[1] > 0.0f) + (m[2] > 0.0f);
            float lg[3];
            for (int k = 0; k < 3; ++k) {
                lg[k] = (m[k] > 0.0f) ? (std::log(std::max(m[k], 1e-6f)) + delta[k]) : -1e9f;
            }
            if (logits_out) {
                float* lo = logits_out + std::size_t(cc * 3);
                lo[0] = lg[0];
                lo[1] = lg[1];
                lo[2] = lg[2];
            }
            if (probs_out) {
                float* po = probs_out + std::size_t(cc * 3);
                if (n_pos == 0) {
                    po[0] = po[1] = po[2] = 0.0f;
                } else if (n_pos == 1) {
                    po[0] = m[0];
                    po[1] = m[1];
                    po[2] = m[2];
                } else {
                    float mx = -1e30f;
                    for (int k = 0; k < 3; ++k)
                        if (m[k] > 0.0f) mx = std::max(mx, lg[k] * inv_t);
                    float sum = 0.0f;
                    for (int k = 0; k < 3; ++k) {
                        if (m[k] > 0.0f) {
                            po[k] = std::exp(std::max(-40.0f, lg[k] * inv_t - mx));
                            sum += po[k];
                        } else {
                            po[k] = 0.0f;
                        }
                    }
                    const float inv_s = 1.0f / std::max(sum, 1e-12f);
                    for (int k = 0; k < 3; ++k) po[k] *= inv_s;
                }
            }
        }
    }

    void forwardInternal(const float* card_feat, const float* glob_feat, const float* marginals,
                         float* logits_out, float* probs_out, float temp, bool skip_certain) const {
        using namespace cardbot::nn;
        const int c_in = card_dim_ + 3;
        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int W = width_;

        const int ph_dim = ch + sh + ch + ch;
        thread_local std::vector<float> card_x, card_h, suit_e, glob_e, fused, h_a, h_b, scratch, ts, tr, ph_in, ph, delta_all;
        card_x.resize(std::size_t(kCards * c_in));
        card_h.resize(std::size_t(kCards * ch));
        suit_e.resize(std::size_t(4 * sh));
        glob_e.resize(std::size_t(gh));
        fused.resize(std::size_t(4 * sh + gh));
        h_a.resize(std::size_t(W));
        h_b.resize(std::size_t(W));
        ts.resize(std::size_t(4 * ch));
        tr.resize(std::size_t(13 * ch));
        ph_in.resize(std::size_t(kCards * ph_dim));
        ph.resize(std::size_t(kCards * ch));
        delta_all.resize(std::size_t(kCards * 3));

        // 1. Batched per-card projection [52, card_dim+3 -> ch] + learned rank & canonical-suit embeddings
        for (int cc = 0; cc < kCards; ++cc) {
            float* cx = card_x.data() + std::size_t(cc * c_in);
            std::memcpy(cx, card_feat + std::size_t(cc) * std::size_t(card_dim_),
                        std::size_t(card_dim_) * sizeof(float));
            std::memcpy(cx + card_dim_, marginals + std::size_t(cc) * 3, 3 * sizeof(float));
        }
        detail::applyLinearBatch(card_fc_, card_x.data(), card_h.data(), kCards);
        for (int cc = 0; cc < kCards; ++cc) {
            const int s = cc / 13;
            const int r = cc % 13;
            float* dst = card_h.data() + std::size_t(cc) * std::size_t(ch);
            const float* re = rank_emb_.data() + std::size_t(r * ch);
            const float* se_e = suit_emb_.data() + std::size_t(s * ch);
            for (int i = 0; i < ch; ++i) dst[i] = (dst[i] + re[i]) + se_e[i];
            applyLN(card_ln_, dst);
            for (int i = 0; i < ch; ++i) dst[i] = silu(dst[i]);
        }

        // 2. Batched shared per-suit MLP [4, 13*ch -> sh]
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), 4);
        for (int s = 0; s < 4; ++s) {
            float* se = suit_e.data() + std::size_t(s) * std::size_t(sh);
            applyLN(suit_ln_, se);
            for (int i = 0; i < sh; ++i) se[i] = silu(se[i]);
        }

        // 3. Global + auction projection [glob_dim -> gh]
        applyLinear(glob_fc_, glob_feat, glob_e.data());
        applyLN(glob_ln_, glob_e.data());
        for (int i = 0; i < gh; ++i) glob_e[std::size_t(i)] = silu(glob_e[std::size_t(i)]);

        // 4. Trunk fusion + depth x ResBlock(W)
        std::memcpy(fused.data(), suit_e.data(), std::size_t(4 * sh) * sizeof(float));
        std::memcpy(fused.data() + 4 * sh, glob_e.data(), std::size_t(gh) * sizeof(float));
        applyLinear(trunk_in_, fused.data(), h_a.data());
        applyLN(trunk_ln_, h_a.data());
        for (int i = 0; i < W; ++i) h_a[std::size_t(i)] = silu(h_a[std::size_t(i)]);

        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            applyResBlock(blocks_[std::size_t(i)], cur, nxt, scratch);
            std::swap(cur, nxt);
        }

        // 5. Lazy exact suit-specific & rank-specific trunk projections + batched per-card delta head
        bool suit_used[4]{};
        bool rank_used[13]{};
        int act_cc[kCards];
        int act_npos[kCards];
        int n_act = 0;
        for (int cc = 0; cc < kCards; ++cc) {
            const float* m = marginals + std::size_t(cc) * 3;
            const int n_pos = (m[0] > 0.0f) + (m[1] > 0.0f) + (m[2] > 0.0f);
            if (skip_certain && n_pos <= 1) {
                if (probs_out) {
                    float* po = probs_out + std::size_t(cc) * 3;
                    po[0] = m[0];
                    po[1] = m[1];
                    po[2] = m[2];
                }
                continue;
            }
            suit_used[cc / 13] = true;
            rank_used[cc % 13] = true;
            act_cc[n_act] = cc;
            act_npos[n_act] = n_pos;
            ++n_act;
        }
        if (n_act == 0) return;

        for (int s = 0; s < 4; ++s) {
            if (suit_used[s]) {
                detail::applyLinearRows(trunk_to_suit_, cur, ts.data() + std::size_t(s * ch), s * ch, ch);
            }
        }
        for (int r = 0; r < 13; ++r) {
            if (rank_used[r]) {
                detail::applyLinearRows(trunk_to_rank_, cur, tr.data() + std::size_t(r * ch), r * ch, ch);
            }
        }
        for (int a = 0; a < n_act; ++a) {
            const int cc = act_cc[a];
            const int s = cc / 13;
            const int r = cc % 13;
            float* dst = ph_in.data() + std::size_t(a * ph_dim);
            std::memcpy(dst, card_h.data() + std::size_t(cc * ch), std::size_t(ch) * sizeof(float));
            std::memcpy(dst + ch, suit_e.data() + std::size_t(s * sh), std::size_t(sh) * sizeof(float));
            std::memcpy(dst + ch + sh, ts.data() + std::size_t(s * ch), std::size_t(ch) * sizeof(float));
            std::memcpy(dst + ch + sh + ch, tr.data() + std::size_t(r * ch), std::size_t(ch) * sizeof(float));
        }
        detail::applyLinearBatch(head_fc1_, ph_in.data(), ph.data(), n_act);
        for (int a = 0; a < n_act; ++a) {
            float* pa = ph.data() + std::size_t(a * ch);
            applyLN(head_ln1_, pa);
            for (int i = 0; i < ch; ++i) pa[i] = silu(pa[i]);
        }
        detail::applyLinearBatch(delta_fc_, ph.data(), delta_all.data(), n_act);

        const float inv_t = 1.0f / std::max(temp, 1e-4f);
        for (int a = 0; a < n_act; ++a) {
            const int cc = act_cc[a];
            const int n_pos = act_npos[a];
            const float* m = marginals + std::size_t(cc) * 3;
            const float* delta = delta_all.data() + std::size_t(a * 3);
            float lg[3];
            for (int k = 0; k < 3; ++k) {
                lg[k] = (m[k] > 0.0f) ? (std::log(std::max(m[k], 1e-6f)) + delta[k]) : -1e9f;
            }
            if (logits_out) {
                float* lo = logits_out + std::size_t(cc) * 3;
                lo[0] = lg[0];
                lo[1] = lg[1];
                lo[2] = lg[2];
            }
            if (probs_out) {
                float* po = probs_out + std::size_t(cc) * 3;
                if (n_pos == 0) {
                    po[0] = po[1] = po[2] = 0.0f;
                } else {
                    float mx = -1e30f;
                    for (int k = 0; k < 3; ++k)
                        if (m[k] > 0.0f) mx = std::max(mx, lg[k] * inv_t);
                    float sum = 0.0f;
                    for (int k = 0; k < 3; ++k) {
                        if (m[k] > 0.0f) {
                            po[k] = std::exp(std::max(-40.0f, lg[k] * inv_t - mx));
                            sum += po[k];
                        } else {
                            po[k] = 0.0f;
                        }
                    }
                    const float inv_s = 1.0f / std::max(sum, 1e-12f);
                    for (int k = 0; k < 3; ++k) po[k] *= inv_s;
                }
            }
        }
    }

    bool loaded_ = false;
    int version_ = 0;
    int card_dim_ = 0, glob_dim_ = 0;
    int card_hidden_ = 0, suit_hidden_ = 0, glob_hidden_ = 0;
    int width_ = 0, depth_ = 0;

    cardbot::nn::Linear card_fc_;
    std::vector<float> rank_emb_;  // [13, card_hidden]
    std::vector<float> suit_emb_;  // [4, card_hidden]
    cardbot::nn::LayerNorm card_ln_;
    cardbot::nn::Linear suit_fc_;
    cardbot::nn::LayerNorm suit_ln_;
    cardbot::nn::Linear glob_fc_;
    cardbot::nn::LayerNorm glob_ln_;
    cardbot::nn::Linear trunk_in_;
    cardbot::nn::LayerNorm trunk_ln_;
    std::vector<cardbot::nn::ResBlock> blocks_;
    cardbot::nn::Linear trunk_to_suit_;
    cardbot::nn::Linear trunk_to_rank_;
    cardbot::nn::Linear head_fc1_;
    cardbot::nn::LayerNorm head_ln1_;
    cardbot::nn::Linear delta_fc_;

    // Version 2 & 3 (Dual-Transformer BeliefNetV5Trans) fields
    int seq_dim_ = 0, seq_heads_ = 0, seq_layers_ = 0, seq_ffn_ = 0;
    int card_heads_ = 0, card_layers_ = 0, card_ffn_ = 0;
    int num_sys_ = 0;
    cardbot::nn::Linear auc_fc_;
    std::vector<float> auc_pos_emb_;
    std::vector<float> sys_emb_;  // [num_sys, seq_dim] (v3)
    cardbot::nn::LayerNorm auc_ln_;
    std::vector<float> start_play_emb_;
    cardbot::nn::Linear play_fc_;
    std::vector<float> play_rank_emb_;
    std::vector<float> play_suit_emb_;
    std::vector<float> play_pos_emb_;
    cardbot::nn::LayerNorm play_ln_;
    std::vector<detail::PreNormTransformerBlock> seq_blocks_;
    cardbot::nn::LayerNorm seq_out_ln_;
    cardbot::nn::Linear trunk_to_film_;
    std::vector<float> suit_to_card_w_;  // [card_hidden, suit_hidden]
    std::vector<detail::PreNormTransformerBlock> card_blocks_;
    cardbot::nn::LayerNorm card_out_ln_;
};

class DualQModelV5 {
public:
    struct DuelingHeadV5 {
        cardbot::nn::Linear v_fc1, v_fc2;
        cardbot::nn::LayerNorm v_ln1;
        cardbot::nn::Linear h_fc, s_fc, c_fc;
        cardbot::nn::LayerNorm adv_ln1;
        cardbot::nn::ResBlock adv_res;
        cardbot::nn::Linear adv_out;
        cardbot::nn::Linear pi_out;  // v4 decoupled policy logit head (sharing adv_res)
        bool has_policy = false;
    };

    bool load(const std::string& path) {
        using namespace cardbot::nn;
        loaded_ = false;
        temp_imp_ = 0.06f;
        temp_mp_ = 0.035f;
        pub_hidden_ = 0;
        seq_hidden_ = 0;
        adv_hidden_ = 0;
        num_sys_ = 0;
        sys_emb_.clear();
        imp_head_.has_policy = false;
        mp_head_.has_policy = false;
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        char magic[4]{};
        std::int32_t hdr[9]{};
        if (!readBytes(in, magic, 4) || std::memcmp(magic, "BRQ3", 4) != 0) return false;
        if (!readBytes(in, hdr, sizeof(hdr))) return false;

        version_ = hdr[0];
        card_dim_ = hdr[1];
        glob_dim_ = hdr[2];
        card_hidden_ = hdr[3];
        suit_hidden_ = hdr[4];
        glob_hidden_ = hdr[5];
        width_ = hdr[6];
        depth_ = hdr[7];
        val_hidden_ = hdr[8];

        if ((version_ != 2 && version_ != 3 && version_ != 4) || card_dim_ != kBridgeV5CardDim ||
            glob_dim_ != kBridgeV5GlobDim ||
            card_hidden_ < 1 || card_hidden_ > 1024 || suit_hidden_ < 1 || suit_hidden_ > 2048 ||
            glob_hidden_ < 1 || glob_hidden_ > 4096 || width_ < 1 || width_ > 4096 ||
            depth_ < 1 || depth_ > 16 || val_hidden_ < 1 || val_hidden_ > 4096) {
            return false;
        }

        if (version_ >= 3) {
            std::int32_t hdr3[3]{};
            if (!readBytes(in, hdr3, sizeof(hdr3))) return false;
            pub_hidden_ = hdr3[0];
            seq_hidden_ = hdr3[1];
            adv_hidden_ = hdr3[2];
            if (pub_hidden_ < 1 || pub_hidden_ > 512 || seq_hidden_ < 1 || seq_hidden_ > 2048 ||
                adv_hidden_ < 1 || adv_hidden_ > 2048) {
                return false;
            }
            if (version_ >= 4) {
                std::int32_t ns = 0;
                if (!readBytes(in, &ns, sizeof(ns)) || ns < 0 || ns > 256) return false;
                num_sys_ = ns;
            }
        }

        float temps[2]{0.06f, 0.035f};
        if (!readBytes(in, temps, sizeof(temps))) return false;
        temp_imp_ = std::max(temps[0], 1e-4f);
        temp_mp_ = std::max(temps[1], 1e-4f);

        rank_emb_.resize(std::size_t(13 * card_hidden_));
        suit_emb_.resize(std::size_t(4 * card_hidden_));

        if (version_ == 2) {
            if (!readLinear(in, card_fc_, card_dim_, card_hidden_) ||
                !readBytes(in, rank_emb_.data(), rank_emb_.size() * sizeof(float)) ||
                !readBytes(in, suit_emb_.data(), suit_emb_.size() * sizeof(float)) ||
                !readLN(in, card_ln_, card_hidden_) ||
                !readLinear(in, suit_fc_, 13 * card_hidden_, suit_hidden_) || !readLN(in, suit_ln_, suit_hidden_) ||
                !readLinear(in, glob_fc_, glob_dim_, glob_hidden_) || !readLN(in, glob_ln_, glob_hidden_) ||
                !readLinear(in, trunk_in_, 4 * suit_hidden_ + glob_hidden_, width_) || !readLN(in, trunk_ln_, width_)) {
                return false;
            }
            blocks_.resize(std::size_t(depth_));
            for (int i = 0; i < depth_; ++i) {
                if (!readResBlock(in, blocks_[std::size_t(i)], width_)) return false;
            }
            if (!readLinear(in, v_fc1_, width_, val_hidden_) || !readLN(in, v_ln1_, val_hidden_) ||
                !readLinear(in, v_fc2_, val_hidden_, 2) ||
                !readLinear(in, trunk_to_suit_, width_, 4 * card_hidden_) ||
                !readLinear(in, trunk_to_rank_, width_, 13 * card_hidden_) ||
                !readLinear(in, adv_fc1_, card_hidden_ + suit_hidden_ + card_hidden_ + card_hidden_, card_hidden_) ||
                !readLN(in, adv_ln1_, card_hidden_) || !readLinear(in, adv_fc2_, card_hidden_, 2)) {
                return false;
            }
        } else {
            // Version 3: Unified Public Auction->13-Trick GRU + Tactical Card Encoder + Deep Separate IMP/MP Heads
            const int c_in = card_dim_ + detail::kBridgeV5TacDim;
            pub_rank_emb_.resize(std::size_t(13 * pub_hidden_));
            pub_suit_emb_.resize(std::size_t(4 * pub_hidden_));
            if (!readLinear(in, card_fc_, c_in, card_hidden_) ||
                !readBytes(in, rank_emb_.data(), rank_emb_.size() * sizeof(float)) ||
                !readBytes(in, suit_emb_.data(), suit_emb_.size() * sizeof(float)) ||
                !readLN(in, card_ln_, card_hidden_) ||
                !readLinear(in, suit_fc_, 13 * card_hidden_, suit_hidden_) || !readLN(in, suit_ln_, suit_hidden_) ||
                !readLinear(in, glob_fc_, glob_dim_, glob_hidden_) || !readLN(in, glob_ln_, glob_hidden_) ||
                !readLinear(in, pub_fc_, detail::kBridgeV5PubDim, pub_hidden_) ||
                !readBytes(in, pub_rank_emb_.data(), pub_rank_emb_.size() * sizeof(float)) ||
                !readBytes(in, pub_suit_emb_.data(), pub_suit_emb_.size() * sizeof(float)) ||
                !readLN(in, pub_ln_, pub_hidden_) ||
                !readLinear(in, auc_in_, detail::kBridgeV5AucTokDim, seq_hidden_)) {
                return false;
            }
            if (version_ >= 4 && num_sys_ > 0) {
                sys_emb_.resize(std::size_t(num_sys_ * seq_hidden_));
                if (!readBytes(in, sys_emb_.data(), sys_emb_.size() * sizeof(float))) return false;
            }
            if (!readLN(in, auc_in_ln_, seq_hidden_) ||
                !readLinear(in, trick_fc_, 4 * pub_hidden_, seq_hidden_) ||
                !readLN(in, trick_ln_, seq_hidden_) ||
                !readGru(in, seq_gru_, seq_hidden_, seq_hidden_) ||
                !readLinear(in, trunk_in_, 4 * suit_hidden_ + glob_hidden_ + seq_hidden_, width_) ||
                !readLN(in, trunk_ln_, width_)) {
                return false;
            }
            blocks_.resize(std::size_t(depth_));
            for (int i = 0; i < depth_; ++i) {
                if (!readResBlock(in, blocks_[std::size_t(i)], width_)) return false;
            }
            if (!readDuelingHeadV5(in, imp_head_) || !readDuelingHeadV5(in, mp_head_)) {
                return false;
            }
        }
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    bool hasMpHead() const { return loaded_; }
    int version() const { return version_; }
    int cardDim() const { return card_dim_; }
    int globDim() const { return glob_dim_; }
    int cardHidden() const { return card_hidden_; }
    int suitHidden() const { return suit_hidden_; }
    int globHidden() const { return glob_hidden_; }
    int valHidden() const { return val_hidden_; }
    int pubHidden() const { return pub_hidden_; }
    int seqHidden() const { return seq_hidden_; }
    int advHidden() const { return adv_hidden_; }
    int width() const { return width_; }
    int depth() const { return depth_; }
    float tempImp() const { return temp_imp_; }
    float tempMp() const { return temp_mp_; }

    /** Compute world-invariant public Auction->13-Trick GRU state [seq_hidden] from encoded (cf, gf, auc_toks, auc_sys). */
    void computePublicSeqH(const float* card_feat, const float* glob_feat,
                           const std::uint8_t* auc_toks, int auc_len, float* seq_h_out,
                           const std::uint8_t* auc_sys = nullptr) const {
        using namespace cardbot::nn;
        const int H = seq_hidden_;
        const int ph_d = pub_hidden_;
        const int n_plies = std::max(0, int(std::lround(glob_feat[277] * 52.0f)));
        const int n_tr = std::min(13, (n_plies + 3) / 4);

        const int eff_auc_len = (auc_toks != nullptr && auc_len > 0) ? auc_len : 0;
        if (eff_auc_len <= 0 && n_tr <= 0) {
            std::memcpy(seq_h_out, seq_gru_.empty_emb.data(), std::size_t(H) * sizeof(float));
            return;
        }

        std::memset(seq_h_out, 0, std::size_t(H) * sizeof(float));
        thread_local std::vector<float> ax, tx, pub_in, pub_h, trick_slots;
        if (ax.size() < std::size_t(H)) ax.resize(std::size_t(H));
        if (tx.size() < std::size_t(H)) tx.resize(std::size_t(H));

        if (eff_auc_len > 0) {
            float af[detail::kBridgeV5AucTokDim];
            for (int i = 0; i < eff_auc_len; ++i) {
                detail::fillAucTokenFeatV5(auc_toks[i], af);
                applyLinear(auc_in_, af, ax.data());
                if (version_ >= 4 && num_sys_ > 0) {
                    const int sid = (auc_sys != nullptr && int(auc_sys[i]) < num_sys_) ? int(auc_sys[i]) : 0;
                    const float* se_sys = sys_emb_.data() + std::size_t(sid * H);
                    for (int j = 0; j < H; ++j) ax[std::size_t(j)] += se_sys[j];
                }
                applyLN(auc_in_ln_, ax.data());
                for (int j = 0; j < H; ++j) ax[std::size_t(j)] = silu(ax[std::size_t(j)]);
                detail::stepGruOneV5(seq_gru_, ax.data(), seq_h_out, seq_h_out);
            }
        }
        if (n_tr <= 0) return;

        // Gather only played cards (tr_idx > 0) into compact batch for pub_fc_
        int pl_cc[52];
        int pl_slot[52];
        int n_pl = 0;
        pub_in.resize(std::size_t(52 * detail::kBridgeV5PubDim));
        for (int cc = 0; cc < kCards; ++cc) {
            const float* row = card_feat + std::size_t(cc) * std::size_t(card_dim_);
            const int tr_idx = int(std::lround(row[10] * 13.0f));
            if (tr_idx <= 0) continue;
            int pos = 0;
            float best_p = row[11];
            for (int p = 1; p < 4; ++p) {
                if (row[11 + p] > best_p) {
                    best_p = row[11 + p];
                    pos = p;
                }
            }
            const int sl = std::clamp(tr_idx - 1, 0, 12) * 4 + pos;
            if (sl >= n_tr * 4) continue;
            float* dst = pub_in.data() + std::size_t(n_pl * detail::kBridgeV5PubDim);
            std::memcpy(dst, row + 4, 4 * sizeof(float));
            std::memcpy(dst + 4, row + 10, 15 * sizeof(float));
            pl_cc[n_pl] = cc;
            pl_slot[n_pl] = sl;
            ++n_pl;
        }

        trick_slots.assign(std::size_t(n_tr * 4 * ph_d), 0.0f);
        if (n_pl > 0) {
            if (pub_h.size() < std::size_t(n_pl * ph_d)) pub_h.resize(std::size_t(n_pl * ph_d));
            detail::applyLinearBatch(pub_fc_, pub_in.data(), pub_h.data(), n_pl);
            for (int k = 0; k < n_pl; ++k) {
                const int cc = pl_cc[k];
                const int cs = cc / 13;
                const int rk = cc % 13;
                float* h_k = pub_h.data() + std::size_t(k * ph_d);
                const float* re = pub_rank_emb_.data() + std::size_t(rk * ph_d);
                const float* se = pub_suit_emb_.data() + std::size_t(cs * ph_d);
                for (int j = 0; j < ph_d; ++j) h_k[j] = (h_k[j] + re[j]) + se[j];
                applyLN(pub_ln_, h_k);
                for (int j = 0; j < ph_d; ++j) h_k[j] = silu(h_k[j]);
                std::memcpy(trick_slots.data() + std::size_t(pl_slot[k] * ph_d), h_k,
                            std::size_t(ph_d) * sizeof(float));
            }
        }
        for (int t = 0; t < n_tr; ++t) {
            applyLinear(trick_fc_, trick_slots.data() + std::size_t(t * 4 * ph_d), tx.data());
            applyLN(trick_ln_, tx.data());
            for (int j = 0; j < H; ++j) tx[std::size_t(j)] = silu(tx[std::size_t(j)]);
            detail::stepGruOneV5(seq_gru_, tx.data(), seq_h_out, seq_h_out);
        }
    }

    /** Compute world-invariant public Auction->13-Trick GRU state directly from (Contract, PlayRecord[0..n_plies-1], seat).
     *  Used by search.cpp play_lik to share ONE seq_h computation across all 200 candidate worlds! Thread-safe. */
    void computePublicSeqHFromHistory(const Contract& c, const PlayRecord* hist, int n_plies, int seat,
                                      float* seq_h_out) const {
        using namespace cardbot::nn;
        const int H = seq_hidden_;
        const int ph_d = pub_hidden_;
        const int max_auc = (version_ >= 4) ? detail::kBridgeV5V4MaxAucToks : detail::kBridgeV5MaxAucToks;
        std::uint8_t auc_toks[detail::kBridgeV5V4MaxAucToks];
        std::uint8_t auc_sys[detail::kBridgeV5V4MaxAucToks];
        const int auc_len = detail::encodeAuctionTokensAndSysV5(c, seat, auc_toks, auc_sys, max_auc);
        const int n_tr = std::min(13, (n_plies + 3) / 4);

        if (auc_len <= 0 && n_tr <= 0) {
            std::memcpy(seq_h_out, seq_gru_.empty_emb.data(), std::size_t(H) * sizeof(float));
            return;
        }

        std::memset(seq_h_out, 0, std::size_t(H) * sizeof(float));
        thread_local std::vector<float> ax, tx, pub_in, pub_h, trick_slots;
        if (ax.size() < std::size_t(H)) ax.resize(std::size_t(H));
        if (tx.size() < std::size_t(H)) tx.resize(std::size_t(H));

        if (auc_len > 0) {
            float af[detail::kBridgeV5AucTokDim];
            for (int i = 0; i < auc_len; ++i) {
                detail::fillAucTokenFeatV5(auc_toks[i], af);
                applyLinear(auc_in_, af, ax.data());
                if (version_ >= 4 && num_sys_ > 0) {
                    const int sid = (int(auc_sys[i]) < num_sys_) ? int(auc_sys[i]) : 0;
                    const float* se_sys = sys_emb_.data() + std::size_t(sid * H);
                    for (int j = 0; j < H; ++j) ax[std::size_t(j)] += se_sys[j];
                }
                applyLN(auc_in_ln_, ax.data());
                for (int j = 0; j < H; ++j) ax[std::size_t(j)] = silu(ax[std::size_t(j)]);
                detail::stepGruOneV5(seq_gru_, ax.data(), seq_h_out, seq_h_out);
            }
        }
        if (n_tr <= 0 || hist == nullptr) return;

        const int strain = c.strain;
        const int n_full = n_plies / 4;
        bool won_ply[52]{};
        for (int t = 0; t < n_full; ++t) {
            const int base = t * 4;
            const int led_s = int(hist[base].led_suit);
            int best_k = 0;
            int best_pwr = -1;
            for (int k = 0; k < 4; ++k) {
                const int card = int(hist[base + k].card);
                const int su = suitOf(card);
                const int rk = rankOf(card);
                const int pwr = ((strain != kNT && su == strain) ? 100 : ((su == led_s) ? 20 : 0)) + rk;
                if (pwr > best_pwr) {
                    best_pwr = pwr;
                    best_k = k;
                }
            }
            won_ply[base + best_k] = true;
        }

        const int n_pl = std::min(n_plies, 52);
        pub_in.assign(std::size_t(n_pl * detail::kBridgeV5PubDim), 0.0f);
        int pl_cc[52];
        int pl_slot[52];
        bool seen_first_disc[4]{};
        for (int i = 0; i < n_pl; ++i) {
            const PlayRecord& pr = hist[i];
            const int card = int(pr.card);
            const int su = suitOf(card);
            const int cc = canonCard(card, strain);
            const int led_s = int(pr.led_suit);
            const int led_cs = canonSuit(led_s, strain);
            const int r = relSeat(int(pr.seat), seat);
            const int tr_num = i / 4;
            const int pos = int(pr.pos);
            const bool off_suit = (su != led_s);
            const bool is_ruff = off_suit && (strain != kNT && su == strain);
            const bool is_disc = off_suit && !is_ruff;
            bool first_d = false;
            if (is_disc && !seen_first_disc[r]) {
                seen_first_disc[r] = true;
                first_d = true;
            }
            float* dst = pub_in.data() + std::size_t(i * detail::kBridgeV5PubDim);
            dst[r] = 1.0f;                                     // cf[4..7]
            dst[4] = float(tr_num + 1) / 13.0f;                // cf[10]
            dst[5 + pos] = 1.0f;                               // cf[11..14]
            dst[9 + led_cs] = 1.0f;                            // cf[15..18]
            dst[13] = is_disc ? 1.0f : 0.0f;                   // cf[19]
            dst[14] = is_ruff ? 1.0f : 0.0f;                   // cf[20]
            dst[15] = won_ply[i] ? 1.0f : 0.0f;                // cf[21]
            dst[16] = (i == 0) ? 1.0f : 0.0f;                  // cf[22]
            dst[17] = first_d ? 1.0f : 0.0f;                   // cf[23]
            dst[18] = (strain != kNT && su == strain) ? 1.0f : 0.0f;  // cf[24]
            pl_cc[i] = cc;
            pl_slot[i] = tr_num * 4 + pos;
        }

        trick_slots.assign(std::size_t(n_tr * 4 * ph_d), 0.0f);
        if (pub_h.size() < std::size_t(n_pl * ph_d)) pub_h.resize(std::size_t(n_pl * ph_d));
        detail::applyLinearBatch(pub_fc_, pub_in.data(), pub_h.data(), n_pl);
        for (int k = 0; k < n_pl; ++k) {
            const int cc = pl_cc[k];
            const int cs = cc / 13;
            const int rk = cc % 13;
            float* h_k = pub_h.data() + std::size_t(k * ph_d);
            const float* re = pub_rank_emb_.data() + std::size_t(rk * ph_d);
            const float* se = pub_suit_emb_.data() + std::size_t(cs * ph_d);
            for (int j = 0; j < ph_d; ++j) h_k[j] = (h_k[j] + re[j]) + se[j];
            applyLN(pub_ln_, h_k);
            for (int j = 0; j < ph_d; ++j) h_k[j] = silu(h_k[j]);
            std::memcpy(trick_slots.data() + std::size_t(pl_slot[k] * ph_d), h_k,
                        std::size_t(ph_d) * sizeof(float));
        }
        for (int t = 0; t < n_tr; ++t) {
            applyLinear(trick_fc_, trick_slots.data() + std::size_t(t * 4 * ph_d), tx.data());
            applyLN(trick_ln_, tx.data());
            for (int j = 0; j < H; ++j) tx[std::size_t(j)] = silu(tx[std::size_t(j)]);
            detail::stepGruOneV5(seq_gru_, tx.data(), seq_h_out, seq_h_out);
        }
    }

    /** Game-aware overload: automatically encodes auction tokens + sys IDs for BRQ3 v3/v4 (and v2). */
    void forwardQAndProbs(const BridgeGame& g, int seat, const float* card_feat, const float* glob_feat,
                          const int* legal_canon_cards, int n_legal, double* q_out, double* probs_out,
                          bool matchpoint = false) const {
        if (version_ >= 3) {
            const int max_auc = (version_ >= 4) ? detail::kBridgeV5V4MaxAucToks : detail::kBridgeV5MaxAucToks;
            std::uint8_t auc_toks[detail::kBridgeV5V4MaxAucToks];
            std::uint8_t auc_sys[detail::kBridgeV5V4MaxAucToks];
            const int auc_len = detail::encodeAuctionTokensAndSysV5(g.contract(), seat, auc_toks, auc_sys, max_auc);
            forwardQAndProbs(card_feat, glob_feat, legal_canon_cards, n_legal, q_out, probs_out, matchpoint,
                             auc_toks, auc_len, nullptr, 1.0, auc_sys);
        } else {
            forwardQAndProbs(card_feat, glob_feat, legal_canon_cards, n_legal, q_out, probs_out, matchpoint,
                             nullptr, 0, nullptr, 1.0, nullptr);
        }
    }

    /** Compute raw Q-values (optional) and calibrated softmax probs (optional) for `n_legal` canonical cards. */
    void forwardQAndProbs(const float* card_feat, const float* glob_feat, const int* legal_canon_cards, int n_legal,
                          double* q_out, double* probs_out, bool matchpoint = false,
                          const std::uint8_t* auc_toks = nullptr, int auc_len = 0,
                          const float* precomputed_seq_h = nullptr, double temp_scale = 1.0,
                          const std::uint8_t* auc_sys = nullptr) const {
        using namespace cardbot::nn;
        if (n_legal <= 0) return;
        for (int k = 0; k < n_legal; ++k) {
            if (legal_canon_cards[k] < 0 || legal_canon_cards[k] >= kCards) {
                throw std::out_of_range("DualQModelV5::forwardQAndProbs: canonical card index out of [0, 51]");
            }
        }
        if (version_ >= 3) {
            forwardV3Single(card_feat, glob_feat, legal_canon_cards, n_legal, q_out, probs_out, matchpoint,
                            auc_toks, auc_len, precomputed_seq_h, temp_scale, auc_sys);
            return;
        }
        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int W = width_;
        const int vh_d = val_hidden_;

        const int ph_dim = ch + sh + ch + ch;
        thread_local std::vector<float> card_h, suit_e, glob_e, fused, h_a, h_b, scratch, vh, ts, tr, ph_in, ph, adv_vals;
        card_h.resize(std::size_t(kCards * ch));
        suit_e.resize(std::size_t(4 * sh));
        glob_e.resize(std::size_t(gh));
        fused.resize(std::size_t(4 * sh + gh));
        h_a.resize(std::size_t(W));
        h_b.resize(std::size_t(W));
        ts.resize(std::size_t(4 * ch));
        tr.resize(std::size_t(13 * ch));
        if (ph_in.size() < std::size_t(n_legal * ph_dim)) ph_in.resize(std::size_t(n_legal * ph_dim));
        if (ph.size() < std::size_t(n_legal * ch)) ph.resize(std::size_t(n_legal * ch));
        if (adv_vals.size() < std::size_t(n_legal)) adv_vals.resize(std::size_t(n_legal));

        // 1. Batched per-card projection [52, card_dim -> ch] + learned rank & canonical-suit embeddings
        detail::applyLinearBatch(card_fc_, card_feat, card_h.data(), kCards);
        for (int cc = 0; cc < kCards; ++cc) {
            const int s = cc / 13;
            const int r = cc % 13;
            float* dst = card_h.data() + std::size_t(cc) * std::size_t(ch);
            const float* re = rank_emb_.data() + std::size_t(r * ch);
            const float* se_e = suit_emb_.data() + std::size_t(s * ch);
            for (int i = 0; i < ch; ++i) dst[i] = (dst[i] + re[i]) + se_e[i];
            applyLN(card_ln_, dst);
            for (int i = 0; i < ch; ++i) dst[i] = silu(dst[i]);
        }

        // 2. Batched shared per-suit MLP [4, 13*ch -> sh]
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), 4);
        for (int s = 0; s < 4; ++s) {
            float* se = suit_e.data() + std::size_t(s) * std::size_t(sh);
            applyLN(suit_ln_, se);
            for (int i = 0; i < sh; ++i) se[i] = silu(se[i]);
        }

        // 3. Global + auction projection
        applyLinear(glob_fc_, glob_feat, glob_e.data());
        applyLN(glob_ln_, glob_e.data());
        for (int i = 0; i < gh; ++i) glob_e[std::size_t(i)] = silu(glob_e[std::size_t(i)]);

        // 4. Trunk fusion + depth x ResBlock(W)
        std::memcpy(fused.data(), suit_e.data(), std::size_t(4 * sh) * sizeof(float));
        std::memcpy(fused.data() + 4 * sh, glob_e.data(), std::size_t(gh) * sizeof(float));
        applyLinear(trunk_in_, fused.data(), h_a.data());
        applyLN(trunk_ln_, h_a.data());
        for (int i = 0; i < W; ++i) h_a[std::size_t(i)] = silu(h_a[std::size_t(i)]);

        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            applyResBlock(blocks_[std::size_t(i)], cur, nxt, scratch);
            std::swap(cur, nxt);
        }

        // 5. Dual Value head [W -> vh_d -> 2] (skipped when only probs are requested, as V cancels in softmax)
        const int head_idx = matchpoint ? 1 : 0;
        float v_val = 0.0f;
        if (q_out != nullptr) {
            vh.resize(std::size_t(vh_d));
            applyLinear(v_fc1_, cur, vh.data());
            applyLN(v_ln1_, vh.data());
            for (int i = 0; i < vh_d; ++i) vh[std::size_t(i)] = silu(vh[std::size_t(i)]);
            detail::applyLinearRows(v_fc2_, vh.data(), &v_val, head_idx, 1);
        }

        // 6. Legal-only suit/rank-conditioned Advantage head (batched across n_legal cards)
        bool suit_done[4]{};
        bool rank_done[13]{};
        for (int k = 0; k < n_legal; ++k) {
            const int cc = legal_canon_cards[k];
            const int s = cc / 13;
            const int r = cc % 13;
            if (!suit_done[s]) {
                detail::applyLinearRows(trunk_to_suit_, cur, ts.data() + std::size_t(s * ch), s * ch, ch);
                suit_done[s] = true;
            }
            if (!rank_done[r]) {
                detail::applyLinearRows(trunk_to_rank_, cur, tr.data() + std::size_t(r * ch), r * ch, ch);
                rank_done[r] = true;
            }
            float* dst = ph_in.data() + std::size_t(k * ph_dim);
            std::memcpy(dst, card_h.data() + std::size_t(cc * ch), std::size_t(ch) * sizeof(float));
            std::memcpy(dst + ch, suit_e.data() + std::size_t(s * sh), std::size_t(sh) * sizeof(float));
            std::memcpy(dst + ch + sh, ts.data() + std::size_t(s * ch), std::size_t(ch) * sizeof(float));
            std::memcpy(dst + ch + sh + ch, tr.data() + std::size_t(r * ch), std::size_t(ch) * sizeof(float));
        }
        detail::applyLinearBatch(adv_fc1_, ph_in.data(), ph.data(), n_legal);
        for (int k = 0; k < n_legal; ++k) {
            float* pk = ph.data() + std::size_t(k * ch);
            applyLN(adv_ln1_, pk);
            for (int i = 0; i < ch; ++i) pk[i] = silu(pk[i]);
        }
        detail::applyLinearRowsBatch(adv_fc2_, ph.data(), adv_vals.data(), n_legal, head_idx, 1, 1);

        const double inv_t = 1.0 / std::max(double(matchpoint ? temp_mp_ : temp_imp_) * std::max(temp_scale, 1e-3), 1e-4);
        double mx = -1e30;
        if (q_out != nullptr) {
            float mean_adv = 0.0f;
            for (int k = 0; k < n_legal; ++k) mean_adv += adv_vals[std::size_t(k)];
            mean_adv /= float(n_legal);
            for (int k = 0; k < n_legal; ++k) {
                const double qv = double(v_val + (adv_vals[std::size_t(k)] - mean_adv));
                q_out[k] = qv;
                if (probs_out) {
                    const double lg = qv * inv_t;
                    probs_out[k] = lg;
                    if (lg > mx) mx = lg;
                }
            }
        } else if (probs_out != nullptr) {
            for (int k = 0; k < n_legal; ++k) {
                const double lg = double(adv_vals[std::size_t(k)]) * inv_t;
                probs_out[k] = lg;
                if (lg > mx) mx = lg;
            }
        }
        if (probs_out) {
            double sum = 0.0;
            for (int k = 0; k < n_legal; ++k) {
                probs_out[k] = std::exp(std::max(-40.0, probs_out[k] - mx));
                sum += probs_out[k];
            }
            const double inv_s = 1.0 / std::max(sum, 1e-12);
            for (int k = 0; k < n_legal; ++k) probs_out[k] *= inv_s;
        }
    }

    void forwardProbs(const float* card_feat, const float* glob_feat, const int* legal_canon_cards, int n_legal,
                      double* probs_out, bool matchpoint = false,
                      const std::uint8_t* auc_toks = nullptr, int auc_len = 0,
                      const float* precomputed_seq_h = nullptr, double temp_scale = 1.0) const {
        forwardQAndProbs(card_feat, glob_feat, legal_canon_cards, n_legal, nullptr, probs_out, matchpoint,
                         auc_toks, auc_len, precomputed_seq_h, temp_scale);
    }

    /**
     * Batched softmax probabilities over B states using L2-tiled 3x4 AVX2+FMA GEMM.
     * Skips the value head (V and mean(A) cancel in softmax).
     * For BRQ3 v3: pass `shared_seq_h` (precomputed once for all B worlds) for zero per-world GRU cost!
     * Thread-safe.
     */
    void forwardProbsBatch(const float* card_feat_batch, const float* glob_feat_batch,
                           const int* legal_canon_cards, int legal_stride, const int* n_legal, int B,
                           double* probs_out, const int* played_k, double* played_prob_out,
                           bool matchpoint = false, const float* shared_seq_h = nullptr,
                           double temp_scale = 1.0, double regret_alpha = 0.0) const {
        using namespace cardbot::nn;
        if (B <= 0) return;
        const double r_alpha = std::max(0.0, std::min(1.0, regret_alpha));
        if (B == 1) {
            const int nl = n_legal[0];
            if (nl <= 0) return;
            double tmp[13];
            thread_local std::vector<double> tmp_vec;
            double* po = probs_out ? probs_out : ((nl <= 13) ? tmp : (tmp_vec.resize(std::size_t(nl)), tmp_vec.data()));
            forwardProbs(card_feat_batch, glob_feat_batch, legal_canon_cards, nl, po, matchpoint,
                         nullptr, 0, shared_seq_h, temp_scale);
            if (played_prob_out && played_k) {
                const int pk = played_k[0];
                if (pk >= 0 && pk < nl) {
                    if (r_alpha > 0.0) {
                        double pmax = 0.0;
                        for (int k = 0; k < nl; ++k) pmax = std::max(pmax, po[k]);
                        played_prob_out[0] = (pmax > 1e-30) ? (po[pk] / std::pow(pmax, r_alpha)) : po[pk];
                    } else {
                        played_prob_out[0] = po[pk];
                    }
                } else {
                    played_prob_out[0] = 1.0 / double(nl);
                }
            }
            return;
        }
        if (version_ >= 3) {
            forwardV3Batch(card_feat_batch, glob_feat_batch, legal_canon_cards, legal_stride, n_legal, B,
                           probs_out, played_k, played_prob_out, matchpoint, shared_seq_h, temp_scale, r_alpha);
            return;
        }

        int total_legal = 0;
        bool suit_used[4]{};
        bool rank_used[13]{};
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            const int* lc = legal_canon_cards + std::size_t(b) * std::size_t(legal_stride);
            for (int k = 0; k < nl; ++k) {
                const int cc = lc[k];
                if (cc < 0 || cc >= kCards) {
                    throw std::out_of_range("DualQModelV5::forwardProbsBatch: canonical card index out of [0, 51]");
                }
                suit_used[cc / 13] = true;
                rank_used[cc % 13] = true;
            }
            total_legal += nl;
        }
        if (total_legal == 0) return;

        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int W = width_;
        const int fused_dim = 4 * sh + gh;
        const int ph_dim = ch + sh + ch + ch;

        thread_local std::vector<float> card_h, suit_e, glob_e, fused, h_a, h_b, rb_scratch, ts, tr, ph_in, ph, adv_vals;
        thread_local std::vector<double> tmp_p_vec;
        const auto ensure = [](std::vector<float>& v, std::size_t n) {
            if (v.size() < n) v.resize(n);
        };
        ensure(card_h, std::size_t(B) * std::size_t(kCards * ch));
        ensure(suit_e, std::size_t(B) * std::size_t(4 * sh));
        ensure(glob_e, std::size_t(B) * std::size_t(gh));
        ensure(fused, std::size_t(B) * std::size_t(fused_dim));
        ensure(h_a, std::size_t(B) * std::size_t(W));
        ensure(h_b, std::size_t(B) * std::size_t(W));
        ensure(ts, std::size_t(B) * std::size_t(4 * ch));
        ensure(tr, std::size_t(B) * std::size_t(13 * ch));
        ensure(ph_in, std::size_t(total_legal) * std::size_t(ph_dim));
        ensure(ph, std::size_t(total_legal) * std::size_t(ch));
        ensure(adv_vals, std::size_t(total_legal));

        // 1. Per-card projection [B * 52, card_dim -> ch] + rank & suit embeddings
        detail::applyLinearBatch(card_fc_, card_feat_batch, card_h.data(), B * kCards);
        for (int b = 0; b < B; ++b) {
            float* ch_b = card_h.data() + std::size_t(b) * std::size_t(kCards * ch);
            for (int cc = 0; cc < kCards; ++cc) {
                const int s = cc / 13;
                const int r = cc % 13;
                float* dst = ch_b + std::size_t(cc * ch);
                const float* re = rank_emb_.data() + std::size_t(r * ch);
                const float* se_e = suit_emb_.data() + std::size_t(s * ch);
                for (int i = 0; i < ch; ++i) dst[i] = (dst[i] + re[i]) + se_e[i];
                applyLN(card_ln_, dst);
                for (int i = 0; i < ch; ++i) dst[i] = silu(dst[i]);
            }
        }

        // 2. Shared per-suit MLP [B * 4, 13*ch -> sh]
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), B * 4);
        for (int bs = 0; bs < B * 4; ++bs) {
            float* se = suit_e.data() + std::size_t(bs * sh);
            applyLN(suit_ln_, se);
            for (int i = 0; i < sh; ++i) se[i] = silu(se[i]);
        }

        // 3. Global + auction projection [B, glob_dim -> gh]
        detail::applyLinearBatch(glob_fc_, glob_feat_batch, glob_e.data(), B);
        for (int b = 0; b < B; ++b) {
            float* ge = glob_e.data() + std::size_t(b * gh);
            applyLN(glob_ln_, ge);
            for (int i = 0; i < gh; ++i) ge[i] = silu(ge[i]);
        }

        // 4. Trunk fusion + depth x ResBlock(W)
        for (int b = 0; b < B; ++b) {
            float* fb = fused.data() + std::size_t(b * fused_dim);
            std::memcpy(fb, suit_e.data() + std::size_t(b * 4 * sh), std::size_t(4 * sh) * sizeof(float));
            std::memcpy(fb + 4 * sh, glob_e.data() + std::size_t(b * gh), std::size_t(gh) * sizeof(float));
        }
        detail::applyLinearBatch(trunk_in_, fused.data(), h_a.data(), B);
        for (int b = 0; b < B; ++b) {
            float* ha = h_a.data() + std::size_t(b * W);
            applyLN(trunk_ln_, ha);
            for (int i = 0; i < W; ++i) ha[i] = silu(ha[i]);
        }
        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            detail::applyResBlockBatch(blocks_[std::size_t(i)], cur, nxt, B, rb_scratch);
            std::swap(cur, nxt);
        }

        // 5. Active-only suit & rank trunk projections across all B states
        for (int s = 0; s < 4; ++s) {
            if (suit_used[s]) {
                detail::applyLinearRowsBatch(trunk_to_suit_, cur, ts.data() + std::size_t(s * ch),
                                             B, s * ch, ch, 4 * ch);
            }
        }
        for (int r = 0; r < 13; ++r) {
            if (rank_used[r]) {
                detail::applyLinearRowsBatch(trunk_to_rank_, cur, tr.data() + std::size_t(r * ch),
                                             B, r * ch, ch, 13 * ch);
            }
        }

        // 6. Pack all legal cards across the batch and run batched Advantage head
        int idx = 0;
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            const int* lc = legal_canon_cards + std::size_t(b) * std::size_t(legal_stride);
            const float* ch_b = card_h.data() + std::size_t(b) * std::size_t(kCards * ch);
            const float* se_b = suit_e.data() + std::size_t(b) * std::size_t(4 * sh);
            const float* ts_b = ts.data() + std::size_t(b) * std::size_t(4 * ch);
            const float* tr_b = tr.data() + std::size_t(b) * std::size_t(13 * ch);
            for (int k = 0; k < nl; ++k) {
                const int cc = lc[k];
                const int s = cc / 13;
                const int r = cc % 13;
                float* dst = ph_in.data() + std::size_t(idx) * std::size_t(ph_dim);
                std::memcpy(dst, ch_b + std::size_t(cc * ch), std::size_t(ch) * sizeof(float));
                std::memcpy(dst + ch, se_b + std::size_t(s * sh), std::size_t(sh) * sizeof(float));
                std::memcpy(dst + ch + sh, ts_b + std::size_t(s * ch), std::size_t(ch) * sizeof(float));
                std::memcpy(dst + ch + sh + ch, tr_b + std::size_t(r * ch), std::size_t(ch) * sizeof(float));
                ++idx;
            }
        }
        detail::applyLinearBatch(adv_fc1_, ph_in.data(), ph.data(), total_legal);
        for (int i = 0; i < total_legal; ++i) {
            float* pi = ph.data() + std::size_t(i * ch);
            applyLN(adv_ln1_, pi);
            for (int j = 0; j < ch; ++j) pi[j] = silu(pi[j]);
        }
        const int head_idx = matchpoint ? 1 : 0;
        detail::applyLinearRowsBatch(adv_fc2_, ph.data(), adv_vals.data(), total_legal, head_idx, 1, 1);

        // 7. Per-item softmax
        const double inv_t = 1.0 / std::max(double(matchpoint ? temp_mp_ : temp_imp_) * std::max(temp_scale, 1e-3), 1e-4);
        idx = 0;
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            if (nl <= 0) continue;
            const float* ab = adv_vals.data() + std::size_t(idx);
            idx += nl;
            double mx = -1e30;
            for (int k = 0; k < nl; ++k) {
                const double lg = double(ab[k]) * inv_t;
                if (lg > mx) mx = lg;
            }
            double tmp_p[13];
            double* po = probs_out ? (probs_out + std::size_t(b) * std::size_t(legal_stride))
                                   : ((nl <= 13) ? tmp_p : (tmp_p_vec.resize(std::size_t(nl)), tmp_p_vec.data()));
            double sum = 0.0;
            for (int k = 0; k < nl; ++k) {
                po[k] = std::exp(std::max(-40.0, double(ab[k]) * inv_t - mx));
                sum += po[k];
            }
            const double inv_s = 1.0 / std::max(sum, 1e-12);
            for (int k = 0; k < nl; ++k) po[k] *= inv_s;
            if (played_prob_out && played_k) {
                const int pk = played_k[b];
                if (pk >= 0 && pk < nl) {
                    played_prob_out[b] = (r_alpha > 0.0) ? (po[pk] * std::pow(std::max(sum, 1e-12), r_alpha)) : po[pk];
                } else {
                    played_prob_out[b] = 1.0 / double(nl);
                }
            }
        }
    }

    /**
     * Batched value-head V(s) evaluation over B states using L2-tiled 3x4 AVX2+FMA GEMM.
     * Skips the entire per-card advantage head; shares one `shared_seq_h` for BRQ3 v3.
     * Used by 1-ply imperfect-information opening-lead evaluation E_w[-V_Q5(w + lead, dummy)]. Thread-safe.
     */
    void forwardValuesBatch(const float* card_feat_batch, const float* glob_feat_batch, int B,
                            double* val_out, bool matchpoint = false, const float* shared_seq_h = nullptr) const {
        using namespace cardbot::nn;
        if (B <= 0 || !val_out) return;

        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int sqh = (version_ >= 3) ? seq_hidden_ : 0;
        const int W = width_;
        const int vh_d = val_hidden_;
        const int fused_dim = 4 * sh + gh + sqh;
        const std::size_t cf_stride = std::size_t(kCards * card_dim_);

        thread_local std::vector<float> cf_ext, tac, card_h, suit_e, glob_e, seq_h_all, fused, h_a, h_b, rb_scratch, vh, v_tmp;
        const auto ensure = [](std::vector<float>& v, std::size_t n) {
            if (v.size() < n) v.resize(n);
        };
        ensure(card_h, std::size_t(B) * std::size_t(kCards * ch));
        ensure(suit_e, std::size_t(B) * std::size_t(4 * sh));
        ensure(glob_e, std::size_t(B) * std::size_t(gh));
        ensure(fused, std::size_t(B) * std::size_t(fused_dim));
        ensure(h_a, std::size_t(B) * std::size_t(W));
        ensure(h_b, std::size_t(B) * std::size_t(W));
        ensure(vh, std::size_t(B) * std::size_t(vh_d));
        ensure(v_tmp, std::size_t(B));

        // 1. Per-card projection (+ tactical derivation for v3)
        if (version_ >= 3) {
            const int c_in = card_dim_ + detail::kBridgeV5TacDim;
            ensure(cf_ext, std::size_t(B) * std::size_t(kCards * c_in));
            ensure(tac, std::size_t(B) * std::size_t(kCards * detail::kBridgeV5TacDim));
            for (int b = 0; b < B; ++b) {
                detail::deriveCardTacticalFeatsV5(
                    card_feat_batch + std::size_t(b) * cf_stride,
                    glob_feat_batch + std::size_t(b) * std::size_t(glob_dim_),
                    cf_ext.data() + std::size_t(b) * std::size_t(kCards * c_in),
                    tac.data() + std::size_t(b) * std::size_t(kCards * detail::kBridgeV5TacDim));
            }
            detail::applyLinearBatch(card_fc_, cf_ext.data(), card_h.data(), B * kCards);
        } else {
            detail::applyLinearBatch(card_fc_, card_feat_batch, card_h.data(), B * kCards);
        }
        for (int b = 0; b < B; ++b) {
            float* ch_b = card_h.data() + std::size_t(b) * std::size_t(kCards * ch);
            for (int cc = 0; cc < kCards; ++cc) {
                const int s = cc / 13;
                const int r = cc % 13;
                float* dst = ch_b + std::size_t(cc * ch);
                const float* re = rank_emb_.data() + std::size_t(r * ch);
                const float* se_e = suit_emb_.data() + std::size_t(s * ch);
                for (int i = 0; i < ch; ++i) dst[i] = (dst[i] + re[i]) + se_e[i];
                applyLN(card_ln_, dst);
                for (int i = 0; i < ch; ++i) dst[i] = silu(dst[i]);
            }
        }

        // 2. Shared per-suit MLP
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), B * 4);
        for (int bs = 0; bs < B * 4; ++bs) {
            float* se = suit_e.data() + std::size_t(bs * sh);
            applyLN(suit_ln_, se);
            for (int i = 0; i < sh; ++i) se[i] = silu(se[i]);
        }

        // 3. Global + auction projection
        detail::applyLinearBatch(glob_fc_, glob_feat_batch, glob_e.data(), B);
        for (int b = 0; b < B; ++b) {
            float* ge = glob_e.data() + std::size_t(b * gh);
            applyLN(glob_ln_, ge);
            for (int i = 0; i < gh; ++i) ge[i] = silu(ge[i]);
        }

        // 4. Optional v3 public sequence vector
        if (version_ >= 3 && !shared_seq_h) {
            ensure(seq_h_all, std::size_t(B) * std::size_t(sqh));
            for (int b = 0; b < B; ++b) {
                computePublicSeqH(card_feat_batch + std::size_t(b) * cf_stride,
                                  glob_feat_batch + std::size_t(b) * std::size_t(glob_dim_),
                                  nullptr, 0, seq_h_all.data() + std::size_t(b * sqh));
            }
        }

        // 5. Trunk fusion + depth x ResBlock(W)
        for (int b = 0; b < B; ++b) {
            float* fb = fused.data() + std::size_t(b * fused_dim);
            std::memcpy(fb, suit_e.data() + std::size_t(b * 4 * sh), std::size_t(4 * sh) * sizeof(float));
            std::memcpy(fb + 4 * sh, glob_e.data() + std::size_t(b * gh), std::size_t(gh) * sizeof(float));
            if (version_ >= 3) {
                const float* sq_b = shared_seq_h ? shared_seq_h : (seq_h_all.data() + std::size_t(b * sqh));
                std::memcpy(fb + 4 * sh + gh, sq_b, std::size_t(sqh) * sizeof(float));
            }
        }
        detail::applyLinearBatch(trunk_in_, fused.data(), h_a.data(), B);
        for (int b = 0; b < B; ++b) {
            float* ha = h_a.data() + std::size_t(b * W);
            applyLN(trunk_ln_, ha);
            for (int i = 0; i < W; ++i) ha[i] = silu(ha[i]);
        }
        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            detail::applyResBlockBatch(blocks_[std::size_t(i)], cur, nxt, B, rb_scratch);
            std::swap(cur, nxt);
        }

        // 6. Batched Value Head ONLY
        if (version_ >= 3) {
            const DuelingHeadV5& hd = matchpoint ? mp_head_ : imp_head_;
            detail::applyLinearBatch(hd.v_fc1, cur, vh.data(), B);
            for (int b = 0; b < B; ++b) {
                float* vhb = vh.data() + std::size_t(b * vh_d);
                applyLN(hd.v_ln1, vhb);
                for (int i = 0; i < vh_d; ++i) vhb[i] = silu(vhb[i]);
            }
            detail::applyLinearBatch(hd.v_fc2, vh.data(), v_tmp.data(), B);
        } else {
            detail::applyLinearBatch(v_fc1_, cur, vh.data(), B);
            for (int b = 0; b < B; ++b) {
                float* vhb = vh.data() + std::size_t(b * vh_d);
                applyLN(v_ln1_, vhb);
                for (int i = 0; i < vh_d; ++i) vhb[i] = silu(vhb[i]);
            }
            const int head_idx = matchpoint ? 1 : 0;
            detail::applyLinearRowsBatch(v_fc2_, vh.data(), v_tmp.data(), B, head_idx, 1, 1);
        }
        for (int b = 0; b < B; ++b) val_out[b] = double(v_tmp[std::size_t(b)]);
    }

private:
    bool readDuelingHeadV5(std::ifstream& in, DuelingHeadV5& hd) const {
        using namespace cardbot::nn;
        const int c_ext = card_hidden_ + detail::kBridgeV5TacDim;
        hd.has_policy = (version_ >= 4);
        if (!(readLinear(in, hd.v_fc1, width_, val_hidden_) &&
              readLN(in, hd.v_ln1, val_hidden_) &&
              readLinear(in, hd.v_fc2, val_hidden_, 1) &&
              readLinear(in, hd.h_fc, width_, adv_hidden_) &&
              readLinear(in, hd.s_fc, suit_hidden_, adv_hidden_) &&
              readLinear(in, hd.c_fc, c_ext, adv_hidden_) &&
              readLN(in, hd.adv_ln1, adv_hidden_) &&
              readResBlock(in, hd.adv_res, adv_hidden_) &&
              readLinear(in, hd.adv_out, adv_hidden_, 1))) {
            return false;
        }
        if (hd.has_policy) {
            if (!readLinear(in, hd.pi_out, adv_hidden_, 1)) return false;
        }
        return true;
    }

    void forwardV3Single(const float* card_feat, const float* glob_feat, const int* legal_canon_cards, int n_legal,
                         double* q_out, double* probs_out, bool matchpoint,
                         const std::uint8_t* auc_toks, int auc_len, const float* precomputed_seq_h,
                         double temp_scale = 1.0, const std::uint8_t* auc_sys = nullptr) const {
        using namespace cardbot::nn;
        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int sqh = seq_hidden_;
        const int W = width_;
        const int vh_d = val_hidden_;
        const int ah_d = adv_hidden_;
        const int c_in = card_dim_ + detail::kBridgeV5TacDim;
        const int c_ext = ch + detail::kBridgeV5TacDim;

        thread_local std::vector<float> seq_h_buf, cf_ext, tac, card_h, suit_e, glob_e, fused, h_a, h_b, scratch;
        thread_local std::vector<float> vh, hp, sp, ce_leg, ax, ar, adv_vals, pi_vals;
        cf_ext.resize(std::size_t(kCards * c_in));
        tac.resize(std::size_t(kCards * detail::kBridgeV5TacDim));
        card_h.resize(std::size_t(kCards * ch));
        suit_e.resize(std::size_t(4 * sh));
        glob_e.resize(std::size_t(gh));
        fused.resize(std::size_t(4 * sh + gh + sqh));
        h_a.resize(std::size_t(W));
        h_b.resize(std::size_t(W));
        hp.resize(std::size_t(ah_d));
        sp.resize(std::size_t(4 * ah_d));
        if (ce_leg.size() < std::size_t(n_legal * c_ext)) ce_leg.resize(std::size_t(n_legal * c_ext));
        if (ax.size() < std::size_t(n_legal * ah_d)) ax.resize(std::size_t(n_legal * ah_d));
        if (ar.size() < std::size_t(n_legal * ah_d)) ar.resize(std::size_t(n_legal * ah_d));
        if (adv_vals.size() < std::size_t(n_legal)) adv_vals.resize(std::size_t(n_legal));
        if (pi_vals.size() < std::size_t(n_legal)) pi_vals.resize(std::size_t(n_legal));

        // 0. Public Unified Auction -> 13-Trick GRU state
        const float* seq_ptr = precomputed_seq_h;
        if (!seq_ptr) {
            seq_h_buf.resize(std::size_t(sqh));
            computePublicSeqH(card_feat, glob_feat, auc_toks, auc_len, seq_h_buf.data(), auc_sys);
            seq_ptr = seq_h_buf.data();
        }

        // 1. Derive 10 tactical card feats + batched per-card projection [52, 38 -> ch]
        detail::deriveCardTacticalFeatsV5(card_feat, glob_feat, cf_ext.data(), tac.data());
        detail::applyLinearBatch(card_fc_, cf_ext.data(), card_h.data(), kCards);
        for (int cc = 0; cc < kCards; ++cc) {
            const int s = cc / 13;
            const int r = cc % 13;
            float* dst = card_h.data() + std::size_t(cc * ch);
            const float* re = rank_emb_.data() + std::size_t(r * ch);
            const float* se_e = suit_emb_.data() + std::size_t(s * ch);
            for (int i = 0; i < ch; ++i) dst[i] = (dst[i] + re[i]) + se_e[i];
            applyLN(card_ln_, dst);
            for (int i = 0; i < ch; ++i) dst[i] = silu(dst[i]);
        }

        // 2. Shared per-suit MLP [4, 13*ch -> sh]
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), 4);
        for (int s = 0; s < 4; ++s) {
            float* se = suit_e.data() + std::size_t(s * sh);
            applyLN(suit_ln_, se);
            for (int i = 0; i < sh; ++i) se[i] = silu(se[i]);
        }

        // 3. Global + auction projection
        applyLinear(glob_fc_, glob_feat, glob_e.data());
        applyLN(glob_ln_, glob_e.data());
        for (int i = 0; i < gh; ++i) glob_e[std::size_t(i)] = silu(glob_e[std::size_t(i)]);

        // 4. Trunk fusion [4*sh + gh + sqh -> W] + depth x ResBlock(W)
        std::memcpy(fused.data(), suit_e.data(), std::size_t(4 * sh) * sizeof(float));
        std::memcpy(fused.data() + 4 * sh, glob_e.data(), std::size_t(gh) * sizeof(float));
        std::memcpy(fused.data() + 4 * sh + gh, seq_ptr, std::size_t(sqh) * sizeof(float));
        applyLinear(trunk_in_, fused.data(), h_a.data());
        applyLN(trunk_ln_, h_a.data());
        for (int i = 0; i < W; ++i) h_a[std::size_t(i)] = silu(h_a[std::size_t(i)]);

        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            applyResBlock(blocks_[std::size_t(i)], cur, nxt, scratch);
            std::swap(cur, nxt);
        }

        // 5. Select dedicated IMP or MP DuelingHeadV5
        const DuelingHeadV5& hd = matchpoint ? mp_head_ : imp_head_;
        float v_val = 0.0f;
        if (q_out != nullptr) {
            vh.resize(std::size_t(vh_d));
            applyLinear(hd.v_fc1, cur, vh.data());
            applyLN(hd.v_ln1, vh.data());
            for (int i = 0; i < vh_d; ++i) vh[std::size_t(i)] = silu(vh[std::size_t(i)]);
            applyLinear(hd.v_fc2, vh.data(), &v_val);
        }

        // 6. Direct-Trunk Deep Per-Legal-Card Advantage Head (ResBlock(adv_hidden))
        applyLinear(hd.h_fc, cur, hp.data());
        bool suit_done[4]{};
        for (int k = 0; k < n_legal; ++k) {
            const int cc = legal_canon_cards[k];
            const int s = cc / 13;
            if (!suit_done[s]) {
                applyLinear(hd.s_fc, suit_e.data() + std::size_t(s * sh), sp.data() + std::size_t(s * ah_d));
                suit_done[s] = true;
            }
            float* dst = ce_leg.data() + std::size_t(k * c_ext);
            std::memcpy(dst, card_h.data() + std::size_t(cc * ch), std::size_t(ch) * sizeof(float));
            std::memcpy(dst + ch, tac.data() + std::size_t(cc * detail::kBridgeV5TacDim),
                        std::size_t(detail::kBridgeV5TacDim) * sizeof(float));
        }
        detail::applyLinearBatch(hd.c_fc, ce_leg.data(), ax.data(), n_legal);
        for (int k = 0; k < n_legal; ++k) {
            const int s = legal_canon_cards[k] / 13;
            float* ak = ax.data() + std::size_t(k * ah_d);
            const float* s_vec = sp.data() + std::size_t(s * ah_d);
            for (int j = 0; j < ah_d; ++j) ak[j] = (ak[j] + hp[std::size_t(j)]) + s_vec[j];
            applyLN(hd.adv_ln1, ak);
            for (int j = 0; j < ah_d; ++j) ak[j] = silu(ak[j]);
        }
        detail::applyResBlockBatch(hd.adv_res, ax.data(), ar.data(), n_legal, scratch);
        if (q_out != nullptr || !hd.has_policy) {
            detail::applyLinearBatch(hd.adv_out, ar.data(), adv_vals.data(), n_legal);
        }
        if (probs_out != nullptr && hd.has_policy) {
            detail::applyLinearBatch(hd.pi_out, ar.data(), pi_vals.data(), n_legal);
        }

        const double inv_t = 1.0 / std::max(double(matchpoint ? temp_mp_ : temp_imp_) * std::max(temp_scale, 1e-3), 1e-4);
        double mx = -1e30;
        if (q_out != nullptr) {
            float mean_adv = 0.0f;
            for (int k = 0; k < n_legal; ++k) mean_adv += adv_vals[std::size_t(k)];
            mean_adv /= float(n_legal);
            for (int k = 0; k < n_legal; ++k) {
                const double qv = double(v_val + (adv_vals[std::size_t(k)] - mean_adv));
                q_out[k] = qv;
                if (probs_out) {
                    const double lg = (hd.has_policy ? double(pi_vals[std::size_t(k)]) : qv) * inv_t;
                    probs_out[k] = lg;
                    if (lg > mx) mx = lg;
                }
            }
        } else if (probs_out != nullptr) {
            const float* src_p = hd.has_policy ? pi_vals.data() : adv_vals.data();
            for (int k = 0; k < n_legal; ++k) {
                const double lg = double(src_p[k]) * inv_t;
                probs_out[k] = lg;
                if (lg > mx) mx = lg;
            }
        }
        if (probs_out) {
            double sum = 0.0;
            for (int k = 0; k < n_legal; ++k) {
                probs_out[k] = std::exp(std::max(-40.0, probs_out[k] - mx));
                sum += probs_out[k];
            }
            const double inv_s = 1.0 / std::max(sum, 1e-12);
            for (int k = 0; k < n_legal; ++k) probs_out[k] *= inv_s;
        }
    }

    void forwardV3Batch(const float* card_feat_batch, const float* glob_feat_batch,
                        const int* legal_canon_cards, int legal_stride, const int* n_legal, int B,
                        double* probs_out, const int* played_k, double* played_prob_out,
                        bool matchpoint, const float* shared_seq_h, double temp_scale = 1.0,
                        double regret_alpha = 0.0) const {
        using namespace cardbot::nn;
        int total_legal = 0;
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            const int* lc = legal_canon_cards + std::size_t(b) * std::size_t(legal_stride);
            for (int k = 0; k < nl; ++k) {
                if (lc[k] < 0 || lc[k] >= kCards) {
                    throw std::out_of_range("DualQModelV5::forwardProbsBatch: canonical card index out of [0, 51]");
                }
            }
            total_legal += nl;
        }
        if (total_legal == 0) return;

        const int ch = card_hidden_;
        const int sh = suit_hidden_;
        const int gh = glob_hidden_;
        const int sqh = seq_hidden_;
        const int W = width_;
        const int ah_d = adv_hidden_;
        const int c_in = card_dim_ + detail::kBridgeV5TacDim;
        const int c_ext = ch + detail::kBridgeV5TacDim;
        const int fused_dim = 4 * sh + gh + sqh;
        const std::size_t cf_stride = std::size_t(kCards * card_dim_);

        thread_local std::vector<float> cf_ext, tac, card_h, suit_e, glob_e, seq_h_all, fused, h_a, h_b, rb_scratch;
        thread_local std::vector<float> hp, sp, ce_leg, ax, ar, adv_vals;
        thread_local std::vector<double> tmp_p_vec;
        const auto ensure = [](std::vector<float>& v, std::size_t n) {
            if (v.size() < n) v.resize(n);
        };
        ensure(cf_ext, std::size_t(B) * std::size_t(kCards * c_in));
        ensure(tac, std::size_t(B) * std::size_t(kCards * detail::kBridgeV5TacDim));
        ensure(card_h, std::size_t(B) * std::size_t(kCards * ch));
        ensure(suit_e, std::size_t(B) * std::size_t(4 * sh));
        ensure(glob_e, std::size_t(B) * std::size_t(gh));
        ensure(fused, std::size_t(B) * std::size_t(fused_dim));
        ensure(h_a, std::size_t(B) * std::size_t(W));
        ensure(h_b, std::size_t(B) * std::size_t(W));
        ensure(hp, std::size_t(B) * std::size_t(ah_d));
        ensure(sp, std::size_t(B) * std::size_t(4 * ah_d));
        ensure(ce_leg, std::size_t(total_legal) * std::size_t(c_ext));
        ensure(ax, std::size_t(total_legal) * std::size_t(ah_d));
        ensure(ar, std::size_t(total_legal) * std::size_t(ah_d));
        ensure(adv_vals, std::size_t(total_legal));

        // 1. Tactical derivation + batched per-card projection [B * 52, 38 -> ch]
        for (int b = 0; b < B; ++b) {
            detail::deriveCardTacticalFeatsV5(
                card_feat_batch + std::size_t(b) * cf_stride,
                glob_feat_batch + std::size_t(b) * std::size_t(glob_dim_),
                cf_ext.data() + std::size_t(b) * std::size_t(kCards * c_in),
                tac.data() + std::size_t(b) * std::size_t(kCards * detail::kBridgeV5TacDim));
        }
        detail::applyLinearBatch(card_fc_, cf_ext.data(), card_h.data(), B * kCards);
        for (int b = 0; b < B; ++b) {
            float* ch_b = card_h.data() + std::size_t(b) * std::size_t(kCards * ch);
            for (int cc = 0; cc < kCards; ++cc) {
                const int s = cc / 13;
                const int r = cc % 13;
                float* dst = ch_b + std::size_t(cc * ch);
                const float* re = rank_emb_.data() + std::size_t(r * ch);
                const float* se_e = suit_emb_.data() + std::size_t(s * ch);
                for (int i = 0; i < ch; ++i) dst[i] = (dst[i] + re[i]) + se_e[i];
                applyLN(card_ln_, dst);
                for (int i = 0; i < ch; ++i) dst[i] = silu(dst[i]);
            }
        }

        // 2. Shared per-suit MLP [B * 4, 13*ch -> sh]
        detail::applyLinearBatch(suit_fc_, card_h.data(), suit_e.data(), B * 4);
        for (int bs = 0; bs < B * 4; ++bs) {
            float* se = suit_e.data() + std::size_t(bs * sh);
            applyLN(suit_ln_, se);
            for (int i = 0; i < sh; ++i) se[i] = silu(se[i]);
        }

        // 3. Global + auction projection [B, glob_dim -> gh]
        detail::applyLinearBatch(glob_fc_, glob_feat_batch, glob_e.data(), B);
        for (int b = 0; b < B; ++b) {
            float* ge = glob_e.data() + std::size_t(b * gh);
            applyLN(glob_ln_, ge);
            for (int i = 0; i < gh; ++i) ge[i] = silu(ge[i]);
        }

        // 4. Public sequence vector: shared across all B worlds when provided (ZERO GRU work!), else computed per item
        if (!shared_seq_h) {
            ensure(seq_h_all, std::size_t(B) * std::size_t(sqh));
            for (int b = 0; b < B; ++b) {
                computePublicSeqH(card_feat_batch + std::size_t(b) * cf_stride,
                                  glob_feat_batch + std::size_t(b) * std::size_t(glob_dim_),
                                  nullptr, 0, seq_h_all.data() + std::size_t(b * sqh));
            }
        }

        // 5. Trunk fusion + depth x ResBlock(W)
        for (int b = 0; b < B; ++b) {
            float* fb = fused.data() + std::size_t(b * fused_dim);
            std::memcpy(fb, suit_e.data() + std::size_t(b * 4 * sh), std::size_t(4 * sh) * sizeof(float));
            std::memcpy(fb + 4 * sh, glob_e.data() + std::size_t(b * gh), std::size_t(gh) * sizeof(float));
            const float* sq_b = shared_seq_h ? shared_seq_h : (seq_h_all.data() + std::size_t(b * sqh));
            std::memcpy(fb + 4 * sh + gh, sq_b, std::size_t(sqh) * sizeof(float));
        }
        detail::applyLinearBatch(trunk_in_, fused.data(), h_a.data(), B);
        for (int b = 0; b < B; ++b) {
            float* ha = h_a.data() + std::size_t(b * W);
            applyLN(trunk_ln_, ha);
            for (int i = 0; i < W; ++i) ha[i] = silu(ha[i]);
        }
        float* cur = h_a.data();
        float* nxt = h_b.data();
        for (int i = 0; i < depth_; ++i) {
            detail::applyResBlockBatch(blocks_[std::size_t(i)], cur, nxt, B, rb_scratch);
            std::swap(cur, nxt);
        }

        // 6. Batched Direct-Trunk Deep Per-Legal-Card Advantage Head (value branch skipped!)
        const DuelingHeadV5& hd = matchpoint ? mp_head_ : imp_head_;
        detail::applyLinearBatch(hd.h_fc, cur, hp.data(), B);
        detail::applyLinearBatch(hd.s_fc, suit_e.data(), sp.data(), B * 4);

        int idx = 0;
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            const int* lc = legal_canon_cards + std::size_t(b) * std::size_t(legal_stride);
            const float* ch_b = card_h.data() + std::size_t(b) * std::size_t(kCards * ch);
            const float* tac_b = tac.data() + std::size_t(b) * std::size_t(kCards * detail::kBridgeV5TacDim);
            for (int k = 0; k < nl; ++k) {
                const int cc = lc[k];
                float* dst = ce_leg.data() + std::size_t(idx) * std::size_t(c_ext);
                std::memcpy(dst, ch_b + std::size_t(cc * ch), std::size_t(ch) * sizeof(float));
                std::memcpy(dst + ch, tac_b + std::size_t(cc * detail::kBridgeV5TacDim),
                            std::size_t(detail::kBridgeV5TacDim) * sizeof(float));
                ++idx;
            }
        }
        detail::applyLinearBatch(hd.c_fc, ce_leg.data(), ax.data(), total_legal);
        idx = 0;
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            const int* lc = legal_canon_cards + std::size_t(b) * std::size_t(legal_stride);
            const float* hp_b = hp.data() + std::size_t(b * ah_d);
            const float* sp_b = sp.data() + std::size_t(b * 4 * ah_d);
            for (int k = 0; k < nl; ++k) {
                const int s = lc[k] / 13;
                float* ak = ax.data() + std::size_t(idx * ah_d);
                const float* sp_bs = sp_b + std::size_t(s * ah_d);
                for (int j = 0; j < ah_d; ++j) ak[j] = (ak[j] + hp_b[j]) + sp_bs[j];
                applyLN(hd.adv_ln1, ak);
                for (int j = 0; j < ah_d; ++j) ak[j] = silu(ak[j]);
                ++idx;
            }
        }
        detail::applyResBlockBatch(hd.adv_res, ax.data(), ar.data(), total_legal, rb_scratch);
        detail::applyLinearBatch(hd.has_policy ? hd.pi_out : hd.adv_out, ar.data(), adv_vals.data(), total_legal);

        // 7. Per-item softmax
        const double inv_t = 1.0 / std::max(double(matchpoint ? temp_mp_ : temp_imp_) * std::max(temp_scale, 1e-3), 1e-4);
        idx = 0;
        for (int b = 0; b < B; ++b) {
            const int nl = n_legal[b];
            if (nl <= 0) continue;
            const float* ab = adv_vals.data() + std::size_t(idx);
            idx += nl;
            double mx = -1e30;
            for (int k = 0; k < nl; ++k) {
                const double lg = double(ab[k]) * inv_t;
                if (lg > mx) mx = lg;
            }
            double tmp_p[13];
            double* po = probs_out ? (probs_out + std::size_t(b) * std::size_t(legal_stride))
                                   : ((nl <= 13) ? tmp_p : (tmp_p_vec.resize(std::size_t(nl)), tmp_p_vec.data()));
            double sum = 0.0;
            for (int k = 0; k < nl; ++k) {
                po[k] = std::exp(std::max(-40.0, double(ab[k]) * inv_t - mx));
                sum += po[k];
            }
            const double inv_s = 1.0 / std::max(sum, 1e-12);
            for (int k = 0; k < nl; ++k) po[k] *= inv_s;
            if (played_prob_out && played_k) {
                const int pk = played_k[b];
                if (pk >= 0 && pk < nl) {
                    played_prob_out[b] =
                        (regret_alpha > 0.0) ? (po[pk] * std::pow(std::max(sum, 1e-12), regret_alpha)) : po[pk];
                } else {
                    played_prob_out[b] = 1.0 / double(nl);
                }
            }
        }
    }

    bool loaded_ = false;
    int version_ = 0;
    int card_dim_ = 0, glob_dim_ = 0;
    int card_hidden_ = 0, suit_hidden_ = 0, glob_hidden_ = 0;
    int width_ = 0, depth_ = 0, val_hidden_ = 0;
    int pub_hidden_ = 0, seq_hidden_ = 0, adv_hidden_ = 0;
    int num_sys_ = 0;
    float temp_imp_ = 0.06f;
    float temp_mp_ = 0.035f;

    cardbot::nn::Linear card_fc_;
    std::vector<float> rank_emb_;  // [13, card_hidden]
    std::vector<float> suit_emb_;  // [4, card_hidden]
    cardbot::nn::LayerNorm card_ln_;
    cardbot::nn::Linear suit_fc_;
    cardbot::nn::LayerNorm suit_ln_;
    cardbot::nn::Linear glob_fc_;
    cardbot::nn::LayerNorm glob_ln_;
    cardbot::nn::Linear trunk_in_;
    cardbot::nn::LayerNorm trunk_ln_;
    std::vector<cardbot::nn::ResBlock> blocks_;
    // v2 heads
    cardbot::nn::Linear v_fc1_, v_fc2_;
    cardbot::nn::LayerNorm v_ln1_;
    cardbot::nn::Linear trunk_to_suit_;
    cardbot::nn::Linear trunk_to_rank_;
    cardbot::nn::Linear adv_fc1_, adv_fc2_;
    cardbot::nn::LayerNorm adv_ln1_;
    // v3 public unified sequence branch + separate deep IMP/MP Dueling Heads
    cardbot::nn::Linear pub_fc_;
    std::vector<float> pub_rank_emb_;  // [13, pub_hidden]
    std::vector<float> pub_suit_emb_;  // [4, pub_hidden]
    cardbot::nn::LayerNorm pub_ln_;
    cardbot::nn::Linear auc_in_;
    std::vector<float> sys_emb_;  // [num_sys, seq_hidden] (v4)
    cardbot::nn::LayerNorm auc_in_ln_;
    cardbot::nn::Linear trick_fc_;
    cardbot::nn::LayerNorm trick_ln_;
    cardbot::nn::GruLayer seq_gru_;
    DuelingHeadV5 imp_head_;
    DuelingHeadV5 mp_head_;
};

}  // namespace bridge
