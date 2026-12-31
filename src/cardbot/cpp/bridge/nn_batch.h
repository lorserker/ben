#pragma once
// Shared L2-tiled 3x4 AVX2+FMA batched linear & ResBlock inference helpers for BRB5 and DualQGRU.

#include "cardbot/nn.h"

#include <algorithm>
#include <cstddef>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace bridge::detail {

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

/** Batched linear layer: Y[b, o] = l.b[o] + dot(X[b, :], l.w[o, :]) for b in 0..B-1.
 *  Uses L2 output-row tiling (OB=64) and a zero-spill 3x4 AVX2+FMA register micro-kernel so
 *  each weight tile loads from L3/DRAM once and is reused across all B batch vectors. */
inline void applyLinearBatch(const cardbot::nn::Linear& l, const float* X, float* Y, int B) {
    if (B <= 0) return;
    if (B == 1) {
        cardbot::nn::applyLinear(l, X, Y);
        return;
    }
    const int in_d = l.in_dim;
    const int out_d = l.out_dim;

#if defined(__AVX2__) && defined(__FMA__)
    const float* W = l.w.data();
    const float* bias = l.b.data();
    constexpr int kOB = 64;
    for (int ob = 0; ob < out_d; ob += kOB) {
        const int o_end = std::min(ob + kOB, out_d);
        int b = 0;
        for (; b + 4 <= B; b += 4) {
            const float* x0 = X + std::size_t(b + 0) * std::size_t(in_d);
            const float* x1 = X + std::size_t(b + 1) * std::size_t(in_d);
            const float* x2 = X + std::size_t(b + 2) * std::size_t(in_d);
            const float* x3 = X + std::size_t(b + 3) * std::size_t(in_d);
            float* y0 = Y + std::size_t(b + 0) * std::size_t(out_d);
            float* y1 = Y + std::size_t(b + 1) * std::size_t(out_d);
            float* y2 = Y + std::size_t(b + 2) * std::size_t(out_d);
            float* y3 = Y + std::size_t(b + 3) * std::size_t(out_d);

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
            float* yb = Y + std::size_t(b) * std::size_t(out_d);
            for (int o = ob; o < o_end; ++o) {
                yb[o] = bias[o] + cardbot::nn::dotProduct(W + std::size_t(o) * std::size_t(in_d), xb, in_d);
            }
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        cardbot::nn::applyLinear(l, X + std::size_t(b) * std::size_t(in_d), Y + std::size_t(b) * std::size_t(out_d));
    }
#endif
}

inline void applyResBlockBatchPostLn(const cardbot::nn::ResBlock& rb, const float* X, float* Out, int B,
                                     std::vector<float>& scratch) {
    using namespace cardbot::nn;
    const int d = rb.fc1.out_dim;
    scratch.resize(std::size_t(B) * std::size_t(d));
    applyLinearBatch(rb.fc1, X, scratch.data(), B);
    for (int b = 0; b < B; ++b) {
        float* s = scratch.data() + std::size_t(b) * std::size_t(d);
        applyLN(rb.ln1, s);
        for (int i = 0; i < d; ++i) s[i] = silu(s[i]);
    }
    applyLinearBatch(rb.fc2, scratch.data(), Out, B);
    for (int b = 0; b < B; ++b) {
        const float* x = X + std::size_t(b) * std::size_t(d);
        float* o = Out + std::size_t(b) * std::size_t(d);
        applyLN(rb.ln2, o);
        for (int i = 0; i < d; ++i) o[i] = silu(x[i] + o[i]);
    }
}

}  // namespace bridge::detail
