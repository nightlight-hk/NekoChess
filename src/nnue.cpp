#include "nnue.h"
#include "bitboard.h"
#include "board.h"
#include "movegen.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NEKOCHESS_X86_64 1
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define NEKOCHESS_ARM64 1
#endif

namespace nekochess::nnue {

namespace {

std::unique_ptr<Network> g_network;

#if defined(NEKOCHESS_X86_64) && (defined(__GNUC__) || defined(__clang__))
#define NEKOCHESS_HAS_RUNTIME_AVX2 1
bool cpu_has_avx2() {
    static const bool supported = []() {
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported;
}

__attribute__((target("avx2")))
void vec_add_avx2(int16_t* dst, const int16_t* w) {
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
    }
}

__attribute__((target("avx2")))
void vec_sub_avx2(int16_t* dst, const int16_t* w) {
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a, b));
    }
}

__attribute__((target("avx2")))
void vec_copy_apply_avx2(int16_t* dst, const int16_t* src,
                         const int16_t* const* rem_w, int rem_n,
                         const int16_t* const* add_w, int add_n) {
    if (rem_n == 1 && add_n == 1) {
        const int16_t* r0 = rem_w[0];
        const int16_t* a0 = add_w[0];
        for (int i = 0; i < HIDDEN_SIZE; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 48)));
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        }
        return;
    }
    if (rem_n == 2 && add_n == 1) {
        const int16_t* r0 = rem_w[0];
        const int16_t* r1 = rem_w[1];
        const int16_t* a0 = add_w[0];
        for (int i = 0; i < HIDDEN_SIZE; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 48)));
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + 48)));
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        }
        return;
    }
    if (rem_n == 2 && add_n == 2) {
        const int16_t* r0 = rem_w[0];
        const int16_t* r1 = rem_w[1];
        const int16_t* a0 = add_w[0];
        const int16_t* a1 = add_w[1];
        for (int i = 0; i < HIDDEN_SIZE; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + 48)));
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + 48)));
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 48)));
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        }
        return;
    }
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        for (int r = 0; r < rem_n; ++r) {
            v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(rem_w[r] + i)));
        }
        for (int a = 0; a < add_n; ++a) {
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_w[a] + i)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
}

__attribute__((target("avx2")))
int forward_avx2_impl(const int16_t stm_acc[HIDDEN_SIZE],
                      const int16_t ntm_acc[HIDDEN_SIZE],
                      const int16_t out_weights[2 * HIDDEN_SIZE],
                      int16_t out_bias) {
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_qa   = _mm256_set1_epi16(QA);
    int64_t sum = 0;
    alignas(32) int32_t lanes[8];

    // Flush v_sum after each perspective half for generous int32 overflow headroom.
    __m256i v_sum = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(stm_acc + i));
        __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(out_weights + i));
        __m256i c = _mm256_min_epi16(_mm256_max_epi16(a, v_zero), v_qa);
        __m256i prod = _mm256_mullo_epi16(c, w);
        v_sum = _mm256_add_epi32(v_sum, _mm256_madd_epi16(prod, c));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v_sum);
    for (int32_t x : lanes) sum += x;

    v_sum = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(ntm_acc + i));
        __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(out_weights + HIDDEN_SIZE + i));
        __m256i c = _mm256_min_epi16(_mm256_max_epi16(a, v_zero), v_qa);
        __m256i prod = _mm256_mullo_epi16(c, w);
        v_sum = _mm256_add_epi32(v_sum, _mm256_madd_epi16(prod, c));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v_sum);
    for (int32_t x : lanes) sum += x;

    int64_t output = sum / QA;
    output += static_cast<int64_t>(out_bias);
    output *= EVAL_SCALE;
    output /= (QA * QB);
    return static_cast<int>(output);
}
#endif

#if defined(NEKOCHESS_X86_64)
void vec_add_sse2(int16_t* dst, const int16_t* w) {
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        __m128i a = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i));
        __m128i b = _mm_load_si128(reinterpret_cast<const __m128i*>(w + i));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i), _mm_add_epi16(a, b));
    }
}

void vec_sub_sse2(int16_t* dst, const int16_t* w) {
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        __m128i a = _mm_load_si128(reinterpret_cast<const __m128i*>(dst + i));
        __m128i b = _mm_load_si128(reinterpret_cast<const __m128i*>(w + i));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i), _mm_sub_epi16(a, b));
    }
}

void vec_copy_apply_sse2(int16_t* dst, const int16_t* src,
                         const int16_t* const* rem_w, int rem_n,
                         const int16_t* const* add_w, int add_n) {
    if (rem_n == 1 && add_n == 1) {
        const int16_t* r0 = rem_w[0];
        const int16_t* a0 = add_w[0];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i));
            __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 8));
            v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(r0 + i)));
            v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(r0 + i + 8)));
            v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(a0 + i)));
            v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(a0 + i + 8)));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + i), v0);
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        }
        return;
    }
    if (rem_n == 2 && add_n == 1) {
        const int16_t* r0 = rem_w[0];
        const int16_t* r1 = rem_w[1];
        const int16_t* a0 = add_w[0];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i));
            __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 8));
            v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(r0 + i)));
            v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(r0 + i + 8)));
            v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(r1 + i)));
            v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(r1 + i + 8)));
            v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(a0 + i)));
            v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(a0 + i + 8)));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + i), v0);
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        }
        return;
    }
    if (rem_n == 2 && add_n == 2) {
        const int16_t* r0 = rem_w[0];
        const int16_t* r1 = rem_w[1];
        const int16_t* a0 = add_w[0];
        const int16_t* a1 = add_w[1];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i));
            __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(src + i + 8));
            v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(r0 + i)));
            v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(r0 + i + 8)));
            v0 = _mm_sub_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(r1 + i)));
            v1 = _mm_sub_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(r1 + i + 8)));
            v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(a0 + i)));
            v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(a0 + i + 8)));
            v0 = _mm_add_epi16(v0, _mm_load_si128(reinterpret_cast<const __m128i*>(a1 + i)));
            v1 = _mm_add_epi16(v1, _mm_load_si128(reinterpret_cast<const __m128i*>(a1 + i + 8)));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + i), v0);
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + i + 8), v1);
        }
        return;
    }
    std::memcpy(dst, src, HIDDEN_SIZE * sizeof(int16_t));
    for (int r = 0; r < rem_n; ++r) vec_sub_sse2(dst, rem_w[r]);
    for (int a = 0; a < add_n; ++a) vec_add_sse2(dst, add_w[a]);
}
#endif

#if defined(NEKOCHESS_ARM64)
int forward_neon_impl(const int16_t stm_acc[HIDDEN_SIZE],
                      const int16_t ntm_acc[HIDDEN_SIZE],
                      const int16_t out_weights[2 * HIDDEN_SIZE],
                      int16_t out_bias) {
    const int16x8_t v_zero = vdupq_n_s16(0);
    const int16x8_t v_qa   = vdupq_n_s16(QA);
    int64x2_t v_sum = vdupq_n_s64(0);

    auto accumulate_half = [&](const int16_t* acc, const int16_t* weights) {
        for (int i = 0; i < HIDDEN_SIZE; i += 8) {
            int16x8_t a = vld1q_s16(acc + i);
            int16x8_t w = vld1q_s16(weights + i);
            int16x8_t c = vminq_s16(vmaxq_s16(a, v_zero), v_qa);
            int16x8_t prod = vmulq_s16(c, w);
            int32x4_t lo = vmull_s16(vget_low_s16(prod), vget_low_s16(c));
            int32x4_t hi = vmull_s16(vget_high_s16(prod), vget_high_s16(c));
            v_sum = vpadalq_s32(v_sum, lo);
            v_sum = vpadalq_s32(v_sum, hi);
        }
    };

    accumulate_half(stm_acc, out_weights);
    accumulate_half(ntm_acc, out_weights + HIDDEN_SIZE);

    int64_t sum = vgetq_lane_s64(v_sum, 0) + vgetq_lane_s64(v_sum, 1);
    int64_t output = sum / QA;
    output += static_cast<int64_t>(out_bias);
    output *= EVAL_SCALE;
    output /= (QA * QB);
    return static_cast<int>(output);
}
#endif

void vec_add(int16_t* dst, const int16_t* w) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) { vec_add_avx2(dst, w); return; }
#endif
#if defined(NEKOCHESS_X86_64)
    vec_add_sse2(dst, w);
#elif defined(NEKOCHESS_ARM64)
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        vst1q_s16(dst + i, vaddq_s16(vld1q_s16(dst + i), vld1q_s16(w + i)));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) dst[i] = static_cast<int16_t>(dst[i] + w[i]);
#endif
}

void vec_sub(int16_t* dst, const int16_t* w) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) { vec_sub_avx2(dst, w); return; }
#endif
#if defined(NEKOCHESS_X86_64)
    vec_sub_sse2(dst, w);
#elif defined(NEKOCHESS_ARM64)
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        vst1q_s16(dst + i, vsubq_s16(vld1q_s16(dst + i), vld1q_s16(w + i)));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) dst[i] = static_cast<int16_t>(dst[i] - w[i]);
#endif
}

void vec_copy_apply(int16_t* dst, const int16_t* src,
                    const int16_t* const* rem_w, int rem_n,
                    const int16_t* const* add_w, int add_n) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) {
        vec_copy_apply_avx2(dst, src, rem_w, rem_n, add_w, add_n);
        return;
    }
#endif
#if defined(NEKOCHESS_X86_64)
    vec_copy_apply_sse2(dst, src, rem_w, rem_n, add_w, add_n);
    return;
#endif
    std::memcpy(dst, src, HIDDEN_SIZE * sizeof(int16_t));
    for (int r = 0; r < rem_n; ++r) vec_sub(dst, rem_w[r]);
    for (int a = 0; a < add_n; ++a) vec_add(dst, add_w[a]);
}

bool validate_weights(const Network& net) {
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) {
            int16_t w = net.output_weights[b][i];
            if (w < -128 || w > 128) return false;
        }
    }
    return true;
}

bool same_bucket_and_mirror(Color perspective, Square k1, Square k2) {
    Square r1 = relative_square(perspective, k1);
    Square r2 = relative_square(perspective, k2);
    return (file_of(r1) >= 4) == (file_of(r2) >= 4) &&
           KING_BUCKET[r1] == KING_BUCKET[r2];
}

} // namespace

const char* active_simd_backend() {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) return "AVX2";
#endif
#if defined(NEKOCHESS_X86_64)
    return "SSE2";
#elif defined(NEKOCHESS_ARM64)
    return "NEON";
#else
    return "scalar";
#endif
}

void FinnyTable::reset(const Network& net) {
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int m = 0; m < 2; ++m) {
            for (int b = 0; b < KING_BUCKETS; ++b) {
                FinnyEntry& e = entries[c][m][b];
                std::memcpy(e.values, net.feature_bias, sizeof(e.values));
                std::memset(e.pieces_bb, 0, sizeof(e.pieces_bb));
                std::memset(e.color_bb, 0, sizeof(e.color_bb));
                e.initialized = true;
            }
        }
    }
}

void State::push_lazy(const DirtyPiece& dp) {
    if (top + 1 >= MAX_PLY + 8) {
        std::cerr << "FATAL: NNUE accumulator stack overflow (top=" << top << ")\n";
        std::abort();
    }
    ++top;
    stack[top].computed[WHITE] = false;
    stack[top].computed[BLACK] = false;
    stack[top].dirty = dp;
}

void State::pop() {
    if (top <= 0) {
        std::cerr << "FATAL: NNUE accumulator stack underflow\n";
        std::abort();
    }
    --top;
}

void State::refresh_perspective(const Network& net, Color perspective, Square king_sq,
                                const Bitboard pieces_bb[PIECE_TYPE_NB],
                                const Bitboard color_bb[COLOR_NB]) {
    Square rel_king = relative_square(perspective, king_sq);
    int mirror = file_of(rel_king) >= 4 ? 1 : 0;
    int bucket = KING_BUCKET[rel_king];
    FinnyEntry& entry = finny.entries[perspective][mirror][bucket];

    if (!entry.initialized) {
        std::memcpy(entry.values, net.feature_bias, sizeof(entry.values));
        std::memset(entry.pieces_bb, 0, sizeof(entry.pieces_bb));
        std::memset(entry.color_bb, 0, sizeof(entry.color_bb));
        entry.initialized = true;
    }

    int16_t* vals = entry.values;
    for (int c = 0; c < COLOR_NB; ++c) {
        Color pc = static_cast<Color>(c);
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            Bitboard prev = entry.pieces_bb[pt] & entry.color_bb[c];
            Bitboard curr = pieces_bb[pt] & color_bb[c];
            Bitboard to_remove = prev & ~curr;
            Bitboard to_add    = curr & ~prev;
            Piece piece = make_piece(pc, static_cast<PieceType>(pt));

            while (to_remove) {
                Square sq = bitboard::pop_lsb(to_remove);
                vec_sub(vals, net.feature_weights[feature_index(perspective, king_sq, piece, sq)]);
            }
            while (to_add) {
                Square sq = bitboard::pop_lsb(to_add);
                vec_add(vals, net.feature_weights[feature_index(perspective, king_sq, piece, sq)]);
            }
        }
    }

    for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) entry.pieces_bb[pt] = pieces_bb[pt];
    for (int c = 0; c < COLOR_NB; ++c) entry.color_bb[c] = color_bb[c];

    std::memcpy(stack[top].values[perspective], vals, sizeof(entry.values));
    stack[top].computed[perspective] = true;
}

void State::ensure_computed(const Network& net, Color perspective, const Board& pos) {
    if (stack[top].computed[perspective]) return;

    Square curr_king = pos.king_square(perspective);

    // Find nearest computed ancestor without a bucket/mirror change along the path
    int ancestor = top;
    bool need_refresh = false;
    while (ancestor > 0 && !stack[ancestor].computed[perspective]) {
        Square prev_k = stack[ancestor - 1].dirty.king_sq[perspective];
        Square this_k = stack[ancestor].dirty.king_sq[perspective];
        if (prev_k == SQ_NONE || this_k == SQ_NONE || !same_bucket_and_mirror(perspective, prev_k, this_k)) {
            need_refresh = true;
            break;
        }
        --ancestor;
        if (top - ancestor > 4) {
            need_refresh = true;
            break;
        }
    }

    if (need_refresh || !stack[ancestor].computed[perspective]) {
        refresh_perspective(net, perspective, curr_king, pos.piece_bbs(), pos.color_bbs());
        return;
    }

    // Materialize forward lazily from ancestor + 1 .. top
    for (int i = ancestor + 1; i <= top; ++i) {
        const DirtyPiece& dp = stack[i].dirty;
        Square ksq = dp.king_sq[perspective];
        const int16_t* rem_w[2];
        const int16_t* add_w[2];
        for (int r = 0; r < dp.rem_count; ++r) {
            rem_w[r] = net.feature_weights[feature_index(perspective, ksq, dp.rem_p[r], dp.rem_sq[r])];
        }
        for (int a = 0; a < dp.add_count; ++a) {
            add_w[a] = net.feature_weights[feature_index(perspective, ksq, dp.add_p[a], dp.add_sq[a])];
        }
        vec_copy_apply(stack[i].values[perspective], stack[i - 1].values[perspective],
                       rem_w, dp.rem_count, add_w, dp.add_count);
        stack[i].computed[perspective] = true;
    }
}

void State::recompute_full(const Network& net, Color perspective, Square king_sq,
                           const Bitboard pieces_bb[PIECE_TYPE_NB],
                           const Bitboard color_bb[COLOR_NB],
                           int16_t out[HIDDEN_SIZE]) {
    std::memcpy(out, net.feature_bias, HIDDEN_SIZE * sizeof(int16_t));
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            Bitboard bb = pieces_bb[pt] & color_bb[c];
            Piece piece = make_piece(static_cast<Color>(c), static_cast<PieceType>(pt));
            while (bb) {
                Square sq = bitboard::pop_lsb(bb);
                int idx = feature_index(perspective, king_sq, piece, sq);
                const int16_t* w = net.feature_weights[idx];
                for (int i = 0; i < HIDDEN_SIZE; ++i) {
                    out[i] = static_cast<int16_t>(out[i] + w[i]);
                }
            }
        }
    }
}

void State::reset(const Board& pos, const Network& net) {
    top = 0;
    finny.reset(net);
    stack[0].dirty = DirtyPiece{};
    stack[0].dirty.king_sq[WHITE] = pos.king_square(WHITE);
    stack[0].dirty.king_sq[BLACK] = pos.king_square(BLACK);
    refresh_perspective(net, WHITE, pos.king_square(WHITE), pos.piece_bbs(), pos.color_bbs());
    refresh_perspective(net, BLACK, pos.king_square(BLACK), pos.piece_bbs(), pos.color_bbs());
}

bool save(const std::string& path, const Network& net) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    FileHeader hdr{};
    hdr.magic[0] = 'N'; hdr.magic[1] = 'E'; hdr.magic[2] = 'K'; hdr.magic[3] = 'O';
    hdr.version = FORMAT_VERSION;
    hdr.input_size = INPUT_SIZE;
    hdr.king_buckets = KING_BUCKETS;
    hdr.hidden_size = HIDDEN_SIZE;
    hdr.output_buckets = OUTPUT_BUCKETS;
    hdr.qa = QA;
    hdr.qb = QB;
    hdr.eval_scale = EVAL_SCALE;
    hdr.reserved = 0;

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(net.feature_weights), sizeof(net.feature_weights));
    out.write(reinterpret_cast<const char*>(net.feature_bias), sizeof(net.feature_bias));
    out.write(reinterpret_cast<const char*>(net.output_weights), sizeof(net.output_weights));
    out.write(reinterpret_cast<const char*>(net.output_bias), sizeof(net.output_bias));
    return static_cast<bool>(out);
}

bool load(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize file_size = in.tellg();
    in.seekg(0, std::ios::beg);

    auto net = std::make_unique<Network>();
    const std::streamsize packed_size =
        static_cast<std::streamsize>(sizeof(FileHeader) + sizeof(net->feature_weights) +
                                     sizeof(net->feature_bias) + sizeof(net->output_weights) +
                                     sizeof(net->output_bias));

    if (file_size == packed_size) {
        FileHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in || std::memcmp(hdr.magic, "NEKO", 4) != 0 ||
            hdr.version != FORMAT_VERSION ||
            hdr.input_size != INPUT_SIZE ||
            hdr.king_buckets != KING_BUCKETS ||
            hdr.hidden_size != HIDDEN_SIZE ||
            hdr.output_buckets != OUTPUT_BUCKETS ||
            hdr.qa != QA || hdr.qb != QB || hdr.eval_scale != EVAL_SCALE) {
            return false;
        }
        in.read(reinterpret_cast<char*>(net->feature_weights), sizeof(net->feature_weights));
        in.read(reinterpret_cast<char*>(net->feature_bias), sizeof(net->feature_bias));
        in.read(reinterpret_cast<char*>(net->output_weights), sizeof(net->output_weights));
        in.read(reinterpret_cast<char*>(net->output_bias), sizeof(net->output_bias));
        if (!in) return false;
    } else if (file_size == static_cast<std::streamsize>(sizeof(Network))) {
        // Legacy raw struct layout (used by diagnostic zero-net fixtures)
        in.read(reinterpret_cast<char*>(net.get()), sizeof(Network));
        if (!in) return false;
    } else {
        return false;
    }

    if (!validate_weights(*net)) return false;
    g_network = std::move(net);
    return true;
}

void unload() {
    g_network.reset();
}

bool is_loaded() {
    return g_network != nullptr;
}

const Network* current_network() {
    return g_network.get();
}

int forward_scalar(const int16_t stm_acc[HIDDEN_SIZE],
                   const int16_t ntm_acc[HIDDEN_SIZE],
                   const int16_t out_weights[2 * HIDDEN_SIZE],
                   int16_t out_bias) {
    int64_t sum = 0;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int64_t a = std::clamp<int64_t>(stm_acc[i], 0, QA);
        int64_t w = out_weights[i];
        sum += (a * w) * a;
    }
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int64_t a = std::clamp<int64_t>(ntm_acc[i], 0, QA);
        int64_t w = out_weights[HIDDEN_SIZE + i];
        sum += (a * w) * a;
    }
    int64_t output = sum / QA;
    output += static_cast<int64_t>(out_bias);
    output *= EVAL_SCALE;
    output /= (QA * QB);
    return static_cast<int>(output);
}

int forward_sse2(const int16_t stm_acc[HIDDEN_SIZE],
                 const int16_t ntm_acc[HIDDEN_SIZE],
                 const int16_t out_weights[2 * HIDDEN_SIZE],
                 int16_t out_bias) {
#if defined(NEKOCHESS_X86_64)
    const __m128i v_zero = _mm_setzero_si128();
    const __m128i v_qa   = _mm_set1_epi16(QA);
    int64_t sum = 0;

    // Flush v_sum every 128 elements so each of the 4 int32 lanes holds at most
    // 64 * 255^2 * 128 = 532,684,800 (4x headroom below INT32_MAX).
    auto accumulate_half = [&](const int16_t* acc, const int16_t* weights) {
        for (int base = 0; base < HIDDEN_SIZE; base += 128) {
            __m128i v_sum = _mm_setzero_si128();
            for (int i = base; i < base + 128; i += 8) {
                __m128i a = _mm_load_si128(reinterpret_cast<const __m128i*>(acc + i));
                __m128i w = _mm_load_si128(reinterpret_cast<const __m128i*>(weights + i));
                __m128i c = _mm_min_epi16(_mm_max_epi16(a, v_zero), v_qa);
                __m128i prod = _mm_mullo_epi16(c, w);
                v_sum = _mm_add_epi32(v_sum, _mm_madd_epi16(prod, c));
            }
            alignas(16) int32_t lanes[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(lanes), v_sum);
            for (int32_t x : lanes) sum += x;
        }
    };

    accumulate_half(stm_acc, out_weights);
    accumulate_half(ntm_acc, out_weights + HIDDEN_SIZE);

    int64_t output = sum / QA;
    output += static_cast<int64_t>(out_bias);
    output *= EVAL_SCALE;
    output /= (QA * QB);
    return static_cast<int>(output);
#else
    return forward_scalar(stm_acc, ntm_acc, out_weights, out_bias);
#endif
}

int forward_avx2(const int16_t stm_acc[HIDDEN_SIZE],
                 const int16_t ntm_acc[HIDDEN_SIZE],
                 const int16_t out_weights[2 * HIDDEN_SIZE],
                 int16_t out_bias) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) {
        return forward_avx2_impl(stm_acc, ntm_acc, out_weights, out_bias);
    }
#endif
    return forward_sse2(stm_acc, ntm_acc, out_weights, out_bias);
}

int evaluate(const Board& pos) {
    assert(g_network != nullptr);
    State* st = const_cast<State*>(pos.nnue_state());
    assert(st != nullptr);
    st->ensure_computed(*g_network, WHITE, pos);
    st->ensure_computed(*g_network, BLACK, pos);
    Color stm = pos.side_to_move();
    int bucket = output_bucket(bitboard::popcount(pos.occupied()));
    const int16_t* stm_acc = st->stack[st->top].values[stm];
    const int16_t* ntm_acc = st->stack[st->top].values[~stm];
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) {
        return forward_avx2_impl(stm_acc, ntm_acc,
                                 g_network->output_weights[bucket],
                                 g_network->output_bias[bucket]);
    }
#endif
#if defined(NEKOCHESS_X86_64)
    return forward_sse2(stm_acc, ntm_acc,
                        g_network->output_weights[bucket],
                        g_network->output_bias[bucket]);
#elif defined(NEKOCHESS_ARM64)
    return forward_neon_impl(stm_acc, ntm_acc,
                             g_network->output_weights[bucket],
                             g_network->output_bias[bucket]);
#else
    return forward_scalar(stm_acc, ntm_acc,
                          g_network->output_weights[bucket],
                          g_network->output_bias[bucket]);
#endif
}

bool run_selftest() {
    auto net = std::make_unique<Network>();
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng;
    };
    auto next_i16 = [&](int lo, int hi) -> int16_t {
        int span = hi - lo + 1;
        return static_cast<int16_t>(lo + static_cast<int>((next_u64() >> 33) % static_cast<uint64_t>(span)));
    };

    for (int i = 0; i < HIDDEN_SIZE; ++i) net->feature_bias[i] = next_i16(-10, 10);
    for (int f = 0; f < KING_BUCKETS * INPUT_SIZE; ++f) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            net->feature_weights[f][i] = next_i16(-15, 15);
        }
    }
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) {
            net->output_weights[b][i] = next_i16(-128, 128);
        }
        net->output_bias[b] = next_i16(-50, 50);
    }

    // 1. Uniform-weight & alternating-sign SCReLU overflow checks across scalar / SSE2 / AVX2
    alignas(64) int16_t stm_acc[HIDDEN_SIZE];
    alignas(64) int16_t ntm_acc[HIDDEN_SIZE];
    alignas(64) int16_t weights[2 * HIDDEN_SIZE];

    std::fill_n(stm_acc, HIDDEN_SIZE, static_cast<int16_t>(255));
    std::fill_n(ntm_acc, HIDDEN_SIZE, static_cast<int16_t>(255));
    for (int uw : { 128, -128, 17, -17 }) {
        std::fill_n(weights, 2 * HIDDEN_SIZE, static_cast<int16_t>(uw));
        int sc = forward_scalar(stm_acc, ntm_acc, weights, 0);
        int ss = forward_sse2(stm_acc, ntm_acc, weights, 0);
        int av = forward_avx2(stm_acc, ntm_acc, weights, 0);
        if (sc != ss || sc != av) {
            std::cerr << "NNUE selftest FAIL: uniform weight " << uw
                      << " scalar=" << sc << " sse2=" << ss << " avx2=" << av << "\n";
            return false;
        }
    }

    for (int t = 0; t < 16; ++t) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            stm_acc[i] = next_i16(-300, 400);
            ntm_acc[i] = next_i16(-300, 400);
        }
        int s2 = forward_scalar(stm_acc, ntm_acc, net->output_weights[t % OUTPUT_BUCKETS], net->output_bias[t % OUTPUT_BUCKETS]);
        int e2 = forward_sse2(stm_acc, ntm_acc, net->output_weights[t % OUTPUT_BUCKETS], net->output_bias[t % OUTPUT_BUCKETS]);
        int a2 = forward_avx2(stm_acc, ntm_acc, net->output_weights[t % OUTPUT_BUCKETS], net->output_bias[t % OUTPUT_BUCKETS]);
        if (s2 != e2 || s2 != a2) {
            std::cerr << "NNUE selftest FAIL: random scalar=" << s2 << " sse2=" << e2 << " avx2=" << a2 << "\n";
            return false;
        }
    }

    // 2. Versioned format save/load round-trip + invalid-weight rejection
    struct NetGuard {
        std::unique_ptr<Network> saved;
        explicit NetGuard(std::unique_ptr<Network> test_net) : saved(std::move(g_network)) {
            g_network = std::move(test_net);
        }
        ~NetGuard() { g_network = std::move(saved); }
    } guard(std::move(net));

    {
        const std::string tmp_ok = "temp/selftest_net.neko";
        const std::string tmp_bad = "temp/selftest_bad.neko";
        if (save(tmp_ok, *g_network)) {
            if (!load(tmp_ok)) {
                std::cerr << "NNUE selftest FAIL: versioned load failed\n";
                std::remove(tmp_ok.c_str());
                return false;
            }
            const Network* before = g_network.get();
            auto bad = std::make_unique<Network>(*g_network);
            bad->output_weights[0][0] = 129;
            if (save(tmp_bad, *bad)) {
                if (load(tmp_bad) || g_network.get() != before) {
                    std::cerr << "NNUE selftest FAIL: invalid weight not rejected cleanly\n";
                    std::remove(tmp_ok.c_str());
                    std::remove(tmp_bad.c_str());
                    return false;
                }
                std::remove(tmp_bad.c_str());
            }
            std::remove(tmp_ok.c_str());
        }
    }

    // 3. Lazy incremental updates + Finny king-bucket/mirror refreshes
    State state;
    Board pos;
    pos.attach_nnue(&state);

    auto verify_pos = [&](const char* label) -> bool {
        state.ensure_computed(*g_network, WHITE, pos);
        state.ensure_computed(*g_network, BLACK, pos);
        alignas(64) int16_t ref_w[HIDDEN_SIZE];
        alignas(64) int16_t ref_b[HIDDEN_SIZE];
        state.recompute_full(*g_network, WHITE, pos.king_square(WHITE), pos.piece_bbs(), pos.color_bbs(), ref_w);
        state.recompute_full(*g_network, BLACK, pos.king_square(BLACK), pos.piece_bbs(), pos.color_bbs(), ref_b);
        if (std::memcmp(ref_w, state.stack[state.top].values[WHITE], sizeof(ref_w)) != 0 ||
            std::memcmp(ref_b, state.stack[state.top].values[BLACK], sizeof(ref_b)) != 0) {
            std::cerr << "NNUE selftest FAIL: lazy incremental mismatch at " << label << "\n";
            return false;
        }
        return true;
    };

    // Deterministic targeted checks
    pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false);
    if (!verify_pos("kiwipete_init")) return false;
    for (const char* ms : { "e1g1", "e8c8", "e2a6", "c8b8" }) {
        Move m = pos.uci_to_move(ms);
        if (m == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: bad move " << ms << "\n"; return false; }
        pos.make_move(m);
        if (!verify_pos(ms)) return false;
    }
    for (int i = 0; i < 4; ++i) {
        pos.unmake_move();
        if (!verify_pos("kiwi_unmake")) return false;
    }

    pos.set_fen("7k/P7/8/8/8/8/8/K7 w - - 0 1", false);
    Move pm = pos.uci_to_move("a7a8q");
    if (pm == MOVE_NONE) return false;
    pos.make_move(pm);
    if (!verify_pos("promo")) return false;
    pos.unmake_move();

    pos.set_fen("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", false);
    Move cpm = pos.uci_to_move("a7b8q");
    if (cpm == MOVE_NONE) return false;
    pos.make_move(cpm);
    if (!verify_pos("cap_promo")) return false;
    pos.unmake_move();

    pos.set_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", false);
    Move ep = pos.uci_to_move("e5f6");
    if (ep == MOVE_NONE) return false;
    pos.make_move(ep);
    if (!verify_pos("ep")) return false;
    pos.unmake_move();

    pos.set_fen("r2k3r/8/8/8/8/8/8/R2K3R w AHah - 0 1", true);
    Move c960 = pos.uci_to_move("d1h1");
    if (c960 == MOVE_NONE) return false;
    pos.make_move(c960);
    if (!verify_pos("c960_castle_wk")) return false;
    Move c960b = pos.uci_to_move("d8a8");
    if (c960b == MOVE_NONE) return false;
    pos.make_move(c960b);
    if (!verify_pos("c960_castle_bq")) return false;
    pos.unmake_move();
    pos.unmake_move();

    pos.make_null_move();
    if (!verify_pos("null")) return false;
    pos.unmake_null_move();
    if (!verify_pos("null_unmake")) return false;

    // 4. Random 2,000-move walk (evaluating lazily every 1-5 plies to stress multi-ply chains & Finny refresh)
    const char* seeds[] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 0 1",
        "r2k3r/pp1ppppp/2n2n2/2p5/2P5/2N2N2/PP1PPPPP/R2K3R w AHah - 0 1",
    };
    int step = 0;
    for (const char* sf : seeds) {
        pos.set_fen(sf, true);
        int depth_made = 0;
        for (int i = 0; i < 670; ++i, ++step) {
            movegen::MoveList ml;
            movegen::generate_legal(pos, ml);
            if (ml.empty() || depth_made >= 40) {
                while (depth_made > 0) {
                    pos.unmake_move();
                    --depth_made;
                }
                if (!verify_pos("rand_unwind")) return false;
                continue;
            }
            Move m = ml.moves[next_u64() % static_cast<uint64_t>(ml.count)];
            pos.make_move(m);
            ++depth_made;
            if ((step % 3) == 0 || (step % 7) == 0) {
                if (!verify_pos("rand_lazy")) return false;
            }
        }
    }

    return true;
}

} // namespace nekochess::nnue
