#include "nnue.h"
#include "bitboard.h"
#include "board.h"
#include "movegen.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(NEKOCHESS_CPUID_DISPATCH)
#include <cpuid.h>
#endif
#define NEKOCHESS_X86_64 1
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define NEKOCHESS_ARM64 1
#endif

namespace nekochess::nnue {

namespace {

std::unique_ptr<Network> g_network;

// Qsearch often returns on stand pat without writing a TT entry. Share the
// raw network result across those transpositions, independent of rule 50,
// bound, history and ply. The slot index supplies the low 16 key bits, so
// a single relaxed atomic read verifies the full key along with the score.
struct EvalCache {
    // Network replacement is serialized while all workers are idle. A
    // fresh cache always accompanies a successful load, even at a reused address.
    inline static uint64_t next_epoch = 0;
    const uint64_t epoch = ++next_epoch;
    static constexpr size_t SIZE = 1 << 17;
    static_assert(SIZE >= (1 << 16) && (SIZE & (SIZE - 1)) == 0);
    std::atomic<uint64_t> slots[SIZE]{};
};
std::unique_ptr<EvalCache> g_eval_cache;

// Keep the integer divisions in the same order as the scalar reference.
int scale_output(int64_t sum, int16_t bias) {
    return static_cast<int>((sum / QA + bias) * EVAL_SCALE / (QA * QB));
}

// Materialize ordinary moves and two-move recaptures in the forward pass.
// Other chains, castling and changes of king bucket use the general path.
struct InputRows {
    const int16_t* src;
    int16_t* dst = nullptr;
    const int16_t* remove[3] = {};
    const int16_t* add = nullptr;
    const int16_t* second_add = nullptr;
    const int16_t* third_add = nullptr;
    int16_t* finny = nullptr;
};

template<class Output, class WeightT = int16_t>
int forward_materialized(const int16_t* stm, const int16_t* ntm, const WeightT* weights, int16_t bias) {
    Output output;
    output.template half<0>({stm}, weights);
    output.template half<0>({ntm}, weights + HIDDEN_SIZE);
    return output.finish(bias);
}

#if defined(NEKOCHESS_X86_64) && (defined(__GNUC__) || defined(__clang__))
#define NEKOCHESS_HAS_RUNTIME_AVX2 1
#if defined(NEKOCHESS_CPUID_DISPATCH)
// For runtimes without __cpu_model. Only execute XGETBV after CPUID
// confirms that the OS supports it. Both XMM and YMM state must be enabled.
__attribute__((target("xsave")))
bool os_saves_ymm() {
    return (_xgetbv(0) & 6) == 6;
}
#endif
bool cpu_has_avx2() {
    static const bool supported = []() {
#if defined(NEKOCHESS_CPUID_DISPATCH)
        unsigned a, b, c, d;
        constexpr unsigned required = bit_AVX | bit_OSXSAVE;
        return __get_cpuid(1, &a, &b, &c, &d) && (c & required) == required &&
               os_saves_ymm() && __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_AVX2);
#else
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
        return __builtin_cpu_supports("avx2") != 0;
#endif
    }();
    return supported;
}

template<int Removed, int Added>
__attribute__((target("avx2")))
void apply_avx2(int16_t* dst, const int16_t* src,
                const int16_t* const* rem, const int16_t* const* add) {
    for (int i = 0; i < HIDDEN_SIZE; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const int k = i + 16 * j;
            __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + k));
            for (int r = 0; r < Removed; ++r)
                a = _mm256_sub_epi16(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(rem[r] + k)));
            for (int r = 0; r < Added; ++r)
                a = _mm256_add_epi16(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(add[r] + k)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), a);
        }
    }
}

struct Avx2Output {
    static constexpr int N = sizeof(__m256i) / sizeof(int16_t);
    static_assert((4LL * HIDDEN_SIZE / (2 * N)) * QA * QA * 128 <= INT32_MAX);
    static_assert(HIDDEN_SIZE % (4 * N) == 0);
    static_assert((HIDDEN_SIZE * sizeof(int16_t)) % 64 == 0);
    __m256i sums[4] = {};

    template<class WeightT>
    __attribute__((target("avx2")))
    static inline __m256i load_weights(const WeightT* ptr) {
        if constexpr (std::is_same_v<WeightT, int8_t>)
            return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(ptr)));
        else
            return _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr));
    }

    template<int Removed, bool Refresh = false, int Added = 1, class WeightT = int16_t>
    __attribute__((target("avx2")))
    void half(const InputRows& input, const WeightT* weights) {
        const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
        for (int i = 0; i < HIDDEN_SIZE; i += 4 * N) {
            for (int j = 0; j < 4; ++j) {
                const int k = i + N * j;
                __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(input.src + k));
                if constexpr (Removed > 0) {
                    for (int r = 0; r < Removed; ++r)
                        a = _mm256_sub_epi16(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(input.remove[r] + k)));
                    a = _mm256_add_epi16(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(input.add + k)));
                    if constexpr (Added >= 2)
                        a = _mm256_add_epi16(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(input.second_add + k)));
                    if constexpr (Added == 3)
                        a = _mm256_add_epi16(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(input.third_add + k)));
                    if constexpr (Refresh)
                        _mm256_store_si256(reinterpret_cast<__m256i*>(input.finny + k), a);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(input.dst + k), a);
                }
                const __m256i w = load_weights(weights + k);
                const __m256i c = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
                sums[j] = _mm256_add_epi32(sums[j], _mm256_madd_epi16(_mm256_mullo_epi16(c, w), c));
            }
        }
    }

    template<class WeightT = int16_t>
    __attribute__((target("avx2")))
    void refresh_and_half(int16_t* entry, int16_t* dst,
                          const int16_t* const* removed, int nr,
                          const int16_t* const* added, int na,
                          const WeightT* weights) {
        const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
        for (int i = 0; i < HIDDEN_SIZE; i += 4 * N) {
            __m256i a[4];
            for (int j = 0; j < 4; ++j)
                a[j] = _mm256_load_si256(reinterpret_cast<const __m256i*>(entry + i + N * j));
            for (int r = 0; r < nr; ++r) {
                const int16_t* row = removed[r] + i;
                for (int j = 0; j < 4; ++j)
                    a[j] = _mm256_sub_epi16(a[j], _mm256_load_si256(reinterpret_cast<const __m256i*>(row + N * j)));
            }
            for (int idx = 0; idx < na; ++idx) {
                const int16_t* row = added[idx] + i;
                for (int j = 0; j < 4; ++j)
                    a[j] = _mm256_add_epi16(a[j], _mm256_load_si256(reinterpret_cast<const __m256i*>(row + N * j)));
            }
            for (int j = 0; j < 4; ++j) {
                const int k = i + N * j;
                _mm256_store_si256(reinterpret_cast<__m256i*>(entry + k), a[j]);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), a[j]);
                const __m256i w = load_weights(weights + k);
                const __m256i c = _mm256_min_epi16(_mm256_max_epi16(a[j], zero), qa);
                sums[j] = _mm256_add_epi32(sums[j], _mm256_madd_epi16(_mm256_mullo_epi16(c, w), c));
            }
        }
    }

    __attribute__((target("avx2")))
    int finish(int16_t bias) const {
        const __m256i p01 = _mm256_add_epi32(sums[0], sums[1]);
        const __m256i p23 = _mm256_add_epi32(sums[2], sums[3]);
        alignas(32) int32_t lanes[N];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), p01);
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + N / 2), p23);
        int64_t sum = 0;
        for (int32_t x : lanes) sum += x;
        return scale_output(sum, bias);
    }
};

__attribute__((target("avx2")))
void refresh_values_avx2(int16_t* entry, int16_t* dst,
                         const int16_t* const* removed, int nr,
                         const int16_t* const* added, int na) {
    constexpr int N = sizeof(__m256i) / sizeof(int16_t);
    static_assert(HIDDEN_SIZE % (4 * N) == 0);
    for (int i = 0; i < HIDDEN_SIZE; i += 4 * N) {
        __m256i a[4];
        for (int j = 0; j < 4; ++j)
            a[j] = _mm256_load_si256(reinterpret_cast<const __m256i*>(entry + i + N * j));
        for (int r = 0; r < nr; ++r) {
            const int16_t* row = removed[r] + i;
            for (int j = 0; j < 4; ++j)
                a[j] = _mm256_sub_epi16(a[j], _mm256_load_si256(reinterpret_cast<const __m256i*>(row + N * j)));
        }
        for (int idx = 0; idx < na; ++idx) {
            const int16_t* row = added[idx] + i;
            for (int j = 0; j < 4; ++j)
                a[j] = _mm256_add_epi16(a[j], _mm256_load_si256(reinterpret_cast<const __m256i*>(row + N * j)));
        }
        for (int j = 0; j < 4; ++j) {
            const int k = i + N * j;
            _mm256_store_si256(reinterpret_cast<__m256i*>(entry + k), a[j]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), a[j]);
        }
    }
}
#endif

#if defined(NEKOCHESS_X86_64)
struct Sse2Output {
    int64_t sum = 0;
    template<int Removed, bool Refresh = false, int Added = 1>
    void half(const InputRows& input, const int16_t* weights) {
        // Each madd combines two products. Widen each accumulator vector's
        // lanes to int64_t before summing so HIDDEN_SIZE up to 4096 cannot overflow.
        constexpr int N = sizeof(__m128i) / sizeof(int16_t);
        static_assert((HIDDEN_SIZE / (2LL * N)) * QA * QA * 128 <= INT32_MAX);
        static_assert(HIDDEN_SIZE % (4 * N) == 0);
        static_assert((HIDDEN_SIZE * sizeof(int16_t)) % 64 == 0);
        const __m128i zero = _mm_setzero_si128(), qa = _mm_set1_epi16(QA);
        __m128i sums[4] = {};
        for (int i = 0; i < HIDDEN_SIZE; i += 4 * N) {
            for (int j = 0; j < 4; ++j) {
                const int k = i + N * j;
                __m128i a = _mm_load_si128(reinterpret_cast<const __m128i*>(input.src + k));
                if constexpr (Removed > 0) {
                    for (int r = 0; r < Removed; ++r)
                        a = _mm_sub_epi16(a, _mm_load_si128(reinterpret_cast<const __m128i*>(input.remove[r] + k)));
                    a = _mm_add_epi16(a, _mm_load_si128(reinterpret_cast<const __m128i*>(input.add + k)));
                    if constexpr (Added >= 2)
                        a = _mm_add_epi16(a, _mm_load_si128(reinterpret_cast<const __m128i*>(input.second_add + k)));
                    if constexpr (Added == 3)
                        a = _mm_add_epi16(a, _mm_load_si128(reinterpret_cast<const __m128i*>(input.third_add + k)));
                    if constexpr (Refresh)
                        _mm_store_si128(reinterpret_cast<__m128i*>(input.finny + k), a);
                    _mm_store_si128(reinterpret_cast<__m128i*>(input.dst + k), a);
                }
                const __m128i w = _mm_load_si128(reinterpret_cast<const __m128i*>(weights + k));
                const __m128i c = _mm_min_epi16(_mm_max_epi16(a, zero), qa);
                sums[j] = _mm_add_epi32(sums[j], _mm_madd_epi16(_mm_mullo_epi16(c, w), c));
            }
        }
        alignas(16) int32_t lanes[2 * N];
        for (int j = 0; j < 4; ++j) {
            _mm_store_si128(reinterpret_cast<__m128i*>(lanes + j * (N / 2)), sums[j]);
        }
        for (int32_t x : lanes) sum += x;
    }

    void refresh_and_half(int16_t* entry, int16_t* dst,
                          const int16_t* const* removed, int nr,
                          const int16_t* const* added, int na,
                          const int16_t* weights) {
        constexpr int N = sizeof(__m128i) / sizeof(int16_t);
        const __m128i zero = _mm_setzero_si128(), qa = _mm_set1_epi16(QA);
        __m128i sums[4] = {};
        for (int i = 0; i < HIDDEN_SIZE; i += 4 * N) {
            __m128i a[4];
            for (int j = 0; j < 4; ++j)
                a[j] = _mm_load_si128(reinterpret_cast<const __m128i*>(entry + i + N * j));
            for (int r = 0; r < nr; ++r) {
                const int16_t* row = removed[r] + i;
                for (int j = 0; j < 4; ++j)
                    a[j] = _mm_sub_epi16(a[j], _mm_load_si128(reinterpret_cast<const __m128i*>(row + N * j)));
            }
            for (int idx = 0; idx < na; ++idx) {
                const int16_t* row = added[idx] + i;
                for (int j = 0; j < 4; ++j)
                    a[j] = _mm_add_epi16(a[j], _mm_load_si128(reinterpret_cast<const __m128i*>(row + N * j)));
            }
            for (int j = 0; j < 4; ++j) {
                const int k = i + N * j;
                _mm_store_si128(reinterpret_cast<__m128i*>(entry + k), a[j]);
                _mm_store_si128(reinterpret_cast<__m128i*>(dst + k), a[j]);
                const __m128i w = _mm_load_si128(reinterpret_cast<const __m128i*>(weights + k));
                const __m128i c = _mm_min_epi16(_mm_max_epi16(a[j], zero), qa);
                sums[j] = _mm_add_epi32(sums[j], _mm_madd_epi16(_mm_mullo_epi16(c, w), c));
            }
        }
        alignas(16) int32_t lanes[2 * N];
        for (int j = 0; j < 4; ++j) {
            _mm_store_si128(reinterpret_cast<__m128i*>(lanes + j * (N / 2)), sums[j]);
        }
        for (int32_t x : lanes) sum += x;
    }

    int finish(int16_t bias) const { return scale_output(sum, bias); }
};

template<int Removed, int Added>
void apply_sse2(int16_t* dst, const int16_t* src,
                const int16_t* const* rem, const int16_t* const* add) {
    for (int i = 0; i < HIDDEN_SIZE; i += 32) {
        for (int j = 0; j < 4; ++j) {
            const int k = i + 8 * j;
            __m128i a = _mm_load_si128(reinterpret_cast<const __m128i*>(src + k));
            for (int r = 0; r < Removed; ++r)
                a = _mm_sub_epi16(a, _mm_load_si128(reinterpret_cast<const __m128i*>(rem[r] + k)));
            for (int r = 0; r < Added; ++r)
                a = _mm_add_epi16(a, _mm_load_si128(reinterpret_cast<const __m128i*>(add[r] + k)));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + k), a);
        }
    }
}
#endif

#if defined(NEKOCHESS_ARM64)
struct NeonOutput {
    // Each signed lane in lo[j]/hi[j] combines 2 * HIDDEN_SIZE / 32 products across both halves.
    static_assert((2LL * HIDDEN_SIZE / 32) * QA * QA * 128 <= INT32_MAX);
    static_assert(HIDDEN_SIZE % 32 == 0);
    int32x4_t lo[4] = {}, hi[4] = {};

    template<class WeightT>
    static inline int16x8_t load_weights(const WeightT* ptr) {
        if constexpr (std::is_same_v<WeightT, int8_t>)
            return vmovl_s8(vld1_s8(ptr));
        else
            return vld1q_s16(ptr);
    }

    template<int Removed, bool Refresh = false, int Added = 1, class WeightT = int16_t>
    void half(const InputRows& input, const WeightT* weights) {
        for (int i = 0; i < HIDDEN_SIZE; i += 32) {
            for (int j = 0; j < 4; ++j) {
                const int k = i + 8 * j;
                int16x8_t a = vld1q_s16(input.src + k);
                if constexpr (Removed > 0) {
                    for (int r = 0; r < Removed; ++r)
                        a = vsubq_s16(a, vld1q_s16(input.remove[r] + k));
                    a = vaddq_s16(a, vld1q_s16(input.add + k));
                    if constexpr (Added >= 2) a = vaddq_s16(a, vld1q_s16(input.second_add + k));
                    if constexpr (Added == 3) a = vaddq_s16(a, vld1q_s16(input.third_add + k));
                    if constexpr (Refresh) vst1q_s16(input.finny + k, a);
                    vst1q_s16(input.dst + k, a);
                }
                const int16x8_t c = vminq_s16(vmaxq_s16(a, vdupq_n_s16(0)), vdupq_n_s16(QA));
                const int16x8_t prod = vmulq_s16(c, load_weights(weights + k));
                lo[j] = vmlal_s16(lo[j], vget_low_s16(prod), vget_low_s16(c));
                hi[j] = vmlal_high_s16(hi[j], prod, c);
            }
        }
    }

    template<class WeightT = int16_t>
    void refresh_and_half(int16_t* entry, int16_t* dst,
                          const int16_t* const* removed, int nr,
                          const int16_t* const* added, int na,
                          const WeightT* weights) {
        const int16x8_t zero = vdupq_n_s16(0), qa = vdupq_n_s16(QA);
        for (int i = 0; i < HIDDEN_SIZE; i += 32) {
            int16x8_t a[4];
            for (int j = 0; j < 4; ++j)
                a[j] = vld1q_s16(entry + i + 8 * j);
            for (int r = 0; r < nr; ++r) {
                const int16_t* row = removed[r] + i;
                for (int j = 0; j < 4; ++j)
                    a[j] = vsubq_s16(a[j], vld1q_s16(row + 8 * j));
            }
            for (int idx = 0; idx < na; ++idx) {
                const int16_t* row = added[idx] + i;
                for (int j = 0; j < 4; ++j)
                    a[j] = vaddq_s16(a[j], vld1q_s16(row + 8 * j));
            }
            for (int j = 0; j < 4; ++j) {
                const int k = i + 8 * j;
                vst1q_s16(entry + k, a[j]);
                vst1q_s16(dst + k, a[j]);
                const int16x8_t c = vminq_s16(vmaxq_s16(a[j], zero), qa);
                const int16x8_t prod = vmulq_s16(c, load_weights(weights + k));
                lo[j] = vmlal_s16(lo[j], vget_low_s16(prod), vget_low_s16(c));
                hi[j] = vmlal_high_s16(hi[j], prod, c);
            }
        }
    }

    int finish(int16_t bias) const {
        auto reduce = [](const int32x4_t* v) {
            return vaddlvq_s32(v[0]) + vaddlvq_s32(v[1]) + vaddlvq_s32(v[2]) + vaddlvq_s32(v[3]);
        };
        return scale_output(reduce(lo) + reduce(hi), bias);
    }
};

template<int Removed, int Added>
void apply_neon(int16_t* dst, const int16_t* src,
               const int16_t* const* rem, const int16_t* const* add) {
    // A quiet move, capture or castle is a single pass over the parent.
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t v = vld1q_s16(src + i);
        for (int r = 0; r < Removed; ++r) v = vsubq_s16(v, vld1q_s16(rem[r] + i));
        for (int a = 0; a < Added; ++a) v = vaddq_s16(v, vld1q_s16(add[a] + i));
        vst1q_s16(dst + i, v);
    }
}
#endif

template<int Removed, int Added>
void apply_rows(int16_t* dst, const int16_t* src,
                const int16_t* const* rem, const int16_t* const* add) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) return apply_avx2<Removed, Added>(dst, src, rem, add);
#endif
#if defined(NEKOCHESS_X86_64)
    return apply_sse2<Removed, Added>(dst, src, rem, add);
#elif defined(NEKOCHESS_ARM64)
    return apply_neon<Removed, Added>(dst, src, rem, add);
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int value = src[i];
        for (int r = 0; r < Removed; ++r) value -= rem[r][i];
        for (int a = 0; a < Added; ++a) value += add[a][i];
        dst[i] = static_cast<int16_t>(value);
    }
#endif
}

// Apply a Finny diff in register-sized tiles. Each old value is read once,
// and the stack receives the result without a separate read-back pass.
void refresh_values(int16_t* entry, int16_t* dst, const int16_t* const* removed, int nr,
                    const int16_t* const* added, int na) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) {
        refresh_values_avx2(entry, dst, removed, nr, added, na);
        return;
    }
#endif
    constexpr int TILE = 64;
    static_assert(HIDDEN_SIZE % TILE == 0);
    for (int i = 0; i < HIDDEN_SIZE; i += TILE) {
        alignas(64) int16_t v[TILE];
        std::memcpy(v, entry + i, sizeof(v));
        for (int r = 0; r < nr; ++r) {
            const int16_t* row = removed[r] + i;
            for (int j = 0; j < TILE; ++j) v[j] = static_cast<int16_t>(v[j] - row[j]);
        }
        for (int a = 0; a < na; ++a) {
            const int16_t* row = added[a] + i;
            for (int j = 0; j < TILE; ++j) v[j] = static_cast<int16_t>(v[j] + row[j]);
        }
        std::memcpy(entry + i, v, sizeof(v));
        std::memcpy(dst + i, v, sizeof(v));
    }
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
    return FEATURE_BASES.rows[perspective][k1][0] == FEATURE_BASES.rows[perspective][k2][0];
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

void FinnyTable::reset() {
    // Initialize a bucket from the active network only on its first visit.
    for (auto& side : entries)
        for (auto& mirror : side)
            for (auto& entry : mirror)
                entry.initialized = false;
}

DirtyPiece& State::push_lazy() {
    if (top + 1 >= MAX_PLY + 8) {
        std::cerr << "FATAL: NNUE accumulator stack overflow (top=" << top << ")\n";
        std::abort();
    }
    ++top;
    if (top >= CACHE_SIZE) {
        auto& evicted = stack[top - CACHE_SIZE];
        evicted.computed[WHITE] = evicted.computed[BLACK] = false;
    }
    stack[top].computed[WHITE] = false;
    stack[top].computed[BLACK] = false;
    return stack[top].dirty;
}

void State::pop() {
    if (top <= 0) {
        std::cerr << "FATAL: NNUE accumulator stack underflow\n";
        std::abort();
    }
    --top;
}

// Output=void only refreshes the accumulator (root setup or scalar path).
// Otherwise update this half of the output while the new rows are hot.
template<class Output, class WeightT = int16_t>
static void refresh(State& state, const Network& net, Color perspective, Square king_sq,
                    const Bitboard pieces_bb[PIECE_TYPE_NB], const Bitboard color_bb[COLOR_NB],
                    Output* output, const WeightT* weights) {
    Square rel_king = relative_square(perspective, king_sq);
    int mirror = file_of(rel_king) >= 4 ? 1 : 0;
    int bucket = KING_BUCKET[rel_king];
    FinnyEntry& entry = state.finny.entries[perspective][mirror][bucket];

    if (!entry.initialized) {
        std::memcpy(entry.values, net.feature_bias, sizeof(entry.values));
        std::memset(entry.by_piece, 0, sizeof(entry.by_piece));
        entry.initialized = true;
    }

    const int16_t* removed[SQUARE_NB];
    const int16_t* added[SQUARE_NB];
    int nr = 0, na = 0;
    for (int c = 0; c < COLOR_NB; ++c) {
        Color pc = static_cast<Color>(c);
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            const Piece piece = make_piece(pc, static_cast<PieceType>(pt));
            const Bitboard prev = entry.by_piece[piece];
            const Bitboard curr = pieces_bb[pt] & color_bb[c];
            if (prev == curr) continue;
            entry.by_piece[piece] = curr;
            Bitboard to_remove = prev & ~curr;
            Bitboard to_add    = curr & ~prev;
            // Each piece owns an aligned block of 64 rows. The file and
            // rank flips are XORs on the square bits within that block.
            const int base = feature_index(perspective, king_sq, piece, A1);
            while (to_remove) {
                Square sq = bitboard::pop_lsb(to_remove);
                removed[nr++] = net.feature_weights[base ^ sq];
            }
            while (to_add) {
                Square sq = bitboard::pop_lsb(to_add);
                added[na++] = net.feature_weights[base ^ sq];
            }
        }
    }

    int16_t* dst = state.values(state.top, perspective);
    state.stack[state.top].computed[perspective] = true;
    if (nr == 0 && na == 0) {
        std::memcpy(dst, entry.values, sizeof(entry.values));
        if constexpr (!std::is_void_v<Output>) output->template half<0>({dst}, weights);
        return;
    }
    if constexpr (!std::is_void_v<Output>) {
        // Three removals often arise when a cached king bucket is
        // revisited after two moves involving a capture or a recapture.
        if (nr == 3 && (na == 2 || na == 3)) {
            InputRows input{entry.values, dst};
            input.finny = entry.values;
            for (int r = 0; r < 3; ++r) input.remove[r] = removed[r];
            input.add = added[0];
            input.second_add = added[1];
            if (na == 3) {
                input.third_add = added[2];
                output->template half<3, true, 3>(input, weights);
            } else {
                output->template half<3, true, 2>(input, weights);
            }
            return;
        }
        // Common revisits differ by one move, one capture or two substitutions.
        // Combine the output calculation with both accumulator writes.
        if ((nr == 1 && na == 1) || (nr == 2 && (na == 1 || na == 2))) {
            InputRows input{entry.values, dst};
            input.finny = entry.values;
            input.remove[0] = removed[0];
            input.add = added[0];
            if (nr == 2) {
                input.remove[1] = removed[1];
                if (na == 2) {
                    input.second_add = added[1];
                    output->template half<2, true, 2>(input, weights);
                } else {
                    output->template half<2, true>(input, weights);
                }
            } else {
                output->template half<1, true>(input, weights);
            }
            return;
        }
    }
    if constexpr (!std::is_void_v<Output>) {
        output->refresh_and_half(entry.values, dst, removed, nr, added, na, weights);
    } else {
        refresh_values(entry.values, dst, removed, nr, added, na);
    }
}

void State::refresh_perspective(const Network& net, Color perspective, Square king_sq,
                                const Bitboard pieces_bb[PIECE_TYPE_NB],
                                const Bitboard color_bb[COLOR_NB]) {
    refresh<void, int16_t>(*this, net, perspective, king_sq, pieces_bb, color_bb, nullptr, nullptr);
}

bool State::try_propagate(const Network& net, Color perspective) {
    if (stack[top].computed[perspective]) return true;

    // Find nearest computed ancestor without a bucket/mirror change along the path
    int ancestor = top;
    while (ancestor > 0 && !stack[ancestor].computed[perspective]) {
        Square prev_k = stack[ancestor - 1].dirty.king_sq[perspective];
        Square this_k = stack[ancestor].dirty.king_sq[perspective];
        if (prev_k == SQ_NONE || this_k == SQ_NONE || !same_bucket_and_mirror(perspective, prev_k, this_k)) {
            return false;
        }
        --ancestor;
        if (top - ancestor > MAX_CHAIN) return false;
    }
    if (!stack[ancestor].computed[perspective]) return false;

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
        int16_t* dst = values(i, perspective);
        const int16_t* src = values(i - 1, perspective);
        assert(dp.add_count >= 1 && dp.add_count <= dp.rem_count && dp.rem_count <= 2);
        if (dp.rem_count == 1) apply_rows<1, 1>(dst, src, rem_w, add_w);
        else if (dp.add_count == 1) apply_rows<2, 1>(dst, src, rem_w, add_w);
        else apply_rows<2, 2>(dst, src, rem_w, add_w);
        stack[i].computed[perspective] = true;
    }
    return true;
}

void State::ensure_computed(const Network& net, Color perspective, const Board& pos) {
    if (!try_propagate(net, perspective))
        refresh_perspective(net, perspective, pos.king_square(perspective), pos.piece_bbs(), pos.color_bbs());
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
    // Adjacent root positions can reuse the exact same bucket diffs as
    // interior nodes. Never assume a caller-owned network is immutable.
    const uint64_t epoch = (&net == g_network.get() && g_eval_cache) ? g_eval_cache->epoch : 0;
    if (!epoch || epoch != finny_epoch) finny.reset();
    finny_epoch = epoch;
    stack[0].dirty = DirtyPiece{};
    stack[0].dirty.king_sq[WHITE] = pos.king_square(WHITE);
    stack[0].dirty.king_sq[BLACK] = pos.king_square(BLACK);
    refresh_perspective(net, WHITE, pos.king_square(WHITE), pos.piece_bbs(), pos.color_bbs());
    refresh_perspective(net, BLACK, pos.king_square(BLACK), pos.piece_bbs(), pos.color_bbs());
}

static bool write_network(std::ostream& out, const Network& net) {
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

bool save(const std::string& path, const Network& net) {
    std::ofstream out(path, std::ios::binary);
    return out && write_network(out, net) && out.flush();
}

static bool read_network(std::istream& in, std::streamsize file_size) {
    auto net = std::make_unique_for_overwrite<Network>();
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
    bool all_i8 = true;
    for (int b = 0; b < OUTPUT_BUCKETS && all_i8; ++b) {
        for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) {
            int16_t w = net->output_weights[b][i];
            if (w < -128 || w > 127) {
                all_i8 = false;
                break;
            }
            net->output_weights_i8[b][i] = static_cast<int8_t>(w);
        }
    }
    net->has_i8_output_weights = all_i8;
    g_eval_cache = std::make_unique<EvalCache>();
    g_network = std::move(net);
    return true;
}

bool load(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize file_size = in.tellg();
    in.seekg(0, std::ios::beg);

    return read_network(in, file_size);
}

void unload() {
    g_eval_cache.reset();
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
    return forward_materialized<Sse2Output>(stm_acc, ntm_acc, out_weights, out_bias);
#else
    return forward_scalar(stm_acc, ntm_acc, out_weights, out_bias);
#endif
}

#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
template<class WeightT = int16_t>
__attribute__((target("avx2")))
static int forward_materialized_avx2(const int16_t* stm, const int16_t* ntm, const WeightT* weights, int16_t bias) {
    return forward_materialized<Avx2Output, WeightT>(stm, ntm, weights, bias);
}
#endif

int forward_avx2(const int16_t stm_acc[HIDDEN_SIZE],
                 const int16_t ntm_acc[HIDDEN_SIZE],
                 const int16_t out_weights[2 * HIDDEN_SIZE],
                 int16_t out_bias) {
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) {
        return forward_materialized_avx2(stm_acc, ntm_acc, out_weights, out_bias);
    }
#endif
    return forward_sse2(stm_acc, ntm_acc, out_weights, out_bias);
}

static int forward(const Board& pos, const int16_t* stm_acc, const int16_t* ntm_acc) {
    const int bucket = output_bucket(bitboard::popcount(pos.occupied()));
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) {
        if (g_network->has_i8_output_weights) {
            return forward_materialized_avx2(stm_acc, ntm_acc,
                                             g_network->output_weights_i8[bucket],
                                             g_network->output_bias[bucket]);
        }
        return forward_materialized_avx2(stm_acc, ntm_acc,
                                         g_network->output_weights[bucket],
                                         g_network->output_bias[bucket]);
    }
#endif
#if defined(NEKOCHESS_X86_64)
    return forward_sse2(stm_acc, ntm_acc,
                        g_network->output_weights[bucket],
                        g_network->output_bias[bucket]);
#elif defined(NEKOCHESS_ARM64)
    if (g_network->has_i8_output_weights) {
        return forward_materialized<NeonOutput, int8_t>(stm_acc, ntm_acc,
                                 g_network->output_weights_i8[bucket],
                                 g_network->output_bias[bucket]);
    }
    return forward_materialized<NeonOutput>(stm_acc, ntm_acc,
                             g_network->output_weights[bucket],
                             g_network->output_bias[bucket]);
#else
    return forward_scalar(stm_acc, ntm_acc,
                          g_network->output_weights[bucket],
                          g_network->output_bias[bucket]);
#endif
}

// Non-search callers (e.g. UCI eval) don't need an entire stack or
// a copy of the game history for a single evaluation.
static int evaluate_detached(const Board& pos) {
    Accumulator acc;
    for (Color c : {WHITE, BLACK}) {
        State::recompute_full(*g_network, c, pos.king_square(c), pos.piece_bbs(),
                              pos.color_bbs(), acc.values[c]);
    }
    const Color stm = pos.side_to_move();
    return forward(pos, acc.values[stm], acc.values[~stm]);
}

template<class Output, class WeightT = int16_t>
static int forward_incremental(State& state, const Board& pos) {
    const Network& net = *g_network;
    const int bucket = output_bucket(bitboard::popcount(pos.occupied()));
    const Color stm = pos.side_to_move();
    const int p = state.top;
    auto& frame = state.stack[p];
    const auto& dp = frame.dirty;
    const WeightT* bucket_w;
    if constexpr (std::is_same_v<WeightT, int8_t>) bucket_w = net.output_weights_i8[bucket];
    else bucket_w = net.output_weights[bucket];
    Output output;
    for (Color side : {stm, ~stm}) {
        const WeightT* weights = bucket_w + (side == stm ? 0 : HIDDEN_SIZE);
        int16_t* dst = state.values(p, side);
        const Square k = dp.king_sq[side];
        if (!frame.computed[side] && p && dp.add_count == 1 && state.stack[p - 1].computed[side] &&
            same_bucket_and_mirror(side, k, state.stack[p - 1].dirty.king_sq[side])) {
            assert(dp.rem_count == 1 || dp.rem_count == 2);
            InputRows input{state.values(p - 1, side), dst};
            input.add = net.feature_weights[feature_index(side, k, dp.add_p[0], dp.add_sq[0])];
            input.remove[0] = net.feature_weights[feature_index(side, k, dp.rem_p[0], dp.rem_sq[0])];
            if (dp.rem_count == 2) {
                input.remove[1] = net.feature_weights[feature_index(side, k, dp.rem_p[1], dp.rem_sq[1])];
                output.template half<2>(input, weights);
            } else {
                output.template half<1>(input, weights);
            }
            frame.computed[side] = true;
        } else if (!frame.computed[side] && p >= 2 && dp.add_count == 1 && dp.rem_count == 2 &&
                   !state.stack[p - 1].computed[side] && state.stack[p - 2].computed[side] &&
                   state.stack[p - 1].dirty.add_count == 1 &&
                   state.stack[p - 1].dirty.add_sq[0] == dp.rem_sq[0] &&
                   same_bucket_and_mirror(side, k, state.stack[p - 2].dirty.king_sq[side])) {
            // Board records the victim first, even for en passant. Its row
            // cancels the previous addition. Keep the parent lazy on undo.
            const auto& before = state.stack[p - 1].dirty;
            assert(before.add_p[0] == dp.rem_p[0]);
            InputRows input{state.values(p - 2, side), dst};
            input.add = net.feature_weights[feature_index(side, k, dp.add_p[0], dp.add_sq[0])];
            input.remove[0] = net.feature_weights[feature_index(side, k, dp.rem_p[1], dp.rem_sq[1])];
            input.remove[1] = net.feature_weights[feature_index(side, k, before.rem_p[0], before.rem_sq[0])];
            if (before.rem_count == 2) {
                input.remove[2] = net.feature_weights[feature_index(side, k, before.rem_p[1], before.rem_sq[1])];
                output.template half<3>(input, weights);
            } else {
                output.template half<2>(input, weights);
            }
            frame.computed[side] = true;
        } else if (state.try_propagate(net, side)) {
            output.template half<0>({dst}, weights);
        } else {
            refresh(state, net, side, k, pos.piece_bbs(), pos.color_bbs(), &output, weights);
        }
    }
    return output.finish(net.output_bias[bucket]);
}

#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
__attribute__((target("avx2")))
static int forward_incremental_avx2(State& state, const Board& pos) {
    if (g_network->has_i8_output_weights) return forward_incremental<Avx2Output, int8_t>(state, pos);
    return forward_incremental<Avx2Output, int16_t>(state, pos);
}
#endif

int evaluate(const Board& pos) {
    assert(g_network != nullptr);
    State* st = const_cast<State*>(pos.nnue_state());
    if (!st) return evaluate_detached(pos);
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2()) return forward_incremental_avx2(*st, pos);
#endif
#if defined(NEKOCHESS_X86_64)
    return forward_incremental<Sse2Output>(*st, pos);
#elif defined(NEKOCHESS_ARM64)
    if (g_network->has_i8_output_weights) return forward_incremental<NeonOutput, int8_t>(*st, pos);
    return forward_incremental<NeonOutput, int16_t>(*st, pos);
#else
    st->ensure_computed(*g_network, WHITE, pos);
    st->ensure_computed(*g_network, BLACK, pos);
    const Color stm = pos.side_to_move();
    return forward(pos, st->values(st->top, stm), st->values(st->top, ~stm));
#endif
}

int evaluate_cached(const Board& pos) {
    const Key key = pos.hash();
    const Key tag = key & ~Key{0xffff};
    auto& slot = g_eval_cache->slots[key & (EvalCache::SIZE - 1)];
    const uint64_t data = slot.load(std::memory_order_relaxed);
    if (data && (data & ~Key{0xffff}) == tag) return static_cast<int16_t>(data);

    const int result = evaluate(pos);
    if (result >= INT16_MIN && result <= INT16_MAX) {
        slot.store(tag | static_cast<uint16_t>(result), std::memory_order_relaxed);
    }
    return result;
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
#if defined(NEKOCHESS_ARM64)
        if (sc != forward_materialized<NeonOutput>(stm_acc, ntm_acc, weights, 0)) return false;
#endif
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
#if defined(NEKOCHESS_HAS_RUNTIME_AVX2)
        if (cpu_has_avx2()) {
            alignas(64) int8_t w_i8[2 * HIDDEN_SIZE];
            for (int i = 0; i < 2 * HIDDEN_SIZE; ++i)
                w_i8[i] = static_cast<int8_t>(std::clamp<int>(net->output_weights[t % OUTPUT_BUCKETS][i], -128, 127));
            alignas(64) int16_t w_ref[2 * HIDDEN_SIZE];
            for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) w_ref[i] = w_i8[i];
            if (forward_scalar(stm_acc, ntm_acc, w_ref, net->output_bias[t % OUTPUT_BUCKETS]) !=
                forward_materialized_avx2(stm_acc, ntm_acc, w_i8, net->output_bias[t % OUTPUT_BUCKETS])) {
                std::cerr << "NNUE selftest FAIL: avx2 int8 output mismatch\n";
                return false;
            }
        }
#endif
#if defined(NEKOCHESS_ARM64)
        if (s2 != forward_materialized<NeonOutput>(stm_acc, ntm_acc, net->output_weights[t % OUTPUT_BUCKETS],
                                    net->output_bias[t % OUTPUT_BUCKETS])) return false;
#endif
        if (s2 != e2 || s2 != a2) {
            std::cerr << "NNUE selftest FAIL: random scalar=" << s2 << " sse2=" << e2 << " avx2=" << a2 << "\n";
            return false;
        }
    }

    // 2. Versioned format save/load round-trip + invalid-weight rejection
    struct NetGuard {
        std::unique_ptr<Network> saved;
        std::unique_ptr<EvalCache> cache = std::move(g_eval_cache);
        NetGuard() : saved(std::move(g_network)) {}
        ~NetGuard() { g_network = std::move(saved); g_eval_cache = std::move(cache); }
    } guard;

    auto state_ptr = std::make_unique<State>();
    State& state = *state_ptr;
    Board pos;
    // In memory, so neither a missing temporary directory nor a read-only
    // installation can silently bypass the format and validation checks.
    {
        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        if (!write_network(stream, *net) || !read_network(stream, stream.tellp()) ||
            std::memcmp(net->feature_weights, g_network->feature_weights, sizeof(net->feature_weights)) ||
            std::memcmp(net->feature_bias, g_network->feature_bias, sizeof(net->feature_bias)) ||
            std::memcmp(net->output_weights, g_network->output_weights, sizeof(net->output_weights)) ||
            std::memcmp(net->output_bias, g_network->output_bias, sizeof(net->output_bias))) {
            std::cerr << "NNUE selftest FAIL: versioned round trip\n";
            return false;
        }
        const Network* before = g_network.get();
        const EvalCache* old_cache = g_eval_cache.get();
        net->output_weights[0][0] = 129;
        stream.seekp(0);
        stream.seekg(0);
        if (!write_network(stream, *net) || read_network(stream, stream.tellp()) ||
            g_network.get() != before || g_eval_cache.get() != old_cache) {
            std::cerr << "NNUE selftest FAIL: invalid weight not rejected cleanly\n";
            return false;
        }
        // Reload different weights without changing the root or its king
        // bucket. Every previously accumulated lane must use the new net.
        state.reset(pos, *g_network);
        const int old_value = state.values(0, WHITE)[0];
        net->output_weights[0][0] = g_network->output_weights[0][0];
        ++net->feature_bias[0];
        stream.seekp(0);
        stream.seekg(0);
        if (!write_network(stream, *net) || !read_network(stream, stream.tellp())) return false;
        state.reset(pos, *g_network);
        if (state.values(0, WHITE)[0] != old_value + 1) {
            std::cerr << "NNUE selftest FAIL: stale root after network replacement\n";
            return false;
        }
        net.reset();
    }

    // 3. Lazy incremental updates + Finny king-bucket/mirror refreshes
    pos.attach_nnue(&state);

    auto verify_pos = [&](const char* label) -> bool {
        const int incremental = evaluate(pos);
        alignas(64) int16_t ref_w[HIDDEN_SIZE];
        alignas(64) int16_t ref_b[HIDDEN_SIZE];
        state.recompute_full(*g_network, WHITE, pos.king_square(WHITE), pos.piece_bbs(), pos.color_bbs(), ref_w);
        state.recompute_full(*g_network, BLACK, pos.king_square(BLACK), pos.piece_bbs(), pos.color_bbs(), ref_b);
        if (std::memcmp(ref_w, state.values(state.top, WHITE), sizeof(ref_w)) != 0 ||
            std::memcmp(ref_b, state.values(state.top, BLACK), sizeof(ref_b)) != 0) {
            std::cerr << "NNUE selftest FAIL: lazy incremental mismatch at " << label << "\n";
            return false;
        }
        const int bucket = output_bucket(bitboard::popcount(pos.occupied()));
        const bool white = pos.side_to_move() == WHITE;
        const int exact = forward_scalar(white ? ref_w : ref_b, white ? ref_b : ref_w,
                                         g_network->output_weights[bucket], g_network->output_bias[bucket]);
        if (incremental != exact || evaluate(pos) != exact || evaluate_detached(pos) != exact ||
            evaluate_cached(pos) != exact || evaluate_cached(pos) != exact) {
            std::cerr << "NNUE selftest FAIL: cached evaluation mismatch at " << label << "\n";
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

    // Skip evaluation of the first move. The second takes its only
    // addition. Verify both sides, then revisit the skipped position.
    struct Recapture { const char* fen; const char* first; const char* second; };
    constexpr Recapture recaptures[] = {
        {"7k/8/2p5/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", "c6d5"},
        {"7k/8/8/8/3p4/8/4P3/K7 w - - 0 1", "e2e4", "d4e3"},
        {"1br4k/P7/8/8/8/8/8/K7 w - - 0 1", "a7b8q", "c8b8"},
        {"7k/8/8/8/8/8/1p6/3R3K w - - 0 1", "d1c1", "b2c1n"},
        {"8/8/8/3k4/8/4Q3/8/K7 w - - 0 1", "e3e4", "d5e4"}
    };
    for (const auto& test : recaptures) {
        if (!pos.set_fen(test.fen)) return false;
        for (const char* text : {test.first, test.second}) {
            Move m = pos.uci_to_move(text);
            if (m == MOVE_NONE) return false;
            pos.make_move(m);
        }
        if (!verify_pos(test.second)) return false;
        pos.unmake_move();
        if (!verify_pos(test.first)) return false;
        pos.unmake_move();
        if (!verify_pos("recapture_unmake")) return false;
    }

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

    // Simulate evicted parent values. The first lookup replaces a single
    // feature in each Finny entry and the next one replaces two. Undo also
    // verifies that both the Finny and the stack destinations were written.
    pos.set_fen(STARTPOS_FEN);
    for (const char* text : {"g1f3", "g8f6", "b1c3"}) {
        auto& parent = state.stack[state.top];
        parent.computed[WHITE] = parent.computed[BLACK] = false;
        Move m = pos.uci_to_move(text);
        if (m == MOVE_NONE) return false;
        pos.make_move(m);
        if (state.top != 2 && !verify_pos("finny_diff")) return false;
    }
    while (state.top > 0) {
        pos.unmake_move();
        if (!verify_pos("finny_undo")) return false;
    }

    // Two rows removed and one added. Force a Finny revisit on a capture
    // and verify that a new position can subsequently reuse this bucket.
    pos.set_fen("7k/8/8/3p4/4P3/8/8/K7 w - - 0 1");
    state.stack[0].computed[WHITE] = state.stack[0].computed[BLACK] = false;
    pos.make_move(pos.uci_to_move("e4d5"));
    if (!verify_pos("finny_capture")) return false;
    pos.set_fen("7k/8/8/3P4/8/8/8/K7 b - - 0 1");
    if (!verify_pos("finny_same_placement")) return false;

    // Keep the root bucket but invalidate the path to force refreshes
    // with three removals and, respectively, three and two additions.
    for (auto line : {"g1f3 g8f6 b1c3", "e2e4 d7d5 b1c3 d5e4"}) {
        if (!pos.set_fen(STARTPOS_FEN)) return false;
        std::istringstream moves(line);
        std::string text;
        while (moves >> text) {
            auto& frame = state.stack[state.top];
            frame.computed[WHITE] = frame.computed[BLACK] = false;
            const Move m = pos.uci_to_move(text);
            if (m == MOVE_NONE) return false;
            pos.make_move(m);
        }
        if (!verify_pos("finny_three_removals")) return false;
    }

    // Exercise eviction and regeneration down to the last legal search ply.
    pos.set_fen(STARTPOS_FEN);
    const char* shuffle[] = { "g1f3", "g8f6", "f3g1", "f6g8" };
    for (int i = 0; i < MAX_PLY - 1; ++i) {
        pos.make_move(pos.uci_to_move(shuffle[i % 4]));
        if (i % 3 == 0 && !verify_pos("deep_push")) return false;
    }
    while (state.top > 0) {
        pos.unmake_move();
        if (!verify_pos("deep_pop")) return false;
    }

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
                    if (!verify_pos("rand_pop")) return false;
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
