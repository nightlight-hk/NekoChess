#pragma once

#include "types.h"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace nekochess {
class Board;
}

namespace nekochess::nnue {

// Architecture: (768x10 -> 2048)x2 -> 1x8
constexpr int INPUT_SIZE     = 768;
constexpr int KING_BUCKETS   = 10;
constexpr int HIDDEN_SIZE    = 2048;
constexpr int OUTPUT_BUCKETS = 8;
constexpr int QA             = 255;
constexpr int QB             = 64;
constexpr int EVAL_SCALE     = 400;

constexpr uint32_t FORMAT_VERSION = 1;

struct FileHeader {
    char magic[4]; // {'N', 'E', 'K', 'O'}
    uint32_t version;
    uint32_t input_size;
    uint32_t king_buckets;
    uint32_t hidden_size;
    uint32_t output_buckets;
    int32_t qa;
    int32_t qb;
    int32_t eval_scale;
    uint32_t reserved;
};

// 10 horizontally mirrored king input buckets (relative to side's own perspective, A1=0..H8=63)
// Files e-h mirror onto a-d.
inline constexpr int KING_BUCKET[SQUARE_NB] = {
    0, 1, 2, 3, 3, 2, 1, 0, // rank 1
    4, 4, 5, 5, 5, 5, 4, 4, // rank 2
    6, 6, 7, 7, 7, 7, 6, 6, // rank 3
    8, 8, 8, 8, 8, 8, 8, 8, // rank 4
    8, 8, 8, 8, 8, 8, 8, 8, // rank 5
    9, 9, 9, 9, 9, 9, 9, 9, // rank 6
    9, 9, 9, 9, 9, 9, 9, 9, // rank 7
    9, 9, 9, 9, 9, 9, 9, 9, // rank 8
};

struct Network {
    // [KING_BUCKETS * INPUT_SIZE][HIDDEN_SIZE]
    alignas(64) int16_t feature_weights[KING_BUCKETS * INPUT_SIZE][HIDDEN_SIZE];
    alignas(64) int16_t feature_bias[HIDDEN_SIZE];
    // [OUTPUT_BUCKETS][2 * HIDDEN_SIZE] (STM perspective first, NTM second)
    // Clamped so |weight| <= 128 for overflow-safe SCReLU int16 multiplication.
    alignas(64) int16_t output_weights[OUTPUT_BUCKETS][2 * HIDDEN_SIZE];
    // Compact L1-resident copy populated when all weights fit in signed int8 [-128, 127].
    alignas(64) int8_t output_weights_i8[OUTPUT_BUCKETS][2 * HIDDEN_SIZE];
    int16_t output_bias[OUTPUT_BUCKETS];
    bool has_i8_output_weights = false;
};

struct DirtyPiece {
    uint8_t rem_count = 0;
    uint8_t add_count = 0;
    Piece rem_p[2] = { NO_PIECE, NO_PIECE };
    Piece add_p[2] = { NO_PIECE, NO_PIECE };
    Square rem_sq[2] = { SQ_NONE, SQ_NONE };
    Square add_sq[2] = { SQ_NONE, SQ_NONE };
    Square king_sq[COLOR_NB] = { SQ_NONE, SQ_NONE };
};

struct alignas(64) Accumulator {
    int16_t values[COLOR_NB][HIDDEN_SIZE];
};

struct AccumulatorFrame {
    bool computed[COLOR_NB] = { false, false };
    DirtyPiece dirty;
};

struct FinnyEntry {
    alignas(64) int16_t values[HIDDEN_SIZE];
    // The 12 colored masks fit in the same two cache lines as the old
    // type/color masks and validity flag. Refresh writes only changed masks.
    Bitboard by_piece[PIECE_NB] = {};
    bool initialized = false;
};
static_assert(sizeof(FinnyEntry) == HIDDEN_SIZE * sizeof(int16_t) + 128);

struct FinnyTable {
    FinnyEntry entries[COLOR_NB][2][KING_BUCKETS]; // [perspective][mirror][bucket]
    void reset();
};

struct State {
    // Retain all move deltas. Only the recent values need to be resident.
    // On unwinding past an eviction, ensure_computed rebuilds from Finny.
    static constexpr int CACHE_SIZE = 16;
    static constexpr int MAX_CHAIN = 4;
    static_assert(CACHE_SIZE > MAX_CHAIN);
    AccumulatorFrame stack[MAX_PLY + 8];
    int top = 0;
    uint64_t finny_epoch = 0;
    Accumulator cache[CACHE_SIZE];
    FinnyTable finny;

    int16_t* values(int ply, Color side) { return cache[ply % CACHE_SIZE].values[side]; }
    void reset(const Board& pos, const Network& net);
    // Caller fills the king squares, counts and all counted elements.
    DirtyPiece& push_lazy();
    void pop();
    bool try_propagate(const Network& net, Color perspective);
    void ensure_computed(const Network& net, Color perspective, const Board& pos);
    void refresh_perspective(const Network& net, Color perspective, Square king_sq,
                             const Bitboard pieces_bb[PIECE_TYPE_NB],
                             const Bitboard color_bb[COLOR_NB]);
    static void recompute_full(const Network& net, Color perspective, Square king_sq,
                        const Bitboard pieces_bb[PIECE_TYPE_NB],
                        const Bitboard color_bb[COLOR_NB],
                        int16_t out[HIDDEN_SIZE]);
};

// Each piece starts at a multiple of 64 rows. The six low bits
// encode the file/rank reflections. A single lookup and XOR map
// a square, including king moves within the same mirrored bucket.
struct FeatureBases {
    uint16_t rows[COLOR_NB][SQUARE_NB][PIECE_NB]{};

    constexpr FeatureBases() {
        for (Color side : {WHITE, BLACK}) {
            for (int king = 0; king < SQUARE_NB; ++king) {
                Square rel = relative_square(side, static_cast<Square>(king));
                int flip = (side == BLACK ? 56 : 0) ^ (file_of(rel) >= 4 ? 7 : 0);
                for (int i = 0; i < PIECE_NB; ++i) {
                    Piece pc = static_cast<Piece>(i);
                    int piece = type_of(pc) + (color_of(pc) == side ? 0 : 6);
                    rows[side][king][i] = KING_BUCKET[rel] * INPUT_SIZE + 64 * piece + flip;
                }
            }
        }
    }
};
static_assert(KING_BUCKETS * INPUT_SIZE <= 65536);
inline constexpr FeatureBases FEATURE_BASES{};

inline int feature_index(Color perspective, Square king_sq, Piece p, Square sq) {
    return FEATURE_BASES.rows[perspective][king_sq][p] ^ sq;
}

inline int output_bucket(int piece_count) {
    int b = (piece_count - 2) / 4;
    if (b < 0) return 0;
    if (b >= OUTPUT_BUCKETS) return OUTPUT_BUCKETS - 1;
    return b;
}

bool load(const std::string& path);
bool save(const std::string& path, const Network& net);
void unload();
bool is_loaded();
const Network* current_network();
const char* active_simd_backend();

int evaluate(const Board& pos);
int evaluate_cached(const Board& pos);
int forward_scalar(const int16_t stm_acc[HIDDEN_SIZE],
                   const int16_t ntm_acc[HIDDEN_SIZE],
                   const int16_t out_weights[2 * HIDDEN_SIZE],
                   int16_t out_bias);
int forward_sse2(const int16_t stm_acc[HIDDEN_SIZE],
                 const int16_t ntm_acc[HIDDEN_SIZE],
                 const int16_t out_weights[2 * HIDDEN_SIZE],
                 int16_t out_bias);
int forward_avx2(const int16_t stm_acc[HIDDEN_SIZE],
                 const int16_t ntm_acc[HIDDEN_SIZE],
                 const int16_t out_weights[2 * HIDDEN_SIZE],
                 int16_t out_bias);

// Runs unit tests on SIMD SCReLU overflow safety, versioned format, and lazy/Finny equivalence.
bool run_selftest();

} // namespace nekochess::nnue
