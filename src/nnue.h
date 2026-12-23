#pragma once

#include "types.h"

#include <cstdint>
#include <string>

namespace nekochess {
class Board;
}

namespace nekochess::nnue {

// Architecture from PLAN.md: (768x10 -> 1024)x2 -> 1x8
constexpr int INPUT_SIZE     = 768;
constexpr int KING_BUCKETS   = 10;
constexpr int HIDDEN_SIZE    = 1024;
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
    int16_t output_bias[OUTPUT_BUCKETS];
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
    bool computed[COLOR_NB] = { false, false };
    DirtyPiece dirty;
};

struct FinnyEntry {
    alignas(64) int16_t values[HIDDEN_SIZE];
    Bitboard pieces_bb[PIECE_TYPE_NB] = {};
    Bitboard color_bb[COLOR_NB] = {};
    bool initialized = false;
};

struct FinnyTable {
    FinnyEntry entries[COLOR_NB][2][KING_BUCKETS]; // [perspective][mirror][bucket]
    void reset(const Network& net);
};

struct State {
    Accumulator stack[MAX_PLY + 8];
    int top = 0;
    FinnyTable finny;

    void reset(const Board& pos, const Network& net);
    void push_lazy(const DirtyPiece& dp);
    void pop();
    void ensure_computed(const Network& net, Color perspective, const Board& pos);
    void refresh_perspective(const Network& net, Color perspective, Square king_sq,
                             const Bitboard pieces_bb[PIECE_TYPE_NB],
                             const Bitboard color_bb[COLOR_NB]);
    void recompute_full(const Network& net, Color perspective, Square king_sq,
                        const Bitboard pieces_bb[PIECE_TYPE_NB],
                        const Bitboard color_bb[COLOR_NB],
                        int16_t out[HIDDEN_SIZE]);
};

inline int feature_index(Color perspective, Square king_sq, Piece p, Square sq) {
    Square rel_king = relative_square(perspective, king_sq);
    bool mirror = file_of(rel_king) >= 4;
    int bucket = KING_BUCKET[rel_king];
    Square rel_sq = relative_square(perspective, sq);
    if (mirror) rel_sq = flip_file(rel_sq);
    int rel_color = (color_of(p) == perspective) ? 0 : 1;
    int pt = static_cast<int>(type_of(p));
    return bucket * INPUT_SIZE + rel_color * 384 + pt * 64 + static_cast<int>(rel_sq);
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
