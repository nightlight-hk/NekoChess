#pragma once

#include "types.h"

#include <bit>
#include <cstdint>

#if defined(NEKOCHESS_ENABLE_PEXT) && defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define NEKOCHESS_USE_PEXT 1
#endif

namespace nekochess::bitboard {

constexpr Bitboard FILE_A_BB = 0x0101010101010101ULL;
constexpr Bitboard FILE_B_BB = FILE_A_BB << 1;
constexpr Bitboard FILE_G_BB = FILE_A_BB << 6;
constexpr Bitboard FILE_H_BB = FILE_A_BB << 7;

constexpr Bitboard RANK_1_BB = 0x00000000000000FFULL;
constexpr Bitboard RANK_2_BB = RANK_1_BB << 8;
constexpr Bitboard RANK_3_BB = RANK_1_BB << 16;
constexpr Bitboard RANK_4_BB = RANK_1_BB << 24;
constexpr Bitboard RANK_5_BB = RANK_1_BB << 32;
constexpr Bitboard RANK_6_BB = RANK_1_BB << 40;
constexpr Bitboard RANK_7_BB = RANK_1_BB << 48;
constexpr Bitboard RANK_8_BB = RANK_1_BB << 56;

constexpr Bitboard sq_bb(Square sq) {
    return 1ULL << static_cast<unsigned>(sq);
}

constexpr int popcount(Bitboard bb) {
    return std::popcount(bb);
}

constexpr Square lsb(Bitboard bb) {
    return static_cast<Square>(std::countr_zero(bb));
}

constexpr Square pop_lsb(Bitboard& bb) {
    Square sq = lsb(bb);
    bb &= bb - 1ULL;
    return sq;
}

constexpr bool more_than_one(Bitboard bb) {
    return (bb & (bb - 1ULL)) != 0;
}

inline Bitboard shift_north(Bitboard b) { return b << 8; }
inline Bitboard shift_south(Bitboard b) { return b >> 8; }
inline Bitboard shift_east(Bitboard b)  { return (b & ~FILE_H_BB) << 1; }
inline Bitboard shift_west(Bitboard b)  { return (b & ~FILE_A_BB) >> 1; }
inline Bitboard shift_ne(Bitboard b)    { return (b & ~FILE_H_BB) << 9; }
inline Bitboard shift_nw(Bitboard b)    { return (b & ~FILE_A_BB) << 7; }
inline Bitboard shift_se(Bitboard b)    { return (b & ~FILE_H_BB) >> 7; }
inline Bitboard shift_sw(Bitboard b)    { return (b & ~FILE_A_BB) >> 9; }

extern Bitboard KNIGHT_ATTACKS[SQUARE_NB];
extern Bitboard KING_ATTACKS[SQUARE_NB];
extern Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];
// A straight pawn push from outside the king's rank and diagonals
// cannot uncover an attack, even when the pawn is pinned on its file.
extern Bitboard SAFE_PUSH_FROM[SQUARE_NB];
struct SliderRays {
    Bitboard diagonal, straight;
};
extern SliderRays EMPTY_RAYS[SQUARE_NB];
extern Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];
extern Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];

struct SliderEntry {
    const Bitboard* attacks;
    Bitboard mask;
    Bitboard magic;
    unsigned shift;
};

extern SliderEntry ROOK_TABLE[SQUARE_NB];
extern SliderEntry BISHOP_TABLE[SQUARE_NB];

inline Bitboard bishop_attacks(Square sq, Bitboard occ) {
    const SliderEntry& e = BISHOP_TABLE[sq];
#ifdef NEKOCHESS_USE_PEXT
    return e.attacks[_pext_u64(occ, e.mask)];
#else
    return e.attacks[((occ & e.mask) * e.magic) >> e.shift];
#endif
}

inline Bitboard rook_attacks(Square sq, Bitboard occ) {
    const SliderEntry& e = ROOK_TABLE[sq];
#ifdef NEKOCHESS_USE_PEXT
    return e.attacks[_pext_u64(occ, e.mask)];
#else
    return e.attacks[((occ & e.mask) * e.magic) >> e.shift];
#endif
}

inline Bitboard queen_attacks(Square sq, Bitboard occ) {
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
}

inline Bitboard pawn_attacks(Color c, Square sq) {
    return PAWN_ATTACKS[c][sq];
}

inline Bitboard knight_attacks(Square sq) {
    return KNIGHT_ATTACKS[sq];
}

inline Bitboard king_attacks(Square sq) {
    return KING_ATTACKS[sq];
}

inline Bitboard between_bb(Square s1, Square s2) {
    return BETWEEN_BB[s1][s2];
}

inline Bitboard line_bb(Square s1, Square s2) {
    return LINE_BB[s1][s2];
}

void init();
bool run_selftest();

} // namespace nekochess::bitboard
