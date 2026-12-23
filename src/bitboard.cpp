#include "bitboard.h"

#include <cstdlib>
#include <vector>

namespace nekochess::bitboard {

Bitboard KNIGHT_ATTACKS[SQUARE_NB];
Bitboard KING_ATTACKS[SQUARE_NB];
Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];
Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];
Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];

#ifdef NEKOCHESS_USE_PEXT
PextEntry ROOK_TABLE[SQUARE_NB];
PextEntry BISHOP_TABLE[SQUARE_NB];

namespace {
// Exact table sizes: rook = 102400, bishop = 5248
Bitboard g_rook_attacks[102400];
Bitboard g_bishop_attacks[5248];
} // namespace
#endif

namespace {

Bitboard ray_attacks(Square sq, Bitboard occ, const int df[], const int dr[], int ndir) {
    Bitboard attacks = 0;
    int f0 = file_of(sq);
    int r0 = rank_of(sq);
    for (int d = 0; d < ndir; ++d) {
        int f = f0 + df[d];
        int r = r0 + dr[d];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            Bitboard b = sq_bb(make_square(f, r));
            attacks |= b;
            if (occ & b) break;
            f += df[d];
            r += dr[d];
        }
    }
    return attacks;
}

#ifdef NEKOCHESS_USE_PEXT
Bitboard rook_mask(Square sq) {
    Bitboard mask = 0;
    int f0 = file_of(sq);
    int r0 = rank_of(sq);
    for (int r = r0 + 1; r <= 6; ++r) mask |= sq_bb(make_square(f0, r));
    for (int r = r0 - 1; r >= 1; --r) mask |= sq_bb(make_square(f0, r));
    for (int f = f0 + 1; f <= 6; ++f) mask |= sq_bb(make_square(f, r0));
    for (int f = f0 - 1; f >= 1; --f) mask |= sq_bb(make_square(f, r0));
    return mask;
}

Bitboard bishop_mask(Square sq) {
    Bitboard mask = 0;
    int f0 = file_of(sq);
    int r0 = rank_of(sq);
    for (int f = f0 + 1, r = r0 + 1; f <= 6 && r <= 6; ++f, ++r) mask |= sq_bb(make_square(f, r));
    for (int f = f0 - 1, r = r0 + 1; f >= 1 && r <= 6; --f, ++r) mask |= sq_bb(make_square(f, r));
    for (int f = f0 + 1, r = r0 - 1; f <= 6 && r >= 1; ++f, --r) mask |= sq_bb(make_square(f, r));
    for (int f = f0 - 1, r = r0 - 1; f >= 1 && r >= 1; --f, --r) mask |= sq_bb(make_square(f, r));
    return mask;
}
#endif

constexpr int ROOK_DF[4]   = { 1, -1,  0,  0 };
constexpr int ROOK_DR[4]   = { 0,  0,  1, -1 };
constexpr int BISHOP_DF[4] = { 1, -1,  1, -1 };
constexpr int BISHOP_DR[4] = { 1,  1, -1, -1 };

} // namespace

#ifndef NEKOCHESS_USE_PEXT
Bitboard bishop_attacks_slow(Square sq, Bitboard occ) {
    return ray_attacks(sq, occ, BISHOP_DF, BISHOP_DR, 4);
}

Bitboard rook_attacks_slow(Square sq, Bitboard occ) {
    return ray_attacks(sq, occ, ROOK_DF, ROOK_DR, 4);
}
#endif

void init() {
    // Knights, kings, pawns
    for (int s = 0; s < SQUARE_NB; ++s) {
        Square sq = static_cast<Square>(s);
        Bitboard b = sq_bb(sq);
        int f = file_of(sq);
        int r = rank_of(sq);

        // Knight
        constexpr int kdf[8] = { -2, -2, -1, -1,  1,  1,  2,  2 };
        constexpr int kdr[8] = { -1,  1, -2,  2, -2,  2, -1,  1 };
        Bitboard kn = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + kdf[i], nr = r + kdr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                kn |= sq_bb(make_square(nf, nr));
        }
        KNIGHT_ATTACKS[s] = kn;

        // King
        Bitboard kg = 0;
        for (int df = -1; df <= 1; ++df) {
            for (int dr = -1; dr <= 1; ++dr) {
                if (df == 0 && dr == 0) continue;
                int nf = f + df, nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                    kg |= sq_bb(make_square(nf, nr));
            }
        }
        KING_ATTACKS[s] = kg;

        // Pawn attacks
        PAWN_ATTACKS[WHITE][s] = shift_ne(b) | shift_nw(b);
        PAWN_ATTACKS[BLACK][s] = shift_se(b) | shift_sw(b);
    }

    // BETWEEN_BB and LINE_BB
    for (int s1 = 0; s1 < SQUARE_NB; ++s1) {
        for (int s2 = 0; s2 < SQUARE_NB; ++s2) {
            BETWEEN_BB[s1][s2] = 0;
            LINE_BB[s1][s2] = 0;
            if (s1 == s2) continue;

            Square sq1 = static_cast<Square>(s1);
            Square sq2 = static_cast<Square>(s2);
            int f1 = file_of(sq1), r1 = rank_of(sq1);
            int f2 = file_of(sq2), r2 = rank_of(sq2);
            int df = f2 - f1;
            int dr = r2 - r1;

            bool ortho = (df == 0 || dr == 0);
            bool diag  = (std::abs(df) == std::abs(dr));
            if (!ortho && !diag) continue;

            int sf = (df == 0) ? 0 : (df > 0 ? 1 : -1);
            int sr = (dr == 0) ? 0 : (dr > 0 ? 1 : -1);

            // Strictly between
            Bitboard between = 0;
            for (int f = f1 + sf, r = r1 + sr; f != f2 || r != r2; f += sf, r += sr) {
                between |= sq_bb(make_square(f, r));
            }
            BETWEEN_BB[s1][s2] = between;

            // Full line
            Bitboard line = 0;
            for (int f = f1, r = r1; f >= 0 && f < 8 && r >= 0 && r < 8; f += sf, r += sr) {
                line |= sq_bb(make_square(f, r));
            }
            for (int f = f1 - sf, r = r1 - sr; f >= 0 && f < 8 && r >= 0 && r < 8; f -= sf, r -= sr) {
                line |= sq_bb(make_square(f, r));
            }
            LINE_BB[s1][s2] = line;
        }
    }

#ifdef NEKOCHESS_USE_PEXT
    size_t r_off = 0;
    size_t b_off = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        Square sq = static_cast<Square>(s);

        // Rook PEXT table
        Bitboard rmask = rook_mask(sq);
        ROOK_TABLE[s].mask = rmask;
        ROOK_TABLE[s].attacks = g_rook_attacks + r_off;
        Bitboard subset = 0;
        do {
            uint64_t idx = _pext_u64(subset, rmask);
            g_rook_attacks[r_off + idx] = ray_attacks(sq, subset, ROOK_DF, ROOK_DR, 4);
            subset = (subset - rmask) & rmask;
        } while (subset != 0);
        r_off += (1ULL << popcount(rmask));

        // Bishop PEXT table
        Bitboard bmask = bishop_mask(sq);
        BISHOP_TABLE[s].mask = bmask;
        BISHOP_TABLE[s].attacks = g_bishop_attacks + b_off;
        subset = 0;
        do {
            uint64_t idx = _pext_u64(subset, bmask);
            g_bishop_attacks[b_off + idx] = ray_attacks(sq, subset, BISHOP_DF, BISHOP_DR, 4);
            subset = (subset - bmask) & bmask;
        } while (subset != 0);
        b_off += (1ULL << popcount(bmask));
    }
#endif
}

} // namespace nekochess::bitboard
