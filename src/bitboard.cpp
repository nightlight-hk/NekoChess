#include "bitboard.h"

#include <cstdlib>
#include <iostream>

namespace nekochess::bitboard {

Bitboard KNIGHT_ATTACKS[SQUARE_NB];
Bitboard KING_ATTACKS[SQUARE_NB];
Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];
Bitboard SAFE_PUSH_FROM[SQUARE_NB];
SliderRays EMPTY_RAYS[SQUARE_NB];
Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];
Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];

SliderEntry ROOK_TABLE[SQUARE_NB];
SliderEntry BISHOP_TABLE[SQUARE_NB];

namespace {

// Exact flat table sizes: rook = 102400, bishop = 5248
Bitboard g_rook_attacks[102400];
Bitboard g_bishop_attacks[5248];

// Verified Fancy Magic Bitboard multipliers (generated offline via temp/gen_magics.cpp)
inline constexpr Bitboard ROOK_MAGICS[SQUARE_NB] = {
    0x1080004008801020ULL, 0x0840092002c03000ULL,
    0x1900200010400900ULL, 0x0880100008000480ULL,
    0x4200100420080200ULL, 0x8100020100080400ULL,
    0x0200040110886200ULL, 0x0200008040220411ULL,
    0x0404800084400220ULL, 0x0000401000402000ULL,
    0x0086001081220440ULL, 0x0408800800100280ULL,
    0x000a001201040820ULL, 0x8848800200840080ULL,
    0x4001000100040200ULL, 0x0442000102105084ULL,
    0x9080010020804100ULL, 0x0040404000201009ULL,
    0x0000808010002009ULL, 0x2200090021d00100ULL,
    0x0008008008040080ULL, 0x0004004002010040ULL,
    0x0011040008015042ULL, 0x00000a0001768104ULL,
    0x0000800080204009ULL, 0x2010004140002001ULL,
    0x9800200280100080ULL, 0x1000100080080080ULL,
    0x0442000a00049020ULL, 0x2100040080020080ULL,
    0x0800120400900148ULL, 0x0010040a00128541ULL,
    0x2800804000800030ULL, 0x1010002000400041ULL,
    0x4000200011004100ULL, 0x0610008410800800ULL,
    0x0400802402800800ULL, 0xc100020080800400ULL,
    0x0002000802000401ULL, 0x0182085882000401ULL,
    0x0220204000808000ULL, 0x2860100040024022ULL,
    0x0001002004110040ULL, 0x99101042000a0020ULL,
    0x0004080004008080ULL, 0x0010040002008080ULL,
    0x2012004881020004ULL, 0x8300842444820011ULL,
    0x0088403882010200ULL, 0x0820400080210100ULL,
    0x0110910040a00300ULL, 0x0801100280080480ULL,
    0x0242009008200600ULL, 0x1002000489500200ULL,
    0x0040800200010080ULL, 0x0091800041000080ULL,
    0x0000209300488001ULL, 0x04c1002414824001ULL,
    0x020020000b001041ULL, 0x7000100004200901ULL,
    0x8002002004100802ULL, 0x30010002084c0007ULL,
    0x0888221800813004ULL, 0x4000002840840112ULL
};

inline constexpr Bitboard BISHOP_MAGICS[SQUARE_NB] = {
    0xa010041108003100ULL, 0x006082020a002900ULL,
    0x6810010619200000ULL, 0x08281a0520000408ULL,
    0x0001104001000400ULL, 0x0018901008048400ULL,
    0x00040a0210245280ULL, 0x000200210808a402ULL,
    0x9140048410821200ULL, 0x0800091010820041ULL,
    0x20504804832202c0ULL, 0x0100091401081000ULL,
    0x8021011140000012ULL, 0x0810020804450400ULL,
    0x208b0542109008a2ULL, 0x0080084a08040204ULL,
    0x0040e2a80811244cULL, 0x2505022008008108ULL,
    0x0430220100420040ULL, 0x010a040420220040ULL,
    0x1105000290400000ULL, 0x0093001200822120ULL,
    0x4000a62048043004ULL, 0x280120048a015004ULL,
    0x006090002a020814ULL, 0x44042000240800d0ULL,
    0x01102800040a4400ULL, 0x1004080080220040ULL,
    0x0001001011004024ULL, 0x0010044000805040ULL,
    0x0914041200820100ULL, 0x0004821012821480ULL,
    0x0024040500c05021ULL, 0x0088611002080200ULL,
    0x0116080a00040020ULL, 0x4000020080080080ULL,
    0x2450450140840040ULL, 0x0000880201484100ULL,
    0x0222020404020092ULL, 0x8081110600002e00ULL,
    0x2842101105000801ULL, 0x1100809008001025ULL,
    0x00020202221c0400ULL, 0x0422014022009020ULL,
    0x0210046102100c00ULL, 0xc004008082029102ULL,
    0x00aa461801101200ULL, 0x0404080080201108ULL,
    0x020542108c205002ULL, 0x0410544804100100ULL,
    0x0040910841100000ULL, 0x0400200042021100ULL,
    0x00004204850400c0ULL, 0x0200100410a42102ULL,
    0x1040020801210102ULL, 0x0805040410420000ULL,
    0x2884804130100200ULL, 0x800c262201242000ULL,
    0x1058000194108800ULL, 0x0014221054420204ULL,
    0x0104000012a02200ULL, 0x0200881003300100ULL,
    0x0140400202840100ULL, 0x0402020801010201ULL
};

constexpr int ROOK_DF[4]   = { 1, -1,  0,  0 };
constexpr int ROOK_DR[4]   = { 0,  0,  1, -1 };
constexpr int BISHOP_DF[4] = { 1, -1,  1, -1 };
constexpr int BISHOP_DR[4] = { 1,  1, -1, -1 };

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

} // namespace

void init() {
    // Knights, kings, pawns
    for (int s = 0; s < SQUARE_NB; ++s) {
        Square sq = static_cast<Square>(s);
        Bitboard b = sq_bb(sq);
        int f = file_of(sq);
        int r = rank_of(sq);

        constexpr int kdf[8] = { -2, -2, -1, -1,  1,  1,  2,  2 };
        constexpr int kdr[8] = { -1,  1, -2,  2, -2,  2, -1,  1 };
        Bitboard kn = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + kdf[i], nr = r + kdr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                kn |= sq_bb(make_square(nf, nr));
        }
        KNIGHT_ATTACKS[s] = kn;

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
        EMPTY_RAYS[s] = {ray_attacks(sq, 0, BISHOP_DF, BISHOP_DR, 4),
                         ray_attacks(sq, 0, ROOK_DF, ROOK_DR, 4)};
        SAFE_PUSH_FROM[s] = ~((RANK_1_BB << (8 * r)) | EMPTY_RAYS[s].diagonal);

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

            Bitboard between = 0;
            for (int f = f1 + sf, r = r1 + sr; f != f2 || r != r2; f += sf, r += sr) {
                between |= sq_bb(make_square(f, r));
            }
            BETWEEN_BB[s1][s2] = between;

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

    // Slider tables (Fancy Magic Bitboards by default; optional PEXT when NEKOCHESS_USE_PEXT is defined)
    size_t r_off = 0;
    size_t b_off = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        Square sq = static_cast<Square>(s);

        // Rook
        Bitboard rmask = rook_mask(sq);
        unsigned rbits = static_cast<unsigned>(popcount(rmask));
        unsigned rshift = 64U - rbits;
        ROOK_TABLE[s].mask = rmask;
        ROOK_TABLE[s].magic = ROOK_MAGICS[s];
        ROOK_TABLE[s].shift = rshift;
        ROOK_TABLE[s].attacks = g_rook_attacks + r_off;
        Bitboard subset = 0;
        do {
#ifdef NEKOCHESS_USE_PEXT
            uint64_t idx = _pext_u64(subset, rmask);
#else
            uint64_t idx = (subset * ROOK_MAGICS[s]) >> rshift;
#endif
            g_rook_attacks[r_off + idx] = ray_attacks(sq, subset, ROOK_DF, ROOK_DR, 4);
            subset = (subset - rmask) & rmask;
        } while (subset != 0);
        r_off += (1ULL << rbits);

        // Bishop
        Bitboard bmask = bishop_mask(sq);
        unsigned bbits = static_cast<unsigned>(popcount(bmask));
        unsigned bshift = 64U - bbits;
        BISHOP_TABLE[s].mask = bmask;
        BISHOP_TABLE[s].magic = BISHOP_MAGICS[s];
        BISHOP_TABLE[s].shift = bshift;
        BISHOP_TABLE[s].attacks = g_bishop_attacks + b_off;
        subset = 0;
        do {
#ifdef NEKOCHESS_USE_PEXT
            uint64_t idx = _pext_u64(subset, bmask);
#else
            uint64_t idx = (subset * BISHOP_MAGICS[s]) >> bshift;
#endif
            g_bishop_attacks[b_off + idx] = ray_attacks(sq, subset, BISHOP_DF, BISHOP_DR, 4);
            subset = (subset - bmask) & bmask;
        } while (subset != 0);
        b_off += (1ULL << bbits);
    }
}

bool run_selftest() {
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    for (int i = 0; i < 10000; ++i) {
        Bitboard occ = next_u64();
        Square sq = static_cast<Square>(next_u64() & 63U);
        if (rook_attacks(sq, occ) != ray_attacks(sq, occ, ROOK_DF, ROOK_DR, 4)) {
            std::cerr << "FAIL: rook_attacks mismatch at sq=" << static_cast<int>(sq) << "\n";
            return false;
        }
        if (bishop_attacks(sq, occ) != ray_attacks(sq, occ, BISHOP_DF, BISHOP_DR, 4)) {
            std::cerr << "FAIL: bishop_attacks mismatch at sq=" << static_cast<int>(sq) << "\n";
            return false;
        }
    }
    return true;
}

} // namespace nekochess::bitboard
