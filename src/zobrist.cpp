#include "zobrist.h"

namespace nekochess::zobrist {

Key PSQ[PIECE_NB][SQUARE_NB];
Key CASTLE_ROOK_FILE[4][8];
Key EP_FILE[8];
Key HALFMOVE[101];
Key SIDE;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace

void init() {
    uint64_t seed = 0x5EEDBEEFCAFEBABEULL;
    for (int p = 0; p < PIECE_NB; ++p) {
        for (int sq = 0; sq < SQUARE_NB; ++sq) {
            PSQ[p][sq] = splitmix64(seed);
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int f = 0; f < 8; ++f) {
            CASTLE_ROOK_FILE[r][f] = splitmix64(seed);
        }
    }
    for (int f = 0; f < 8; ++f) {
        EP_FILE[f] = splitmix64(seed);
    }
    for (int h = 0; h <= 100; ++h) {
        HALFMOVE[h] = splitmix64(seed);
    }
    SIDE = splitmix64(seed);
}

} // namespace nekochess::zobrist
