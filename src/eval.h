#pragma once

#include "types.h"

namespace nekochess {
class Board;
}

namespace nekochess::eval {

constexpr int TEMPO_BONUS = 10;
constexpr int MAX_PHASE = 24;

// Pack the two signed totals into one unsigned sum. No side can
// accumulate 32768 centipawns. Adding 32768 before extracting EG
// cancels the borrow from a negative MG without changing a positive MG.
constexpr uint32_t pack_psq(int mg, int eg) {
    return static_cast<uint32_t>(mg) + (static_cast<uint32_t>(eg) << 16);
}
constexpr int mg_of(uint32_t pair) { return static_cast<int16_t>(pair); }
constexpr int eg_of(uint32_t pair) { return static_cast<int16_t>((pair + 32768U) >> 16); }
static_assert(mg_of(pack_psq(-21, 31) + pack_psq(43, -59)) == 22);
static_assert(eg_of(pack_psq(-21, 31) - pack_psq(43, -59)) == 90);

extern uint32_t PSQ[PIECE_NB][SQUARE_NB];
extern int PIECE_PHASE[PIECE_TYPE_NB];
extern int PIECE_VALUE_MG[PIECE_TYPE_NB];
extern int PIECE_VALUE_EG[PIECE_TYPE_NB];

inline int psq_mg(Piece p, Square sq) {
    return mg_of(PSQ[p][sq]);
}

inline int psq_eg(Piece p, Square sq) {
    return eg_of(PSQ[p][sq]);
}

inline int piece_phase(PieceType pt) {
    return PIECE_PHASE[pt];
}

void init();
int evaluate(const Board& pos);
int evaluate_pesto(const Board& pos);

} // namespace nekochess::eval
