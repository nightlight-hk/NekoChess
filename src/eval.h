#pragma once

#include "types.h"

namespace nekochess {
class Board;
}

namespace nekochess::eval {

constexpr int TEMPO_BONUS = 10;
constexpr int MAX_PHASE = 24;

extern int PSQ_MG[PIECE_NB][SQUARE_NB];
extern int PSQ_EG[PIECE_NB][SQUARE_NB];
extern int PIECE_PHASE[PIECE_TYPE_NB];
extern int PIECE_VALUE_MG[PIECE_TYPE_NB];
extern int PIECE_VALUE_EG[PIECE_TYPE_NB];

inline int psq_mg(Piece p, Square sq) {
    return PSQ_MG[p][sq];
}

inline int psq_eg(Piece p, Square sq) {
    return PSQ_EG[p][sq];
}

inline int piece_phase(PieceType pt) {
    return PIECE_PHASE[pt];
}

void init();
int evaluate(const Board& pos);
int evaluate_pesto(const Board& pos);

} // namespace nekochess::eval
