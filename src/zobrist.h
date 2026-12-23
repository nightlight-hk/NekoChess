#pragma once

#include "types.h"

namespace nekochess::zobrist {

extern Key PSQ[PIECE_NB][SQUARE_NB];
extern Key CASTLING[16];
extern Key EP_FILE[8];
extern Key SIDE;

void init();

} // namespace nekochess::zobrist
