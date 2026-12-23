#pragma once

#include "types.h"

namespace nekochess::zobrist {

extern Key PSQ[PIECE_NB][SQUARE_NB];
extern Key CASTLE_ROOK_FILE[4][8];
extern Key EP_FILE[8];
extern Key HALFMOVE[101];
extern Key SIDE;

void init();

} // namespace nekochess::zobrist
