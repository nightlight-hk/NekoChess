#pragma once

#include "board.h"
#include "types.h"

#include <string>

namespace nekochess::syzygy {

// Initializes Fathom Syzygy tablebases from a directory path (or semicolon/colon-separated list).
// Returns true if at least 3-piece tablebases were loaded.
bool init(const std::string& path);

// Frees any loaded tablebase resources.
void free();

// Returns largest piece count available (0 if unloaded, else 3..7).
int max_pieces();

// Probes WDL during search. Only valid when castling_rights == 0 and halfmove_clock == 0.
// On success returns true and writes Fathom WDL code (TB_LOSS..TB_WIN) to out_wdl.
bool probe_wdl(const Board& pos, int& out_wdl);

// Probes DTZ at root. Respects halfmove_clock (50-move rule).
// On success returns true and writes exact legal Move and mapped search score.
bool probe_root_dtz(const Board& pos, Move& out_move, int& out_score);

// Raw Fathom WDL code constants mirrored without leaking tbprobe.h into headers.
constexpr int WDL_LOSS         = 0;
constexpr int WDL_BLESSED_LOSS = 1;
constexpr int WDL_DRAW         = 2;
constexpr int WDL_CURSED_WIN   = 3;
constexpr int WDL_WIN          = 4;

} // namespace nekochess::syzygy
