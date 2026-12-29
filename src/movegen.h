#pragma once

#include "board.h"
#include "types.h"

#include <cstdint>

namespace nekochess::movegen {

struct MoveList {
    Move moves[256];
    int count = 0;

    void push(Move m) { moves[count++] = m; }
    void clear() { count = 0; }
    bool empty() const { return count == 0; }
    int size() const { return count; }
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
};

void generate_legal(const Board& pos, MoveList& list);
// Legal captures and promotions, or all evasions in check. The picker can
// carry the returned pin mask into the quiet stage of the same position.
Bitboard generate_noisy(const Board& pos, MoveList& list);
// The picker may retain a prefix of deferred captures in the same buffer.
void generate_quiets(const Board& pos, MoveList& list, int keep = 0);
void generate_quiets(const Board& pos, MoveList& list, int keep, Bitboard pinned);
// Only when no friendly blocker can uncover check. Returns direct
// checking quiets and all legal castles (the caller checks the rook).
void generate_check_candidates(const Board& pos, MoveList& list, int keep, Bitboard pinned,
                               const Bitboard (&direct)[PIECE_TYPE_NB]);
bool is_legal(const Board& pos, Move m);
bool has_legal_move(const Board& pos);
bool run_is_legal_selftest();

uint64_t perft(Board& pos, int depth);
uint64_t perft_divide(Board& pos, int depth);

} // namespace nekochess::movegen
