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
void generate_noisy(const Board& pos, MoveList& list);  // Legal captures + promotions (all evasions if in check)
void generate_quiets(const Board& pos, MoveList& list); // Legal non-captures, non-promotions (incl. castling)
bool is_legal(const Board& pos, Move m);
bool has_legal_move(const Board& pos);
bool run_is_legal_selftest();

uint64_t perft(Board& pos, int depth);
uint64_t perft_divide(Board& pos, int depth);

} // namespace nekochess::movegen
