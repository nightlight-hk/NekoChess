#pragma once

#include "board.h"
#include "time_manager.h"

#include <atomic>

namespace nekochess {

// A nonzero length is a proof against *all* legal defenses. Failure to
// finish within the budget supplies no bound to the selective search.
struct MateProof {
    static constexpr int MAX_MOVES = 3;
    Move pv[2 * MAX_MOVES - 1]{};
    int length = 0;
    uint64_t nodes = 0;
};

MateProof prove_short_mate(const Board& root, int moves, int64_t budget_ms,
                           const TimeManager& timer, const std::atomic<bool>& stop);

} // namespace nekochess
