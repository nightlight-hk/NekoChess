#include "mate.h"
#include "movegen.h"

#include <algorithm>
#include <chrono>

namespace nekochess {
namespace {

struct ProofSearch {
    const TimeManager& timer;
    const std::atomic<bool>& stop;
    TimeManager::Clock::time_point deadline;
    uint64_t nodes = 0;
    bool aborted = false;

    // The attacker needs one winning continuation. The defender can
    // disprove it with one reply, or chooses the longest forced line.
    int solve(Board& pos, int ply, int limit, Move* line) {
        if ((nodes & 63) == 0 && (stop.load(std::memory_order_relaxed) ||
                TimeManager::Clock::now() >= deadline || timer.should_stop_hard())) {
            aborted = true;
            return 0;
        }
        const bool attack = (ply % 2 == 0);
        if (ply == limit) return pos.in_check() && !movegen::has_legal_move(pos) ? ply : 0;

        movegen::MoveList moves;
        movegen::generate_legal(pos, moves);
        if (moves.empty()) return !attack && pos.in_check() ? ply : 0;
        if (ply && (pos.halfmove_clock() >= 100 || pos.is_repetition(ply) ||
                    pos.is_insufficient_material())) return 0;

        int longest = 0;
        for (Move m : moves) {
            // Only the final attack must be a check. In particular, include
            // quiet threats, underpromotions and all non-capturing defenses.
            if (ply + 1 == limit && !pos.gives_check(m)) continue;
            Move child[2 * MateProof::MAX_MOVES - 1];
            ++nodes;
            pos.make_move(m);
            const int end = solve(pos, ply + 1, limit, child);
            pos.unmake_move();
            if (aborted || (!attack && !end)) return 0;
            if (end > longest) {
                longest = end;
                line[0] = m;
                std::copy_n(child, end - ply - 1, line + 1);
                if (attack) break;
            }
        }
        return longest;
    }
};

} // namespace

MateProof prove_short_mate(const Board& root, int moves, int64_t budget_ms,
                           const TimeManager& timer, const std::atomic<bool>& stop) {
    MateProof result;
    ProofSearch proof{timer, stop, TimeManager::Clock::now() + std::chrono::milliseconds(budget_ms)};
    Board pos = root;
    pos.attach_nnue(nullptr);
    pos.reserve_search_plies();
    for (int n = 1; n <= std::min(moves, MateProof::MAX_MOVES); ++n) {
        result.length = proof.solve(pos, 0, 2 * n - 1, result.pv);
        if (result.length || proof.aborted) break;
    }
    result.nodes = proof.nodes;
    return result;
}

} // namespace nekochess
