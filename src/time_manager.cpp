#include "time_manager.h"

#include <algorithm>
#include <limits>

namespace nekochess {

void TimeManager::start(const SearchLimits& limits, Color stm, int move_overhead_ms) {
    start_time_ = Clock::now();
    node_limit_ = limits.nodes;
    clock_mode_ = false;
    unlimited_ = true;
    soft_limit_ms_ = 0;
    hard_limit_ms_ = 0;

    if (limits.infinite) {
        return;
    }

    if (limits.movetime >= 0) {
        unlimited_ = false;
        int64_t mt = std::max(1, limits.movetime - std::min(move_overhead_ms, std::max(0, limits.movetime - 1)));
        soft_limit_ms_ = mt;
        hard_limit_ms_ = mt;
        return;
    }

    int my_time = (stm == WHITE) ? limits.wtime : limits.btime;
    int my_inc  = (stm == WHITE) ? limits.winc  : limits.binc;

    if (my_time >= 0) {
        unlimited_ = false;
        clock_mode_ = true;
        int64_t rem = std::max<int64_t>(1, static_cast<int64_t>(my_time) - move_overhead_ms);
        int64_t inc = std::max<int64_t>(0, my_inc);

        // Bullet-optimized time allocation: ~remaining_time / 30 + 0.75 * inc
        int64_t base = (limits.movestogo > 0)
            ? (rem / (static_cast<int64_t>(limits.movestogo) + 1) + (inc * 3) / 4)
            : (rem / 30 + (inc * 3) / 4);

        soft_limit_ms_ = std::max<int64_t>(1, std::min(base, rem / 3));
        hard_limit_ms_ = std::max<int64_t>(soft_limit_ms_, std::min(base * 3, rem / 2));
        return;
    }
}

int64_t TimeManager::elapsed_ms() const {
    auto now = Clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();
}

int64_t TimeManager::remaining_hard_ms() const {
    if (unlimited_) return std::numeric_limits<int64_t>::max();
    return hard_limit_ms_ - elapsed_ms();
}

bool TimeManager::should_stop_hard() const {
    if (unlimited_) return false;
    return elapsed_ms() >= hard_limit_ms_;
}

bool TimeManager::should_stop_soft(int depth, bool best_move_changed, int stable_depths, int score_drop,
                                   double best_move_node_share) const {
    if (unlimited_) return false;
    if (!clock_mode_) return elapsed_ms() >= soft_limit_ms_;

    int64_t adjusted = soft_limit_ms_;
    if (depth >= 6) {
        if (best_move_changed || score_drop >= 30) {
            adjusted = std::min(hard_limit_ms_, (soft_limit_ms_ * 3) / 2);
        } else if (stable_depths >= 4) {
            adjusted = std::max<int64_t>(1, (soft_limit_ms_ * 3) / 4);
        }

        if (best_move_node_share > 0.0) {
            if (best_move_node_share >= 0.75 && !best_move_changed && score_drop < 20) {
                adjusted = std::max<int64_t>(1, (adjusted * 4) / 5);
            } else if (best_move_node_share < 0.35) {
                adjusted = std::min(hard_limit_ms_, (adjusted * 5) / 4);
            }
        }
    }
    return elapsed_ms() >= adjusted;
}

} // namespace nekochess
