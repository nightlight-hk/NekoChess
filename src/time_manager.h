#pragma once

#include "types.h"

#include <chrono>
#include <cstdint>

namespace nekochess {

struct SearchLimits {
    int movetime = -1;
    int wtime = -1;
    int btime = -1;
    int winc = 0;
    int binc = 0;
    int movestogo = 0;
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t soft_nodes = 0;
    int mate = 0;
    bool infinite = false;

    bool has_clock() const { return wtime >= 0 || btime >= 0; }
};

class TimeManager {
public:
    using Clock = std::chrono::steady_clock;

    void start(const SearchLimits& limits, Color stm, int move_overhead_ms);
    int64_t elapsed_ms() const;

    bool should_stop_hard() const;
    bool should_stop_soft(int depth, bool best_move_changed, int stable_depths, int score_drop,
                          double best_move_node_share = 0.0) const;

    int64_t remaining_hard_ms() const;
    bool is_clock_mode() const { return clock_mode_; }
    int64_t soft_limit_ms() const { return soft_limit_ms_; }
    int64_t hard_limit_ms() const { return hard_limit_ms_; }
    uint64_t node_limit() const { return node_limit_; }

private:
    Clock::time_point start_time_;
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
    uint64_t node_limit_ = 0;
    bool unlimited_ = true;
    bool clock_mode_ = false;
};

} // namespace nekochess
