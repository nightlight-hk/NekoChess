#pragma once

#include "types.h"

#include <atomic>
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
    bool ponder = false;

    bool has_clock() const { return wtime >= 0 || btime >= 0; }
};

class TimeManager {
public:
    using Clock = std::chrono::steady_clock;

    void start(const SearchLimits& limits, Color stm, int game_ply, int move_overhead_ms, bool ponder_enabled);
    void on_ponderhit();
    void stop_pondering() { pondering_.store(false, std::memory_order_release); }
    bool is_pondering() const { return pondering_.load(std::memory_order_acquire); }

    int64_t elapsed_ms() const;
    int64_t wall_elapsed_ms() const { return (now_ns() - search_start_ns_) / 1000000; }
    bool timed() const { return !unlimited_; }

    bool should_stop_hard() const;
    bool should_stop_soft(int depth, bool best_move_changed, int stable_depths,
                          int score_drop_iter, int score_drop_prev_search,
                          double best_move_node_share = 0.0);

    int64_t remaining_hard_ms() const;
    bool is_clock_mode() const { return clock_mode_; }
    int64_t soft_limit_ms() const { return soft_limit_ms_; }
    int64_t hard_limit_ms() const { return hard_limit_ms_; }
    uint64_t node_limit() const { return node_limit_; }

private:
    friend struct SearchWorker;
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   Clock::now().time_since_epoch())
            .count();
    }

    int64_t search_start_ns_ = 0;
    std::atomic<int64_t> start_ns_{ 0 };
    std::atomic<bool> pondering_{ false };
    int64_t min_soft_ms_ = 0;
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
    uint64_t node_limit_ = 0;
    double bm_instability_ = 0.0;
    bool unlimited_ = true;
    bool clock_mode_ = false;
};

} // namespace nekochess
