#include "time_manager.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nekochess {

void TimeManager::start(const SearchLimits& limits, Color stm, int game_ply,
                        int move_overhead_ms, bool ponder_enabled) {
    search_start_ns_ = now_ns();
    start_ns_.store(search_start_ns_, std::memory_order_release);
    pondering_.store(limits.ponder, std::memory_order_release);
    node_limit_ = limits.nodes;
    soft_limit_ms_ = hard_limit_ms_ = min_soft_ms_ = 0;
    bm_instability_ = 0;
    const int time = stm == WHITE ? limits.wtime : limits.btime;
    clock_mode_ = !limits.infinite && time >= 0;
    unlimited_ = !clock_mode_ && (limits.infinite || limits.movetime < 0);
    if (unlimited_) return;

    const int64_t overhead = std::max(0, move_overhead_ms);
    if (clock_mode_) {
        // This move can only spend time already on the clock. In particular,
        // a Fischer credit is not available until a move has been submitted.
        const double rem = std::max<int64_t>(0, time - overhead);
        if (rem == 0) return;
        const double inc = std::max(0, stm == WHITE ? limits.winc : limits.binc);
        const double cover = inc / (inc + 0.05 * rem);
        const double phase = (game_ply - 36.0) / 28.0;
        const double ply_scale = 0.86 + 0.28 * std::exp(-phase * phase);
        double opt, hard;
        double floor_fraction = 1.0 / 3.0 + 0.43 * cover;

        if (limits.movestogo == 1) {
            opt = 0.95 * rem;
            hard = rem;
            floor_fraction = 0.95;
        } else if (limits.movestogo > 1) {
            // Include exactly the credits before this time control. Reserve
            // future overhead once, with a cap for short clocks/long stages.
            const double moves = limits.movestogo;
            const double pool = rem + (moves - 1) * inc;
            const double reserve = std::min(0.50 * pool, overhead * (moves - 1));
            const double share = (pool - reserve) / moves;
            const double cap = 0.30 + 0.60 / moves;
            opt = std::min(share * ply_scale, rem * (cap + (0.92 - cap) * cover));
            const double hard_cap = 0.52 + 0.44 / moves;
            hard = std::min(opt * std::min(1.40 + 0.12 * moves, 4.5),
                            rem * (hard_cap + (0.98 - hard_cap) * cover));
        } else {
            // Continuous from sudden death to increment-dominated clocks.
            // Low reserves progressively tighten both bank drawdown and the
            // maximum fraction at risk. A large increment relaxes both.
            const double horizon = 38.0 - 10.0 * cover;
            const double pressure = (1.0 - cover) * 2000.0 / (rem + 2000.0);
            const double bank = rem * (1.0 - 0.55 * pressure) / horizon;
            const double credit = inc - std::min<double>(overhead, 0.25 * inc);
            const double spend = credit * (1.0 - 1.0 / horizon) * (0.80 + 0.10 * cover);
            const double opt_cap = 0.18 + 0.12 * rem / (rem + 4000.0);
            opt = std::min((bank + spend) * ply_scale, rem * (opt_cap + (0.92 - opt_cap) * cover));
            const double hard_cap = 0.04 + 0.40 * rem / (rem + 18000.0);
            const double multiplier = 2.5 + 1.6 * rem / (rem + 15000.0);
            hard = std::min(opt * multiplier, rem * (hard_cap + (0.98 - hard_cap) * cover));
        }

        // An increment can make the target almost the entire bank. Leave
        // extra room for a scheduler stall or a delayed GUI when both are
        // small. Fade this margin as the increment overtakes the bank.
        // The final move before a time control already has its own policy.
        if (limits.movestogo != 1) {
            const double reserve = std::min(4.0 * overhead, 100.0);
            const double funds = rem + inc;
            const double cushion = 4.0 * reserve * reserve;
            // On e.g. 1+0.01, spending the entire increment while the
            // clock is down to 40 ms leaves it exposed on every turn.
            // Trade a few short searches for rebuilding the bank.
            const double rebuild = rem * cushion / (funds * funds + cushion);
            const double jitter = std::min(reserve, std::max(rebuild, 0.75 * rem * rem / funds));
            hard = std::min(hard, rem - jitter);
        }
        hard_limit_ms_ = static_cast<int64_t>(std::clamp(hard, 1.0, rem));
        // Time odds affect the soft target only. Do not take extra risks
        // with the hard deadline based on a missing or unusual enemy clock.
        const int their_time = stm == WHITE ? limits.btime : limits.wtime;
        const int their_inc = std::max(0, stm == WHITE ? limits.binc : limits.winc);
        if (their_time >= 0 && limits.movestogo != 1) {
            const double ratio = (time + 30.0 * inc + 1.0) / (their_time + 30.0 * their_inc + 1.0);
            opt *= 1.0 + std::clamp(0.03 * std::log(ratio), -0.06, 0.06) * (1.0 - cover);
        }
        if (ponder_enabled && limits.movestogo != 1) opt *= 1.0 + 0.10 * (1.0 - cover);
        soft_limit_ms_ = std::clamp<int64_t>(static_cast<int64_t>(opt), 1, hard_limit_ms_);
        min_soft_ms_ = std::max<int64_t>(1, static_cast<int64_t>(soft_limit_ms_ * floor_fraction));
    }

    if (limits.movetime >= 0) {
        // At 5..20 ms the scheduler and output path can take more than
        // 10% of a move. Leave 2, 3 and 4 ms at 5, 10 and 20 ms unless
        // the GUI requests less overhead. Keep the ordinary curve at 100+.
        const int64_t mt = limits.movetime;
        const int64_t cushion = std::min((mt * 3 + 9) / 10,
            static_cast<int64_t>(std::round(std::sqrt(static_cast<double>(mt)))));
        const int64_t cap = mt - std::min(overhead, std::max(cushion, (mt + 9) / 10));
        if (!clock_mode_) {
            min_soft_ms_ = soft_limit_ms_ = hard_limit_ms_ = cap;
        } else {
            hard_limit_ms_ = std::min(hard_limit_ms_, cap);
            soft_limit_ms_ = std::min(soft_limit_ms_, cap);
            min_soft_ms_ = std::min(min_soft_ms_, cap);
        }
    }
}

void TimeManager::on_ponderhit() {
    // Serialized with start and stop by Searcher. Publish the charging
    // origin before any worker sees that the clock is running.
    if (!is_pondering()) return;
    start_ns_.store(now_ns(), std::memory_order_release);
    pondering_.store(false, std::memory_order_release);
}

int64_t TimeManager::elapsed_ms() const {
    const int64_t start = start_ns_.load(std::memory_order_acquire);
    return std::max<int64_t>(0, now_ns() - start) / 1000000;
}

int64_t TimeManager::remaining_hard_ms() const {
    if (unlimited_ || is_pondering()) return std::numeric_limits<int64_t>::max();
    return hard_limit_ms_ - elapsed_ms();
}

bool TimeManager::should_stop_hard() const {
    return remaining_hard_ms() <= 0;
}

bool TimeManager::should_stop_soft(int depth, bool best_move_changed, int stable_depths,
                                   int score_drop_iter, int score_drop_prev_search,
                                   double best_move_node_share) {
    if (unlimited_) return false;
    // Only the main worker mutates stability, including while pondering.
    // The hit resets charged time but keeps accumulated search evidence.
    bm_instability_ = bm_instability_ * 0.5 + (best_move_changed ? 1.0 : 0.0);
    if (is_pondering()) return false;
    if (!clock_mode_ || depth < 6) return elapsed_ms() >= soft_limit_ms_;

    const double stability = std::clamp(
        0.76 + 0.55 * bm_instability_ - (stable_depths >= 4 ? 0.06 : 0.0), 0.72, 1.65);
    const double drop = 0.65 * score_drop_iter + 0.35 * score_drop_prev_search;
    const double evaluation = std::clamp(1.0 + drop / 160.0, 0.78, 1.55);
    const double effort = depth >= 7 && best_move_node_share > 0.0
        ? std::clamp((1.48 - best_move_node_share) * 1.30, 0.60, 1.45) : 1.0;
    const int64_t adjusted = static_cast<int64_t>(soft_limit_ms_ * stability * evaluation * effort);
    return elapsed_ms() >= std::clamp(adjusted, min_soft_ms_, hard_limit_ms_);
}

} // namespace nekochess
