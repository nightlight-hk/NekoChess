#include "time_manager.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nekochess {

void TimeManager::start(const SearchLimits& limits, Color stm, int game_ply,
                        int move_overhead_ms, bool ponder_enabled) {
    start_ns_.store(now_ns(), std::memory_order_release);
    pondering_.store(limits.ponder, std::memory_order_release);
    node_limit_ = limits.nodes;
    clock_mode_ = false;
    unlimited_ = true;
    soft_limit_ms_ = 0;
    hard_limit_ms_ = 0;
    bm_instability_ = 0.0;

    if (limits.infinite) {
        pondering_.store(false, std::memory_order_release);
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
        double opt = 1.0;
        double max_t = 1.0;

        if (limits.movestogo > 0) {
            int mtg = std::min(limits.movestogo, 50);
            double budget = static_cast<double>(rem)
                          + static_cast<double>(inc) * std::max(0, mtg - 1)
                          - static_cast<double>(move_overhead_ms) * std::min(mtg, 10);
            budget = std::max(1.0, budget);
            double ply_scale = std::clamp(0.88 + game_ply / 120.0, 0.88, 1.25);
            opt = std::min((budget / mtg) * ply_scale, static_cast<double>(rem) * 0.72);
            max_t = std::min(opt * std::min(1.4 + 0.12 * mtg, 4.5), static_cast<double>(rem) * 0.78);
        } else {
            // Continuous all-TC model spanning hyper-bullet to classical sudden-death/increment
            double inc_ratio = std::clamp(static_cast<double>(inc) / std::max(1.0, static_cast<double>(rem)), 0.0, 0.25);
            double horizon = 38.0 - 48.0 * inc_ratio;
            double ply_curve = 0.85 + 0.30 * std::exp(-std::pow((game_ply - 36.0) / 28.0, 2.0));
            double rem_sec = static_cast<double>(rem) / 1000.0;
            double total_budget = static_cast<double>(rem) + static_cast<double>(inc) * (horizon - 1.0) * 0.80;
            opt = (total_budget / horizon) * ply_curve;

            double max_frac_opt = (rem < 1500) ? 0.20 : 0.32;
            opt = std::min(opt, static_cast<double>(rem) * max_frac_opt);

            double max_mult = std::clamp(2.8 + 0.55 * std::log10(std::max(0.5, rem_sec)), 2.4, 4.2);
            double max_frac_hard = (rem < 1500) ? 0.45 : 0.65;
            max_t = std::min(opt * max_mult, static_cast<double>(rem) * max_frac_hard);

            if (ponder_enabled) {
                opt = std::min(opt * 1.20, max_t);
            }
        }

        soft_limit_ms_ = std::max<int64_t>(1, static_cast<int64_t>(opt));
        hard_limit_ms_ = std::max<int64_t>(soft_limit_ms_, static_cast<int64_t>(max_t));
        return;
    }
}

void TimeManager::on_ponderhit() {
    start_ns_.store(now_ns(), std::memory_order_release);
    pondering_.store(false, std::memory_order_release);
}

int64_t TimeManager::elapsed_ms() const {
    int64_t s = start_ns_.load(std::memory_order_acquire);
    int64_t dt_ns = now_ns() - s;
    return (dt_ns > 0) ? (dt_ns / 1000000LL) : 0;
}

int64_t TimeManager::remaining_hard_ms() const {
    if (pondering_.load(std::memory_order_acquire) || unlimited_) {
        return std::numeric_limits<int64_t>::max();
    }
    return hard_limit_ms_ - elapsed_ms();
}

bool TimeManager::should_stop_hard() const {
    if (pondering_.load(std::memory_order_acquire) || unlimited_) return false;
    return elapsed_ms() >= hard_limit_ms_;
}

bool TimeManager::should_stop_soft(int depth, bool best_move_changed, int stable_depths,
                                   int score_drop_iter, int score_drop_prev_search,
                                   double best_move_node_share) {
    if (pondering_.load(std::memory_order_acquire) || unlimited_) return false;
    if (!clock_mode_) return elapsed_ms() >= soft_limit_ms_;

    bm_instability_ = bm_instability_ * 0.5 + (best_move_changed ? 1.0 : 0.0);

    int64_t adjusted = soft_limit_ms_;
    if (depth >= 6) {
        double stability_factor = std::clamp(
            0.76 + 0.55 * bm_instability_ - (stable_depths >= 4 ? 0.06 : 0.0),
            0.72, 1.65);

        double drop = 0.65 * static_cast<double>(score_drop_iter)
                    + 0.35 * static_cast<double>(score_drop_prev_search);
        double eval_factor = std::clamp(1.0 + drop / 160.0, 0.78, 1.55);

        double node_factor = 1.0;
        if (depth >= 7 && best_move_node_share > 0.0) {
            node_factor = std::clamp((1.48 - best_move_node_share) * 1.30, 0.60, 1.45);
        }

        double scaled = static_cast<double>(soft_limit_ms_) * stability_factor * eval_factor * node_factor;
        adjusted = std::clamp<int64_t>(
            static_cast<int64_t>(scaled),
            std::max<int64_t>(1, soft_limit_ms_ / 3),
            hard_limit_ms_);
    }
    return elapsed_ms() >= adjusted;
}

} // namespace nekochess
