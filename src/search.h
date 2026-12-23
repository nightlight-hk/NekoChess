#pragma once

#include "board.h"
#include "book.h"
#include "time_manager.h"
#include "tt.h"
#include "types.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace nekochess {

struct SearchInfo {
    Move best_move = MOVE_NONE;
    int score = 0;
    int depth = 0;
    int seldepth = 0;
    uint64_t nodes = 0;
    int64_t elapsed_ms = 0;
    bool from_book = false;
};

class Searcher {
public:
    Searcher();
    ~Searcher();

    void set_hash_mb(size_t mb) { tt_.resize(mb); }
    void clear();
    void prepare_search() { external_stop_.store(false, std::memory_order_release); }
    void stop();

    void set_move_overhead(int ms) { move_overhead_ms_ = ms; }
    void set_own_book(bool enabled) { own_book_ = enabled; }
    bool load_book(const std::string& path) { return book_.load(path); }
    void clear_book() { book_.clear(); }
    const book::PolyglotBook& book() const { return book_; }

    SearchInfo search(Board& pos, const SearchLimits& limits, bool print_uci = true);

    // Static Exchange Evaluation: returns true if SEE(pos, m) >= threshold
    static bool see_ge(const Board& pos, Move m, int threshold);

    static void init_tables();

private:
    int alphabeta(Board& pos, int alpha, int beta, int depth, int ply, bool cutnode, bool allow_null, bool verifying = false);
    int qsearch(Board& pos, int alpha, int beta, int ply);
    void check_time();
    bool is_stopped() const { return internal_stop_ || external_stop_.load(std::memory_order_relaxed); }
    bool try_count_node();

    int score_move(const Board& pos, Move m, Move tt_move, int ply, Move prev_move) const;
    void update_quiet_history(Color stm, Move m, int bonus);
    void update_pv(int ply, Move m);
    void print_info(const Board& pos, int depth, int score, int bound_flag);

    TranspositionTable tt_;
    TimeManager time_mgr_;
    book::PolyglotBook book_;
    std::unique_ptr<nnue::State> nnue_state_;

    std::atomic<bool> external_stop_{ false };
    std::mutex stop_mtx_;
    std::condition_variable stop_cv_;
    bool internal_stop_ = false;
    uint64_t nodes_ = 0;
    int seldepth_ = 0;
    int nmp_min_ply_ = 0;
    int move_overhead_ms_ = 15;
    bool own_book_ = false;
    bool print_uci_ = true;

    // Heuristics
    Move killers_[MAX_PLY][2];
    Move countermoves_[COLOR_NB][SQUARE_NB][SQUARE_NB];
    int history_[COLOR_NB][SQUARE_NB][SQUARE_NB];
    Move move_stack_[MAX_PLY];

    // Triangular PV table
    Move pv_table_[MAX_PLY][MAX_PLY];
    int pv_length_[MAX_PLY];
};

} // namespace nekochess
