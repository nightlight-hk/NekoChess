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
#include <thread>
#include <vector>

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

struct ContHistTable {
    int16_t table[PIECE_NB][SQUARE_NB][PIECE_NB][SQUARE_NB];
};

class Searcher;

struct SearchWorker {
    Searcher& owner_;
    int thread_id_ = 0;
    std::unique_ptr<nnue::State> nnue_state_;
    std::unique_ptr<ContHistTable> conthist_;

    // Per-thread heuristics
    Move killers_[MAX_PLY][2];
    Move countermoves_[COLOR_NB][SQUARE_NB][SQUARE_NB];
    int history_[COLOR_NB][SQUARE_NB][SQUARE_NB];
    int16_t caphist_[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB];
    static constexpr int CORR_SIZE = 16384;
    static constexpr int CORR_GRAIN = 256;
    static constexpr int CORR_MAX = 25600;
    int16_t pawn_corr_[COLOR_NB][CORR_SIZE];
    int16_t nonpawn_corr_[COLOR_NB][COLOR_NB][CORR_SIZE];
    Move move_stack_[MAX_PLY];
    Piece piece_stack_[MAX_PLY];
    int eval_stack_[MAX_PLY];

    // Triangular PV table
    Move pv_table_[MAX_PLY][MAX_PLY];
    int pv_length_[MAX_PLY];

    // Root-effort tracking (nodes searched per root move in current iteration)
    uint64_t root_move_nodes_[SQUARE_NB][SQUARE_NB];

    // Node accounting & search control
    uint64_t local_nodes_ = 0;
    uint64_t poll_mask_ = 2047ULL;
    std::atomic<uint64_t> published_nodes_{ 0 };
    int seldepth_ = 0;
    int nmp_min_ply_ = 0;
    int root_depth_ = 0;
    bool internal_stop_ = false;

    // Last fully completed iteration snapshot (read by main thread only after helpers stop)
    int completed_depth_ = 0;
    int completed_score_ = 0;
    Move completed_best_move_ = MOVE_NONE;
    Move completed_pv_[MAX_PLY];
    int completed_pv_len_ = 0;

    SearchWorker(Searcher& owner, int thread_id);
    ~SearchWorker();

    void clear_heuristics();
    void reset_for_search();

    int alphabeta(Board& pos, int alpha, int beta, int depth, int ply,
                  bool cutnode, bool allow_null, bool verifying = false,
                  Move excluded_move = MOVE_NONE);
    int qsearch(Board& pos, int alpha, int beta, int ply);
    void run_helper(Board pos, int max_depth);

    void check_time();
    bool is_stopped() const;
    bool try_count_node();
    void publish_nodes() { published_nodes_.store(local_nodes_, std::memory_order_relaxed); }

    void update_quiet_history(Color stm, Move m, Piece p, int ply, int bonus);
    void update_capture_history(Piece attacker, Square to, PieceType victim, int bonus);
    int get_quiet_history(Color stm, Move m, Piece p, int ply) const;
    int adjust_eval(const Board& pos, int raw_eval) const;
    void update_correction(const Board& pos, int depth, int best_score, int static_eval);
    void update_pv(int ply, Move m);
    void print_info(const Board& pos, int depth, int score, int bound_flag, int active_threads,
                    const Move* override_pv = nullptr, int override_pv_len = -1) const;
};

class Searcher {
public:
    Searcher();
    ~Searcher();

    void set_hash_mb(size_t mb) { tt_.resize(mb); }
    void set_threads(int n);
    int threads() const { return num_threads_; }
    void clear();
    void prepare_search() {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        external_stop_.store(false, std::memory_order_release);
        search_stop_.store(false, std::memory_order_release);
        time_prepared_ = false;
    }
    void prepare_search(const Board& pos, const SearchLimits& limits);
    void stop();
    void ponderhit();

    void set_move_overhead(int ms) { move_overhead_ms_ = ms; }
    void set_ponder(bool enabled) { ponder_enabled_ = enabled; }
    void set_syzygy_probe_depth(int d) { syzygy_probe_depth_ = (d < 1) ? 1 : d; }
    void set_own_book(bool enabled) { own_book_ = enabled; }
    bool load_book(const std::string& path) { return book_.load(path); }
    void clear_book() { book_.clear(); }
    const book::PolyglotBook& book() const { return book_; }

    SearchInfo search(Board& pos, const SearchLimits& limits, bool print_uci = true);

    // Static Exchange Evaluation: returns true if SEE(pos, m) >= threshold
    static bool see_ge(const Board& pos, Move m, int threshold);

    static void init_tables();

private:
    friend struct SearchWorker;

    int alphabeta(Board& pos, int alpha, int beta, int depth, int ply,
                  bool cutnode, bool allow_null, bool verifying = false,
                  Move excluded_move = MOVE_NONE);
    int qsearch(Board& pos, int alpha, int beta, int ply);
    bool is_helper_stopped() const {
        return search_stop_.load(std::memory_order_relaxed) ||
               external_stop_.load(std::memory_order_relaxed);
    }
    uint64_t total_nodes(int active_threads) const;
    void helper_loop(int worker_idx, uint64_t initial_gen);
    void stop_pool();

    TranspositionTable tt_;
    TimeManager time_mgr_;
    book::PolyglotBook book_;
    std::vector<std::unique_ptr<SearchWorker>> workers_;
    std::vector<std::thread> helper_threads_;
    int num_threads_ = 1;

    // Persistent helper thread pool coordination (never held simultaneously with stop_mtx_)
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    uint64_t pool_gen_ = 0;
    int active_helpers_ = 0;
    bool pool_shutdown_ = false;
    Board pool_root_pos_;
    int pool_max_depth_ = 0;

    std::atomic<bool> external_stop_{ false };
    std::atomic<bool> search_stop_{ false };
    std::atomic<uint64_t> tb_hits_{ 0 };
    std::mutex stop_mtx_;
    std::condition_variable stop_cv_;
    int move_overhead_ms_ = 20;
    int syzygy_probe_depth_ = 1;
    int prev_search_score_ = SCORE_NONE;
    bool time_prepared_ = false;
    bool ponder_enabled_ = false;
    bool own_book_ = false;
    bool print_uci_ = true;
};

} // namespace nekochess
