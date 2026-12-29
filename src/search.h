#pragma once

#include "board.h"
#include "book.h"
#include "movegen.h"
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

// Owned by a single UCI analysis job. Once dispatched, both threads
// access the reply only under uci::output_mutex.
struct AnalysisReply {
    std::string text;
    bool sent = false;
};

// Allocate only contexts we actually train. Each row describes quiet moves
// for one color. A pawn push can only end on five ranks (promotions are
// noisy), all other piece types including castling retain all 64 squares.
struct ContHistTable {
    static constexpr int WIDTH = 40 + 5 * SQUARE_NB;
    static constexpr int ROWS_PER_BLOCK = 16;
    static constexpr int SEGMENT = 32;
    static constexpr int PARTS = (WIDTH + SEGMENT - 1) / SEGMENT;
    static constexpr int PER_CHUNK = 32;
    struct Segment { int16_t values[SEGMENT]; };
    Segment zero_segment_{};
    struct Row {
        Segment* parts[PARTS];
        int16_t operator[](int col) const {
            return parts[col / SEGMENT]->values[col % SEGMENT];
        }
    };
    struct Block { Row rows[ROWS_PER_BLOCK]; };
    struct Chunk { Segment data[PER_CHUNK]; };
    static constexpr int MAX_ROWS = int(COLOR_NB) * PIECE_NB * SQUARE_NB;
    static_assert(MAX_ROWS % ROWS_PER_BLOCK == 0);

    static int column(Piece p, Square to) {
        constexpr int offsets[PIECE_NB] = {
            -16, 40, 104, 168, 232, 296, // white pawn pushes end on ranks 3..7
             -8, 40, 104, 168, 232, 296  // black pawn pushes end on ranks 2..6
        };
        return offsets[p] + to;
    }

    ContHistTable();
    const Row& row(Color stm, Piece prev, Square to) const;
    int16_t& writable(Color stm, Piece prev, Square to, int col);
    void clear();
    size_t allocated_bytes() const;

private:
    Row zero_;
    std::unique_ptr<Block> blocks_[MAX_ROWS / ROWS_PER_BLOCK];
    std::unique_ptr<Chunk> chunks_[(MAX_ROWS * PARTS + PER_CHUNK - 1) / PER_CHUNK];
    Row* rows_[COLOR_NB][PIECE_NB][SQUARE_NB]{};
    int used_ = 0;
    int segments_ = 0;
};

struct MoveScratch;
class Searcher;

struct SearchWorker {
    Searcher& owner_;
    int thread_id_ = 0;
    std::unique_ptr<nnue::State> nnue_state_;
    std::unique_ptr<ContHistTable> conthist_;

    // Per-thread heuristics
    Move killers_[MAX_PLY][2];
    // Every legal displacement lies on a queen ray or a knight jump.
    static constexpr unsigned GEOMETRIES = 1792;
    Move countermoves_[COLOR_NB][GEOMETRIES];
    int16_t history_[COLOR_NB][GEOMETRIES];
    int16_t caphist_[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB];
    static constexpr int CORR_SIZE = 16384;
    static constexpr int CORR_GRAIN = 256;
    static constexpr int CORR_MAX = 25600;
    struct alignas(64) CorrectionHistory {
        // Short searches train a small subset of the six tables. Map
        // untouched lines to row zero, which is permanently read only.
        static constexpr unsigned WIDTH = 32;
        static constexpr unsigned LINES = 6 * CORR_SIZE / WIDTH;
        static_assert(CORR_SIZE % WIDTH == 0 && LINES < 65536);
        struct alignas(64) Line { int16_t values[WIDTH]; };
        uint16_t indices[LINES]{};
        std::vector<Line> rows = std::vector<Line>(1);

        static unsigned pawn(Color side) { return side; }
        static unsigned nonpawn(Color side, Color pieces) {
            return 2U + 2U * side + pieces;
        }
        static unsigned index(unsigned table, Key key) {
            return table * CORR_SIZE + (static_cast<unsigned>(key) & (CORR_SIZE - 1));
        }
        int read(unsigned table, Key key) const {
            const unsigned i = index(table, key);
            return rows[indices[i / WIDTH]].values[i % WIDTH];
        }
        // Consume the reference before the next write can grow rows.
        int16_t& write(unsigned table, Key key);
        void clear();
    };
    // Configured helpers may never search (e.g. a go nodes data generator).
    std::unique_ptr<CorrectionHistory> correction_;
    Move move_stack_[MAX_PLY];
    Piece piece_stack_[MAX_PLY];
    int eval_stack_[MAX_PLY];

    // Triangular PV table
    Move pv_table_[MAX_PLY * (MAX_PLY + 1) / 2];
    Move* pv_row(int ply) {
        return pv_table_ + ply * (2 * MAX_PLY + 1 - ply) / 2;
    }
    int pv_length_[MAX_PLY];

    // Grow in small chunks on first use. Existing references remain stable
    // across recursion, and neither qsearch nor ProbCut needs a second list.
    static constexpr int CHUNK = 8;
    std::unique_ptr<MoveScratch[]> scratch_[(MAX_PLY + CHUNK - 1) / CHUNK];
    MoveScratch& moves_at(int ply);
    int score_noisy(const Board& pos, Move m) const;

    // Node accounting & search control
    uint64_t local_nodes_ = 0;
    uint64_t node_limit_ = UINT64_MAX;
    uint64_t next_poll_ = 0;
    uint64_t last_poll_nodes_ = 0;
    int64_t last_poll_ns_ = 0;
    alignas(64) std::atomic<uint64_t> published_nodes_{ 0 };
    int seldepth_ = 0;
    int nmp_min_ply_ = 0;
    int root_depth_ = 0;
    int tablebase_pieces_ = 0;
    bool internal_stop_ = false;

    // Last fully completed iteration snapshot (read by main thread only after helpers stop)
    int completed_depth_ = 0;
    int completed_seldepth_ = 0;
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
    int qsearch(Board& pos, int alpha, int beta, int ply, bool entered = false);
    void run_helper(Board& pos, int max_depth);

    void check_time();
    bool is_stopped() const;
    bool try_count_node();
    void publish_nodes() { published_nodes_.store(local_nodes_, std::memory_order_relaxed); }

    void update_quiet_history(Color stm, Move m, Piece p, int ply, int bonus);
    void update_capture_history(Piece attacker, Square to, PieceType victim, int bonus);
    const ContHistTable::Row& continuation(Color stm, int prev_ply) const;
    int get_quiet_history(Color stm, Move m, Piece p, int ply) const;
    size_t memory_bytes() const;
    int adjust_eval(const Board& pos, int raw_eval) const;
    void update_correction(const Board& pos, int depth, int best_score, int static_eval);
    void update_pv(int ply, Move m);
    void print_info(Board& pos, int depth, int score, int bound_flag, int active_threads,
                    const Move* override_pv = nullptr, int override_pv_len = -1,
                    AnalysisReply* analysis = nullptr) const;
};

class Searcher {
public:
    explicit Searcher(size_t hash_mb = 128);
    ~Searcher();

    void set_hash_mb(size_t mb) { tt_.resize(mb); }
    void set_threads(int n);
    int threads() const { return num_threads_; }
    void clear();
    void prepare_search() {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        external_stop_.store(false, std::memory_order_release);
        search_stop_.store(false, std::memory_order_release);
        root_prepared_ = false;
    }
    // False means search() can reply without dispatch or a blocking wait.
    // The position and limits must stay unchanged until search() finishes.
    bool prepare_search(const Board& pos, const SearchLimits& limits);
    void stop();
    void ponderhit();

    void set_move_overhead(int ms) { move_overhead_ms_ = ms; }
    void set_ponder(bool enabled) { ponder_enabled_ = enabled; }
    void set_syzygy_probe_depth(int d) { syzygy_probe_depth_ = (d < 1) ? 1 : d; }
    void set_own_book(bool enabled) { own_book_ = enabled; }
    bool load_book(const std::string& path) { return book_.load(path); }
    void clear_book() { book_.clear(); }
    const book::PolyglotBook& book() const { return book_; }

    SearchInfo search(Board& pos, const SearchLimits& limits, bool print_uci = true,
                      AnalysisReply* analysis = nullptr);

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
    static int timed_threads(int configured, unsigned cpus, int64_t hard_ms, int64_t bank_ms);
    uint64_t total_nodes(int active_threads) const;
    int select_worker(int active_threads) const;
    void helper_loop(int worker_idx, uint64_t initial_gen);
    void stop_pool();
    void wait_for_release(const SearchLimits& limits);
    void init_root(const Board& pos, const SearchLimits& limits);

    // Main thread only. Keep promotions distinct even on the same from/to.
    struct RootEffort {
        Move moves[256];
        uint64_t nodes[256];
        int count = 0;
        uint64_t& for_move(Move m);
    } effort_;

    TranspositionTable tt_;
    TimeManager time_mgr_;
    book::PolyglotBook book_;
    std::vector<std::unique_ptr<SearchWorker>> workers_;
    std::vector<std::thread> helper_threads_;
    int num_threads_ = 1;
    bool helpers_used_ = false;

    // Persistent helper thread pool coordination (never held simultaneously with stop_mtx_)
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    uint64_t pool_gen_ = 0;
    int active_helpers_ = 0;
    int pool_active_threads_ = 1; // immutable membership of the published job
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
    Key prev_root_ = 0;
    movegen::MoveList root_moves_;
    Move book_move_ = MOVE_NONE;
    bool forced_reply_ = false;
    bool try_dtz_ = false;
    bool root_prepared_ = false;
    bool ponder_enabled_ = false;
    bool own_book_ = false;
    bool print_uci_ = true;
};

} // namespace nekochess
