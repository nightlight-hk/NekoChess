#include "search.h"
#include "eval.h"
#include "movegen.h"
#include "mate.h"
#include "nnue.h"
#include "syzygy.h"
#include "uci.h"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <concepts>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <thread>

namespace nekochess {

struct MoveScratch {
    movegen::MoveList list;
    int scores[256];
    // Quiets grow from the front, captures from the back. During ProbCut
    // (before any main moves have been searched) used as a permutation.
    Move tried[256];
};

namespace {

constexpr int SEE_VALUES[PIECE_TYPE_NB + 1] = {
    100,   // PAWN
    325,   // KNIGHT
    335,   // BISHOP
    500,   // ROOK
    975,   // QUEEN
    20000, // KING
    0      // PT_NONE
};

// SEE is expressed in material units. A victim's material value is a
// poor upper bound for a capture's effect on the Phase 2 network.
inline bool delta_prunable(const Board& pos, Move m, int gap) {
    if (is_promotion(m)) return false;
#ifndef NEKOCHESS_LEGACY_NNUE_DELTA
    if (nnue::is_loaded()) return false;
#endif
    const PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
    return SEE_VALUES[victim] + 200 < gap;
}

#ifndef NEKOCHESS_DISABLE_CHECK_SEE
// For an ordinary capture followed by a recapture, the destination
// stays occupied by the defender. Both origin squares become empty.
// This also tests discovered checks and king recaptures without a make.
bool can_recapture(const Board& pos, Move m) {
    assert(!is_castle(m) && !is_enpassant(m) && !is_promotion(m));
    const Color us = pos.side_to_move();
    const Square target = to_sq(m);
    const Square king = pos.king_square(~us);
    const Bitboard occ = (pos.occupied() ^ bitboard::sq_bb(from_sq(m))) | bitboard::sq_bb(target);
    Bitboard replies = pos.attackers_to(target, occ) & pos.pieces(~us);
    while (replies) {
        const Square from = bitboard::pop_lsb(replies);
        if (!pos.is_square_attacked(from == king ? target : king, us,
                                    occ ^ bitboard::sq_bb(from))) return true;
    }
    return false;
}
#endif

constexpr int MVV_VALUES[PIECE_TYPE_NB + 1] = {
    100, 320, 330, 500, 900, 20000, 0
};

int g_lmr_table[64][64];

constexpr int HISTORY_MAX = 16384;

struct MoveGeometry {
    uint16_t slots[SQUARE_NB * SQUARE_NB]{};
    unsigned size = 0;

    constexpr MoveGeometry() {
        for (int i = 0; i < SQUARE_NB * SQUARE_NB; ++i) {
            const Move m = static_cast<Move>(i);
            const int dx = file_of(to_sq(m)) - file_of(from_sq(m));
            const int dy = rank_of(to_sq(m)) - rank_of(from_sq(m));
            if (dx == 0 && dy == 0) continue;
            if (dx == 0 || dy == 0 || dx * dx == dy * dy || dx * dx + dy * dy == 5)
                slots[i] = static_cast<uint16_t>(size++);
        }
    }
};
constexpr MoveGeometry geometry{};
static_assert(geometry.size == SearchWorker::GEOMETRIES);
constexpr unsigned geometry_index(Move m) {
    return geometry.slots[m & 0xfffU];
}

inline void update_i16_gravity(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    int v = static_cast<int>(entry);
    v += clamped - (v * std::abs(clamped)) / HISTORY_MAX;
    entry = static_cast<int16_t>(std::clamp(v, -HISTORY_MAX, HISTORY_MAX));
}

inline int history_bonus(int depth) {
    return std::min(150 * depth - 100, 1500);
}

Bitboard least_valuable_attacker(const Board& pos, Bitboard attackers, Color side, PieceType& out_pt) {
    attackers &= pos.pieces(side);
    if (!attackers) return 0;
    for (int pt = PAWN; pt <= KING; ++pt) {
        Bitboard subset = attackers & pos.pieces(static_cast<PieceType>(pt));
        if (subset) {
            out_pt = static_cast<PieceType>(pt);
            return subset & (0ULL - subset);
        }
    }
    out_pt = PT_NONE;
    return 0;
}

void pick_next(movegen::MoveList& list, int* scores, int idx) {
    if (idx + 1 >= list.count) return; // Singleton lists need no scores.
    int best_idx = idx;
    int best_score = scores[idx];
    for (int i = idx + 1; i < list.count; ++i) {
        if (scores[i] > best_score) {
            best_score = scores[i];
            best_idx = i;
        }
    }
    if (best_idx != idx) {
        std::swap(list.moves[idx], list.moves[best_idx]);
        std::swap(scores[idx], scores[best_idx]);
    }
}

// Compose one complete record. Frequent short searches can emit
// many iterations, and flushing is still required after each one.
struct InfoLine {
    std::string text;

    InfoLine& operator<<(std::string_view value) {
        text.append(value);
        return *this;
    }

    template<std::integral Integer>
    InfoLine& operator<<(Integer value) {
        char buf[32]; // at most 20 digits and a sign for UCI integers
        auto end = std::to_chars(buf, buf + sizeof(buf), value);
        text.append(buf, end.ptr);
        return *this;
    }
};

template<class Output>
void format_score(int score, Output& os) {
    if (score >= SCORE_MATE_IN_MAX_PLY) {
        int plies = SCORE_MATE - score;
        int moves = (plies + 1) / 2;
        os << "score mate " << moves;
    } else if (score <= SCORE_MATED_IN_MAX_PLY) {
        int plies = SCORE_MATE + score;
        int moves = (plies + 1) / 2;
        os << "score mate -" << moves;
    } else {
        os << "score cp " << score;
    }
}

enum PickStage : int {
    STAGE_TT = 0,
    STAGE_GEN_NOISY,
    STAGE_GOOD_NOISY,
    STAGE_KILLER1,
    STAGE_KILLER2,
    STAGE_COUNTERMOVE,
    STAGE_GEN_QUIETS,
    STAGE_QUIETS,
    STAGE_BAD_NOISY,
    STAGE_EVASIONS_GEN,
    STAGE_EVASIONS,
    STAGE_DONE
};

// Direct destinations and sole blockers of our sliders, for quiet moves.
// Castling moves two pieces and must use the full occupancy test.
struct QuietChecks {
    Bitboard direct[PIECE_TYPE_NB];
    Bitboard blockers = 0;
    Square king = SQ_NONE;

    void init(const Board& pos) {
        const Color us = pos.side_to_move();
        king = pos.king_square(~us);
        const Bitboard occ = pos.occupied();
        const Bitboard diagonal = bitboard::bishop_attacks(king, occ);
        const Bitboard straight = bitboard::rook_attacks(king, occ);
        direct[PAWN] = bitboard::pawn_attacks(~us, king);
        direct[KNIGHT] = bitboard::knight_attacks(king);
        direct[BISHOP] = diagonal;
        direct[ROOK] = straight;
        direct[QUEEN] = diagonal | straight;
        direct[KING] = 0;

        blockers = pos.slider_blockers(king, us, us);
    }

    bool gives(const Board& pos, Move m) const {
        assert(king != SQ_NONE);
        if (is_castle(m)) return pos.gives_check(m);
        const Square from = from_sq(m);
        const Bitboard to = bitboard::sq_bb(to_sq(m));
        const bool check = (direct[type_of(pos.piece_on(from))] & to) ||
                           ((blockers & bitboard::sq_bb(from)) && !(bitboard::line_bb(king, from) & to));
        assert(check == pos.gives_check(m));
        return check;
    }
};

struct MovePicker {
    const Board& pos;
    Move tt_move;
    Move k1;
    Move k2;
    Move cm;
    const SearchWorker& worker;
    int ply;
    bool in_check;
    bool have_noisy;
    Bitboard pinned;
    PickStage stage;
    movegen::MoveList& list;
    int* scores;
    int idx = 0;

    QuietChecks checks;
    bool filtered = false;
    int bad_count = 0;
    int bad_idx = 0;

    MovePicker(const Board& p, Move tt, Move killer1, Move killer2, Move counter,
               const SearchWorker& w, int pl, bool chk, MoveScratch& scratch, bool prepared, Bitboard pins)
        : pos(p), tt_move(tt), k1(killer1), k2(killer2), cm(counter),
          worker(w), ply(pl), in_check(chk), have_noisy(prepared), pinned(pins),
          stage(STAGE_TT), list(scratch.list), scores(scratch.scores) {}

    bool is_special_quiet(Move m) const {
        return m == tt_move || m == k1 || m == k2 || m == cm;
    }

    // The low byte breaks ties in favor of the first remaining
    // slot. Tracking the current slot (not the original move index)
    // preserves selection order after swaps. Three 16-bit history
    // terms, each bounded by 16384, fit easily after scaling.
    static_assert(3LL * HISTORY_MAX * 256 + 255 <= INT32_MAX);
    static int quiet_key(int score, int index) {
        return score * 256 + (255 - index);
    }

    void pick_quiet() {
        // A pure maximum over contiguous ints can be vectorized.
        // Only the key moved back into the remaining range needs repair.
        int best = scores[idx];
        for (int i = idx + 1; i < list.count; ++i) best = std::max(best, scores[i]);
        const int at = 255 - (best & 255);
#ifndef NDEBUG
        int first = idx;
        for (int i = idx; i < list.count; ++i) {
            assert((scores[i] & 255) == 255 - i);
            if (scores[i] - (255 - i) > scores[first] - (255 - first)) first = i;
        }
        assert(at == first);
#endif
        if (at != idx) {
            std::swap(list.moves[idx], list.moves[at]);
            scores[at] = scores[idx] + idx - at;
        }
    }

    void score_quiets(int start) {
        const Color stm = pos.side_to_move();
        const auto& prev = worker.continuation(stm, ply - 1);
        const auto& prev2 = worker.continuation(stm, ply - 2);
        for (int i = start; i < list.count; ++i) {
            const Move m = list.moves[i];
            const Square from = from_sq(m);
            const Square to = to_sq(m);
            const int col = ContHistTable::column(pos.piece_on(from), to);
            scores[i] = quiet_key(worker.history_[stm][geometry_index(m)] + prev[col] + prev2[col], i);
        }
    }

    bool gives_check(Move m) const {
        return stage == STAGE_QUIETS ? checks.gives(pos, m) : pos.gives_check(m);
    }

    // When every remaining non-checking quiet is prunable, avoid selecting
    // it only to skip it. Keep normal selection order for multiple checks
    // (including ties), so this cannot reorder the search.
    void filter_quiets() {
        filtered = true;
        Move only = MOVE_NONE;
        for (int i = idx; i < list.count; ++i) {
            const Move m = list.moves[i];
            if (is_special_quiet(m) || !checks.gives(pos, m)) continue;
            if (only != MOVE_NONE) return;
            only = m;
        }
        list.count = idx;
        if (only != MOVE_NONE) list.push(only);
    }

    Move next(bool checks_only) {
        while (stage != STAGE_DONE) {
            switch (stage) {
                case STAGE_TT:
                    stage = in_check ? STAGE_EVASIONS_GEN : STAGE_GEN_NOISY;
                    if (tt_move != MOVE_NONE && movegen::is_legal(pos, tt_move)) {
                        return tt_move;
                    }
                    break;

                case STAGE_EVASIONS_GEN:
                    movegen::generate_noisy(pos, list);
                    for (int i = 0; list.count > 1 && i < list.count; ++i) {
                        Move m = list.moves[i];
                        if (m == tt_move) {
                            scores[i] = -2000000;
                        } else if (is_capture(m) || is_promotion(m)) {
                            scores[i] = 100000 + worker.score_noisy(pos, m);
                        } else {
                            scores[i] = worker.get_quiet_history(pos.side_to_move(), m, pos.piece_on(from_sq(m)), ply);
                        }
                    }
                    idx = 0;
                    stage = STAGE_EVASIONS;
                    break;

                case STAGE_EVASIONS:
                    while (idx < list.count) {
                        pick_next(list, scores, idx);
                        Move m = list.moves[idx++];
                        if (m != tt_move) return m;
                    }
                    stage = STAGE_DONE;
                    break;

                case STAGE_GEN_NOISY:
                    if (!have_noisy) pinned = movegen::generate_noisy(pos, list);
                    for (int i = 0; list.count > 1 && i < list.count; ++i) {
                        Move m = list.moves[i];
                        if (m == tt_move) scores[i] = -2000000;
                        else if (!have_noisy || tt_move != MOVE_NONE) scores[i] = worker.score_noisy(pos, m);
                    }
                    idx = 0;
                    stage = STAGE_GOOD_NOISY;
                    break;

                case STAGE_GOOD_NOISY:
                    while (idx < list.count) {
                        pick_next(list, scores, idx);
                        Move m = list.moves[idx++];
                        if (m == tt_move) continue;
                        if (Searcher::see_ge(pos, m, 0)) return m;
                        list.moves[bad_count++] = m;
                    }
                    stage = STAGE_KILLER1;
                    break;

                case STAGE_KILLER1:
                    stage = STAGE_KILLER2;
                    if (k1 != MOVE_NONE && k1 != tt_move &&
                        !is_capture(k1) && !is_promotion(k1) &&
                        movegen::is_legal(pos, k1)) {
                        return k1;
                    }
                    break;

                case STAGE_KILLER2:
                    stage = STAGE_COUNTERMOVE;
                    if (k2 != MOVE_NONE && k2 != tt_move && k2 != k1 &&
                        !is_capture(k2) && !is_promotion(k2) &&
                        movegen::is_legal(pos, k2)) {
                        return k2;
                    }
                    break;

                case STAGE_COUNTERMOVE:
                    stage = STAGE_GEN_QUIETS;
                    if (cm != MOVE_NONE && cm != tt_move && cm != k1 && cm != k2 &&
                        !is_capture(cm) && !is_promotion(cm) &&
                        movegen::is_legal(pos, cm)) {
                        return cm;
                    }
                    break;

                case STAGE_GEN_QUIETS:
                    idx = bad_count;
                    checks.init(pos);
                    if (checks_only && !checks.blockers) {
                        movegen::generate_check_candidates(pos, list, bad_count, pinned, checks.direct);
                        filter_quiets();
                        // Two or more checking moves need the normal list.
                        // Swaps with non-checks can affect score ties.
                        if (list.count - idx > 1)
                            movegen::generate_quiets(pos, list, bad_count, pinned);
                    } else {
                        movegen::generate_quiets(pos, list, bad_count, pinned);
                        if (checks_only) filter_quiets();
                    }
                    if (list.count - idx > 1) score_quiets(idx);
                    stage = STAGE_QUIETS;
                    break;

                case STAGE_QUIETS:
                    if (checks_only && !filtered) filter_quiets();
                    while (idx < list.count) {
                        if (idx + 1 < list.count) pick_quiet();
                        Move m = list.moves[idx++];
                        if (!is_special_quiet(m)) return m;
                    }
                    bad_idx = 0;
                    stage = STAGE_BAD_NOISY;
                    break;

                case STAGE_BAD_NOISY:
                    if (bad_idx < bad_count) {
                        return list.moves[bad_idx++];
                    }
                    stage = STAGE_DONE;
                    break;

                case STAGE_DONE:
                    return MOVE_NONE;
            }
        }
        return MOVE_NONE;
    }
};

struct NnueScopeGuard {
    Board& b;
    nnue::State* prev;
    NnueScopeGuard(Board& board, std::unique_ptr<nnue::State>& worker_state)
        : b(board), prev(board.nnue_state()) {
        b.reserve_search_plies();
        if (nnue::is_loaded()) {
            if (!worker_state) worker_state = std::make_unique_for_overwrite<nnue::State>();
            worker_state->reset(b, *nnue::current_network());
            b.attach_nnue(worker_state.get());
        } else {
            b.attach_nnue(nullptr);
        }
    }
    ~NnueScopeGuard() { b.attach_nnue(prev); }
};

} // namespace

// ============================================================================
// SearchWorker
// ============================================================================

ContHistTable::ContHistTable() {
    std::fill_n(zero_.parts, PARTS, &zero_segment_);
}

const ContHistTable::Row& ContHistTable::row(Color stm, Piece prev, Square to) const {
    const Row* ptr = prev == NO_PIECE ? nullptr : rows_[stm][prev][to];
    return ptr ? *ptr : zero_;
}

int16_t& ContHistTable::writable(Color stm, Piece prev, Square to, int col) {
    auto& slot = rows_[stm][prev][to];
    if (!slot) {
        assert(used_ < MAX_ROWS);
        auto& block = blocks_[used_ / ROWS_PER_BLOCK];
        if (!block) block = std::make_unique_for_overwrite<Block>();
        slot = &block->rows[used_++ % ROWS_PER_BLOCK];
        *slot = zero_;
    }
    auto& seg = slot->parts[col / SEGMENT];
    if (seg == &zero_segment_) {
        assert(segments_ < MAX_ROWS * PARTS);
        auto& chunk = chunks_[segments_ / PER_CHUNK];
        if (!chunk) chunk = std::make_unique_for_overwrite<Chunk>();
        seg = &chunk->data[segments_++ % PER_CHUNK];
        *seg = {};
    }
    return seg->values[col % SEGMENT];
}

void ContHistTable::clear() {
    for (auto& side : rows_)
        for (auto& piece : side)
            std::fill_n(piece, SQUARE_NB, nullptr);
    used_ = segments_ = 0;
}

size_t ContHistTable::allocated_bytes() const {
    size_t bytes = sizeof(*this);
    for (const auto& b : blocks_) if (b) bytes += sizeof(Block);
    for (const auto& c : chunks_) if (c) bytes += sizeof(Chunk);
    return bytes;
}

int16_t& SearchWorker::CorrectionHistory::write(unsigned table, Key key) {
    const unsigned i = index(table, key);
    auto& id = indices[i / WIDTH];
    if (!id) {
        if (rows.size() == rows.capacity())
            rows.reserve(std::min<size_t>(LINES + 1, std::max<size_t>(64, 2 * rows.size())));
        rows.emplace_back();
        id = static_cast<uint16_t>(rows.size() - 1);
    }
    return rows[id].values[i % WIDTH];
}

void SearchWorker::CorrectionHistory::clear() {
    std::fill_n(indices, LINES, uint16_t{0});
    rows.resize(1);
}

size_t SearchWorker::memory_bytes() const {
    size_t bytes = sizeof(*this) + conthist_->allocated_bytes();
    if (correction_)
        bytes += sizeof(CorrectionHistory) + correction_->rows.capacity() * sizeof(CorrectionHistory::Line);
    if (nnue_state_) bytes += sizeof(nnue::State);
    for (const auto& chunk : scratch_) if (chunk) bytes += CHUNK * sizeof(MoveScratch);
    return bytes;
}

SearchWorker::SearchWorker(Searcher& owner, int thread_id)
    : owner_(owner),
      thread_id_(thread_id),
      conthist_(std::make_unique<ContHistTable>()) {
    clear_heuristics();
}

SearchWorker::~SearchWorker() = default;

MoveScratch& SearchWorker::moves_at(int ply) {
    assert(ply >= 0 && ply < MAX_PLY);
    auto& chunk = scratch_[ply / CHUNK];
    if (!chunk) chunk = std::make_unique_for_overwrite<MoveScratch[]>(CHUNK);
    return chunk[ply % CHUNK];
}

int SearchWorker::score_noisy(const Board& pos, Move m) const {
    const Piece p = pos.piece_on(from_sq(m));
    const PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
    int score = MVV_VALUES[victim] * 64 - MVV_VALUES[type_of(p)];
    if (is_promotion(m)) score += MVV_VALUES[promo_piece_type(m)] * 64;
    if (victim != PT_NONE) score += caphist_[p][to_sq(m)][victim];
    return score;
}

uint64_t& Searcher::RootEffort::for_move(Move m) {
    for (int i = 0; i < count; ++i)
        if (moves[i] == m) return nodes[i];
    assert(count < 256);
    moves[count] = m;
    nodes[count] = 0;
    return nodes[count++];
}

void SearchWorker::clear_heuristics() {
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(countermoves_, 0, sizeof(countermoves_));
    std::memset(history_, 0, sizeof(history_));
    std::memset(caphist_, 0, sizeof(caphist_));
    if (correction_) correction_->clear();
    conthist_->clear();
    if (!nnue::is_loaded()) nnue_state_.reset();
    else if (nnue_state_) nnue_state_->finny_epoch = 0;
    std::memset(move_stack_, 0, sizeof(move_stack_));
    std::fill_n(piece_stack_, MAX_PLY, NO_PIECE);
    std::fill_n(eval_stack_, MAX_PLY, SCORE_NONE);
    std::memset(pv_table_, 0, sizeof(pv_table_));
    std::memset(pv_length_, 0, sizeof(pv_length_));
    reset_for_search();
}

void SearchWorker::reset_for_search() {
    local_nodes_ = 0;
    const uint64_t limit = owner_.time_mgr_.node_limit();
    node_limit_ = limit && thread_id_ == 0 ? limit : UINT64_MAX;
    next_poll_ = owner_.time_mgr_.timed() ? 0 : UINT64_MAX;
    last_poll_ns_ = 0;
    last_poll_nodes_ = 0;
    published_nodes_.store(0, std::memory_order_relaxed);
    seldepth_ = 0;
    nmp_min_ply_ = 0;
    root_depth_ = 0;
    tablebase_pieces_ = syzygy::max_pieces();
    internal_stop_ = false;
    completed_depth_ = 0;
    completed_seldepth_ = 0;
    completed_score_ = 0;
    completed_best_move_ = MOVE_NONE;
    completed_pv_len_ = 0;
    std::memset(completed_pv_, 0, sizeof(completed_pv_));
}

bool SearchWorker::is_stopped() const {
    return internal_stop_ || owner_.is_helper_stopped();
}

bool SearchWorker::try_count_node() {
    if (local_nodes_ >= node_limit_) {
        internal_stop_ = true;
        return false;
    }
    ++local_nodes_;
    // Main publishes the exact count at every iteration and at search end.
    if ((local_nodes_ & 1023ULL) == 0 && thread_id_ != 0) publish_nodes();
    return true;
}

void SearchWorker::check_time() {
    auto& timer = owner_.time_mgr_;
    if (timer.is_pondering()) {
        // An immediate hit can start a tiny budget, even at high depth.
        next_poll_ = local_nodes_ + 16;
        return;
    }
    const int64_t now = TimeManager::now_ns();
    const int64_t remaining = timer.hard_limit_ms() * 1000000 -
                              (now - timer.start_ns_.load(std::memory_order_acquire));
    if (remaining <= 0) {
        internal_stop_ = true;
        return;
    }

    // Adapt to this worker's observed speed, not aggregate SMP NPS. Target
    // at most 2 ms or 1/16 of the remaining budget. Grow slowly on noisy
    // samples, but cut back immediately after a slowdown.
    uint64_t interval = 8;
    const uint64_t nodes = local_nodes_ - last_poll_nodes_;
    if (last_poll_ns_ && nodes) {
        const int64_t dt = std::max<int64_t>(1, now - last_poll_ns_);
        const int64_t target = std::clamp<int64_t>(remaining / 16, 10000, 2000000);
        interval = std::clamp<uint64_t>(nodes * target / dt, 1, std::min<uint64_t>(8192, nodes * 4));
    }
    last_poll_ns_ = now;
    last_poll_nodes_ = local_nodes_;
    next_poll_ = local_nodes_ + interval;
}

const ContHistTable::Row& SearchWorker::continuation(Color stm, int prev_ply) const {
    if (prev_ply < 0) return conthist_->row(stm, NO_PIECE, SQ_NONE);
    return conthist_->row(stm, piece_stack_[prev_ply], to_sq(move_stack_[prev_ply]));
}

int SearchWorker::get_quiet_history(Color stm, Move m, Piece p, int ply) const {
    const int col = ContHistTable::column(p, to_sq(m));
    return history_[stm][geometry_index(m)] + continuation(stm, ply - 1)[col]
         + continuation(stm, ply - 2)[col];
}

void SearchWorker::update_quiet_history(Color stm, Move m, Piece p, int ply, int bonus) {
    update_i16_gravity(history_[stm][geometry_index(m)], bonus);
    const int col = ContHistTable::column(p, to_sq(m));
    for (int offset : {1, 2}) {
        const int prev = ply - offset;
        if (prev < 0 || piece_stack_[prev] == NO_PIECE) continue;
        auto& cell = conthist_->writable(stm, piece_stack_[prev], to_sq(move_stack_[prev]), col);
        update_i16_gravity(cell, bonus);
    }
}

void SearchWorker::update_capture_history(Piece attacker, Square to, PieceType victim, int bonus) {
    if (attacker < PIECE_NB && victim < PIECE_TYPE_NB) {
        update_i16_gravity(caphist_[attacker][to][victim], bonus);
    }
}

int SearchWorker::adjust_eval(const Board& pos, int raw_eval) const {
    int v = raw_eval;
    const int hmc = pos.halfmove_clock();
    if (hmc >= 10) {
        v = v * (200 - std::min(hmc, 100)) / 200;
    }
    if (correction_) {
        const Color stm = pos.side_to_move();
        const auto& h = *correction_;
        const int c = h.read(h.pawn(stm), pos.pawn_key()) * 2
                    + h.read(h.nonpawn(stm, WHITE), pos.nonpawn_key(WHITE))
                    + h.read(h.nonpawn(stm, BLACK), pos.nonpawn_key(BLACK));
        v += c / (4 * CORR_GRAIN);
    }
    return std::clamp(v, -SCORE_TB_WIN_IN_MAX_PLY + 1, SCORE_TB_WIN_IN_MAX_PLY - 1);
}

void SearchWorker::update_correction(const Board& pos, int depth, int best_score, int raw_static_eval) {
    int base_eval = raw_static_eval;
    const int hmc = pos.halfmove_clock();
    if (hmc >= 10) {
        base_eval = base_eval * (200 - std::min(hmc, 100)) / 200;
    }
    const Color stm = pos.side_to_move();
    const int weight = std::min(depth * depth + 2 * depth + 1, 128);
    const int scaled = std::clamp((best_score - base_eval) * CORR_GRAIN, -CORR_MAX, CORR_MAX);
    auto update_entry = [weight, scaled](int16_t& entry) {
        int v = (static_cast<int>(entry) * (256 - weight) + scaled * weight) / 256;
        entry = static_cast<int16_t>(std::clamp(v, -CORR_MAX, CORR_MAX));
    };
    if (!correction_) correction_ = std::make_unique<CorrectionHistory>();
    auto& h = *correction_;
    update_entry(h.write(h.pawn(stm), pos.pawn_key()));
    update_entry(h.write(h.nonpawn(stm, WHITE), pos.nonpawn_key(WHITE)));
    update_entry(h.write(h.nonpawn(stm, BLACK), pos.nonpawn_key(BLACK)));
}

void SearchWorker::update_pv(int ply, Move m) {
    const int len = pv_length_[ply + 1];
    assert(len < MAX_PLY - ply);
    Move* row = pv_row(ply);
    row[0] = m;
    if (len) std::memcpy(row + 1, pv_row(ply + 1), sizeof(Move) * len);
    pv_length_[ply] = len + 1;
}

static std::string format_reply(Board& pos, Move best, const Move* pv, int len) {
    std::string result = pos.move_to_uci(best);
    if (len >= 2 && pv[0] == best && pv[1] != MOVE_NONE) {
        pos.make_move(best);
        const bool legal = movegen::is_legal(pos, pv[1]);
        pos.unmake_move();
        if (legal) result += " ponder " + pos.move_to_uci(pv[1]);
    }
    return result;
}

void SearchWorker::print_info(Board& pos, int depth, int score, int bound_flag,
                              int active_threads, const Move* override_pv, int override_pv_len,
                              AnalysisReply* analysis) const {
    if (!owner_.print_uci_) return;
    int64_t elapsed = std::max<int64_t>(1, owner_.time_mgr_.wall_elapsed_ms());
    uint64_t nodes = owner_.total_nodes(active_threads);
    uint64_t nps = (nodes * 1000ULL) / static_cast<uint64_t>(elapsed);

    std::lock_guard<std::mutex> output_lock(uci::output_mutex);
    if (analysis && analysis->sent) return;
    const int seldepth = override_pv == completed_pv_ ? completed_seldepth_ : seldepth_;
    const int len = (override_pv_len >= 0) ? override_pv_len : pv_length_[0];
    InfoLine line;
    line.text.reserve(160 + 6 * len);
    line << "info depth " << depth
              << " seldepth " << seldepth << " ";
    format_score(score, line);
    if (bound_flag == BOUND_LOWER) line << " lowerbound";
    else if (bound_flag == BOUND_UPPER) line << " upperbound";

    line << " nodes " << nodes
              << " nps " << nps
              << " hashfull " << owner_.tt_.hashfull();
    if (syzygy::max_pieces() > 0) {
        line << " tbhits " << owner_.tb_hits_.load(std::memory_order_relaxed);
    }
    line << " time " << owner_.time_mgr_.wall_elapsed_ms()
              << " pv";

    const Move* pv = (override_pv != nullptr) ? override_pv : pv_table_;
    // Commit the reply with the completed iteration. Never expose the
    // board or an in-progress PV to the input thread.
    if (analysis && len && bound_flag == BOUND_EXACT && movegen::is_legal(pos, pv[0]))
        analysis->text = format_reply(pos, pv[0], pv, len);
    for (int i = 0; i < len; ++i) {
        Move m = pv[i];
        if (m == MOVE_NONE) break;
        line << " " << pos.move_to_uci(m);
    }
    line.text.push_back('\n');
    std::cout << line.text << std::flush;
}

int SearchWorker::qsearch(Board& pos, int alpha, int beta, int ply, bool entered) {
    const bool is_pv = beta - alpha > 1;
    const bool in_check = pos.in_check();
    // The alpha-beta horizon has already polled, tested draws and capped ply.
    if (!entered) {
        if (ply > seldepth_) seldepth_ = ply;
        if (local_nodes_ >= next_poll_) {
            check_time();
            if (is_stopped()) return 0;
        }
        if (pos.halfmove_clock() >= 100 || pos.is_insufficient_material() || pos.is_repetition(ply)) {
            if (in_check && !movegen::has_legal_move(pos)) return -SCORE_MATE + ply;
            return 0;
        }
        if (ply >= MAX_PLY - 1) {
            if (!movegen::has_legal_move(pos)) return in_check ? -SCORE_MATE + ply : 0;
            return eval::evaluate(pos);
        }
    }

    const Key key = pos.tt_key(tablebase_pieces_);
    const int orig_alpha = alpha;

    // TT probe
    TTEntry tte{};
    Move tt_move = MOVE_NONE;
    bool tt_hit = owner_.tt_.probe(key, tte);
    bool tt_pv = is_pv || (tt_hit && tte.tt_pv());
    if (tt_hit) {
        tt_move = tte.move;
        if (!is_pv) {
            int tt_score = TranspositionTable::score_from_tt(tte.score, ply);
            Bound b = tte.bound();
            if (b == BOUND_EXACT ||
                (b == BOUND_LOWER && tt_score >= beta) ||
                (b == BOUND_UPPER && tt_score <= alpha)) {
                return tt_score;
            }
        }
    }

    int raw_static_eval = SCORE_NONE;
    int static_eval = SCORE_NONE;
    int best_score = -SCORE_INFINITE;

    // At 99 halfmoves standing pat is not an option. A quiet non-pawn
    // move draws (or mates), while a pawn move or capture resets the clock.
    const bool all_moves = in_check || pos.halfmove_clock() == 99;
    if (!all_moves) {
        raw_static_eval = (tt_hit && tte.static_eval != SCORE_NONE) ? static_cast<int>(tte.static_eval)
                                                                    : eval::evaluate(pos);
        static_eval = adjust_eval(pos, raw_static_eval);
        if (static_eval >= beta) {
            return movegen::has_legal_move(pos) ? static_eval : 0;
        }
        if (static_eval > alpha) alpha = static_eval;
        best_score = static_eval;
    }

    MoveScratch& scratch = moves_at(ply);
    auto& list = scratch.list;
    if (all_moves && !in_check) movegen::generate_legal(pos, list);
    else movegen::generate_noisy(pos, list);
    if (list.empty()) {
        if (in_check) return -SCORE_MATE + ply; // noisy includes every evasion
        if (!movegen::has_legal_move(pos)) return 0;
    }

    int* scores = scratch.scores;
    for (int i = 0; list.count > 1 && i < list.count; ++i) {
        Move m = list.moves[i];
        if (m == tt_move) {
            scores[i] = 2000000;
        } else if (is_capture(m) || is_promotion(m)) {
            scores[i] = score_noisy(pos, m);
        } else {
            scores[i] = -1000;
        }
    }

    Move best_move = MOVE_NONE;

    for (int i = 0; i < list.count; ++i) {
        pick_next(list, scores, i);
        Move m = list.moves[i];

        if (!all_moves) {
            const bool delta_prune = delta_prunable(pos, m, alpha - static_eval);
            if (delta_prune || !Searcher::see_ge(pos, m, 0)) {
                if (!pos.gives_check(m)) continue;
#ifndef NEKOCHESS_DISABLE_CHECK_SEE
                // Material SEE ignores pins. Require a legal recapture on the
                // target before dropping an expensive checking sacrifice.
                if (nnue::is_loaded() && move_flag(m) == FLAG_CAPTURE &&
                    !Searcher::see_ge(pos, m, -200) && can_recapture(pos, m)) continue;
#endif
            }
        }

        if (!try_count_node()) return 0;
        pos.make_move(m);
        owner_.tt_.prefetch(pos.tt_key(tablebase_pieces_));
        int score = -qsearch(pos, -beta, -alpha, ply + 1);
        pos.unmake_move();

        if (is_stopped()) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (score >= beta) break;
            }
        }
    }

    Bound b = (best_score >= beta) ? BOUND_LOWER :
              (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
    owner_.tt_.store(key, best_move, best_score, raw_static_eval, 0, b, ply, tt_pv);
    return best_score;
}

int SearchWorker::alphabeta(Board& pos, int alpha, int beta, int depth, int ply,
                            bool cutnode, bool allow_null, bool verifying,
                            Move excluded_move) {
    const bool is_excluded = (excluded_move != MOVE_NONE);
    if (!is_excluded) {
        pv_length_[ply] = 0;
    }

    if (local_nodes_ >= next_poll_) {
        check_time();
        if (is_stopped()) return 0;
    }

    if (ply > seldepth_) seldepth_ = ply;

    const bool is_root = (ply == 0);
    const bool is_pv = (beta - alpha > 1);
    const bool in_check = pos.in_check();
    const int max_ext_ply = std::min(MAX_PLY - 4, 2 * std::max(root_depth_, depth));

    if (!is_root) {
        if (pos.halfmove_clock() >= 100 || pos.is_insufficient_material() || pos.is_repetition(ply)) {
            if (in_check && !movegen::has_legal_move(pos)) return -SCORE_MATE + ply;
            return 0;
        }
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta, SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    if (ply >= MAX_PLY - 1) {
        if (!movegen::has_legal_move(pos)) return in_check ? (-SCORE_MATE + ply) : 0;
        return eval::evaluate(pos);
    }

    // Check extension (capped to prevent runaway search depth explosions)
    if (in_check && !is_excluded && ply < max_ext_ply) {
        ++depth;
    }

    if (depth <= 0) {
        return qsearch(pos, alpha, beta, ply, !is_root);
    }

    const Key key = pos.tt_key(tablebase_pieces_);

    TTEntry tte{};
    const bool tt_hit = !is_excluded && owner_.tt_.probe(key, tte);
    const bool tt_pv = is_pv || (tt_hit && tte.tt_pv());

    // A TT entry may come from an unprobed root or a higher probe-depth
    // setting. Establish any available WDL bound before trusting its score.
    int tb_limit = SCORE_NONE;
    if (tablebase_pieces_ >= 3 && !is_root && !is_excluded && depth >= owner_.syzygy_probe_depth_ &&
        pos.castling_rights() == 0 && pos.halfmove_clock() == 0 &&
        bitboard::popcount(pos.occupied()) <= tablebase_pieces_) {
        int wdl = 0;
        if (syzygy::probe_wdl(pos, wdl)) {
            if (in_check && !movegen::has_legal_move(pos)) return -SCORE_MATE + ply;
            owner_.tb_hits_.fetch_add(1, std::memory_order_relaxed);
            int tb_score = 0;
            Bound tb_bound = BOUND_EXACT;
            if (wdl == syzygy::WDL_WIN) {
                tb_score = SCORE_TB_WIN - ply;
                tb_bound = BOUND_LOWER;
            } else if (wdl == syzygy::WDL_LOSS) {
                tb_score = -SCORE_TB_WIN + ply;
                tb_bound = BOUND_UPPER;
            } else {
                tb_score = 0;
                tb_bound = BOUND_EXACT;
            }
            if (tb_bound == BOUND_EXACT ||
                (tb_bound == BOUND_LOWER && tb_score >= beta) ||
                (tb_bound == BOUND_UPPER && tb_score <= alpha)) {
                owner_.tt_.store(key, MOVE_NONE, tb_score, SCORE_NONE,
                                 std::min(depth + 6, 255), tb_bound, ply, tt_pv);
                return tb_score;
            }
            // The window includes the bound. Search for a mate, but do
            // not let a heuristic score contradict this proven result.
            tb_limit = tb_score;
        }
    }

    // Keep the TT move for ordering even when a score cutoff is unsafe.
    Move tt_move = MOVE_NONE;
    int tt_score = SCORE_NONE;
    if (tt_hit) {
        tt_move = tte.move;
        tt_score = TranspositionTable::score_from_tt(tte.score, ply);
        if (!is_pv && !verifying && tb_limit == SCORE_NONE && static_cast<int>(tte.depth) >= depth) {
            Bound b = tte.bound();
            if (b == BOUND_EXACT ||
                (b == BOUND_LOWER && tt_score >= beta) ||
                (b == BOUND_UPPER && tt_score <= alpha)) {
                return tt_score;
            }
        }
    }

    // Keep raw static eval for TT storage; use corrected static eval for pruning & search
    int raw_static_eval = SCORE_NONE;
    int static_eval = SCORE_NONE;
    int eval = SCORE_NONE;
    bool has_prev_eval = false;
    bool improving = false;
    if (!in_check) {
        raw_static_eval = (tt_hit && tte.static_eval != SCORE_NONE) ? static_cast<int>(tte.static_eval)
                                                                    : eval::evaluate(pos);
        static_eval = adjust_eval(pos, raw_static_eval);
        // Both verification paths revisit the parent at the same ply.
        if (!is_excluded && !verifying) {
            eval_stack_[ply] = static_eval;
        }
        eval = static_eval;

        // Refine eval using non-mate, non-TB TT bound
        if (tt_hit && tt_score != SCORE_NONE && std::abs(tt_score) < SCORE_TB_WIN_IN_MAX_PLY) {
            Bound b = tte.bound();
            if (b == BOUND_EXACT ||
                (b == BOUND_LOWER && tt_score > eval) ||
                (b == BOUND_UPPER && tt_score < eval)) {
                eval = tt_score;
            }
        }

        // Improving heuristic vs 2 plies ago (fallback 4 plies ago)
        if (ply >= 2 && eval_stack_[ply - 2] != SCORE_NONE) {
            has_prev_eval = true;
            improving = (static_eval > eval_stack_[ply - 2]);
        } else if (ply >= 4 && eval_stack_[ply - 4] != SCORE_NONE) {
            has_prev_eval = true;
            improving = (static_eval > eval_stack_[ply - 4]);
        }
    } else if (!is_excluded && !verifying) {
        eval_stack_[ply] = SCORE_NONE;
    }

    bool have_noisy = false;
    Bitboard probcut_pins = 0;
    // Pruning techniques (non-PV, not in check, not verifying NMP, not singular-excluded)
    if (!is_pv && !in_check && !verifying && !is_excluded && pos.halfmove_clock() < 99 &&
        std::abs(beta) < SCORE_TB_WIN_IN_MAX_PLY) {
        // Reverse Futility Pruning (RFP) — tighter when improving, never looser than baseline 85*d
        if (depth <= 7 && eval - (85 - 15 * (improving ? 1 : 0)) * depth >= beta) {
            if (!movegen::has_legal_move(pos)) return 0;
            return eval;
        }

        // Razoring (confirm with qsearch at low depth)
        if (depth <= 2 && eval + 350 + 180 * depth < alpha) {
            int rz = qsearch(pos, alpha, alpha + 1, ply, true);
            if (is_stopped()) return 0;
            if (rz <= alpha) return rz;
        }

        // Null-Move Pruning (NMP)
        if (allow_null && ply >= nmp_min_ply_ && depth >= 3 && pos.halfmove_clock() < 96 &&
            eval >= beta && pos.has_non_pawn_material(pos.side_to_move())) {
            if (!movegen::has_legal_move(pos)) return 0;
            int r = 3 + depth / 4 + std::min((eval - beta) / 200, 3);
            move_stack_[ply] = MOVE_NONE;
            piece_stack_[ply] = NO_PIECE;
            if (!try_count_node()) return 0;
            pos.make_null_move();
            owner_.tt_.prefetch(pos.tt_key(tablebase_pieces_));
            int score = -alphabeta(pos, -beta, -beta + 1, depth - 1 - r, ply + 1, !cutnode, false, false);
            pos.unmake_null_move();

            if (is_stopped()) return 0;
            if (score >= beta) {
                if (depth >= 10) {
                    int prev_min_ply = nmp_min_ply_;
                    nmp_min_ply_ = ply + (3 * (depth - r)) / 4;
                    int v = alphabeta(pos, beta - 1, beta, std::max(2, depth - r), ply, cutnode, false, true);
                    nmp_min_ply_ = prev_min_ply;
                    if (is_stopped()) return 0;
                    if (v >= beta) {
                        return (score >= SCORE_TB_WIN_IN_MAX_PLY) ? beta : score;
                    }
                } else {
                    return (score >= SCORE_TB_WIN_IN_MAX_PLY) ? beta : score;
                }
            }
        }

        // ProbCut (shallow capture confirmation above beta + margin)
        if (depth >= 5) {
            const int pc_beta = std::min(beta + 180, SCORE_TB_WIN_IN_MAX_PLY - 1);
            if (!(tt_hit && static_cast<int>(tte.depth) >= depth - 3 && tt_score < pc_beta)) {
                auto& scratch = moves_at(ply);
                auto& list = scratch.list;
                probcut_pins = movegen::generate_noisy(pos, list);
                have_noisy = true;
                Move* order = scratch.tried;
                for (int i = 0; i < list.count; ++i) {
                    scratch.scores[i] = score_noisy(pos, list.moves[i]);
                    order[i] = static_cast<Move>(i);
                }
                // Select indices so the original order (including ties) is
                // still available to the main picker and its TT stage.
                const int see_thresh = pc_beta - static_eval;
                bool searched = false;
                for (int i = 0; i < list.count; ++i) {
                    int best = i;
                    for (int j = i + 1; j < list.count; ++j)
                        if (scratch.scores[order[j]] > scratch.scores[order[best]]) best = j;
                    std::swap(order[i], order[best]);
                    Move pm = list.moves[order[i]];
                    if (!Searcher::see_ge(pos, pm, see_thresh)) continue;
                    if (!try_count_node()) return 0;
                    searched = true;
                    move_stack_[ply] = pm;
                    piece_stack_[ply] = pos.piece_on(from_sq(pm));
                    pos.make_move(pm);
                    owner_.tt_.prefetch(pos.tt_key(tablebase_pieces_));
                    int pc_score = -qsearch(pos, -pc_beta, -pc_beta + 1, ply + 1);
                    if (!is_stopped() && pc_score >= pc_beta) {
                        pc_score = -alphabeta(pos, -pc_beta, -pc_beta + 1, depth - 4, ply + 1, !cutnode, true);
                    }
                    pos.unmake_move();
                    if (is_stopped()) return 0;
                    if (pc_score >= pc_beta) {
                        owner_.tt_.store(key, pm, pc_score, raw_static_eval, depth - 3, BOUND_LOWER, ply, tt_pv);
                        return pc_score;
                    }
                }
                // Descendants may have updated capture history. With a TT
                // move, defer scoring until after that search for the same reason.
                if (searched && tt_move == MOVE_NONE) {
                    for (int i = 0; i < list.count; ++i)
                        scratch.scores[i] = score_noisy(pos, list.moves[i]);
                }
            }
        }
    }

    // Internal Iterative Reduction (IIR) — restricted to PV or expected cut nodes
    if (depth >= 4 && tt_move == MOVE_NONE && !in_check && !verifying && !is_excluded && (is_pv || cutnode)) {
        --depth;
    }

    Move prev_move = (ply > 0) ? move_stack_[ply - 1] : MOVE_NONE;
    Move k1 = (ply < MAX_PLY) ? killers_[ply][0] : MOVE_NONE;
    Move k2 = (ply < MAX_PLY) ? killers_[ply][1] : MOVE_NONE;
    Move cm = (prev_move != MOVE_NONE) ? countermoves_[~pos.side_to_move()][geometry_index(prev_move)] : MOVE_NONE;

    auto& scratch = moves_at(ply);
    MovePicker picker(pos, tt_move, k1, k2, cm, *this, ply, in_check, scratch, have_noisy, probcut_pins);

    int orig_alpha = alpha;
    int best_score = -SCORE_INFINITE;
    Move best_move = MOVE_NONE;
    int legal_moves_seen = 0;
    int moves_searched = 0;
    int quiets_tried = 0;
    Move* tried = scratch.tried;
    int noisy_count = 0;

    const int lmp_limit = (3 + depth * depth) / ((has_prev_eval && !improving) ? 2 : 1);
    const bool prune_quiets = !is_root && !is_pv && !in_check && pos.halfmove_clock() < 99;
    while (true) {
        const bool can_prune = prune_quiets && best_score > SCORE_TB_LOSS_IN_MAX_PLY;
        const bool checks_only = can_prune && ((depth <= 6 && quiets_tried >= lmp_limit) ||
                                               (depth <= 2 && eval + 150 * depth <= alpha));
        Move m = picker.next(checks_only);
        if (m == MOVE_NONE) break;
        if (m == excluded_move) continue;
        ++legal_moves_seen;

        bool noisy = is_capture(m) || is_promotion(m);
        Piece moved_p = pos.piece_on(from_sq(m));
        const bool reduce = depth >= 3 && moves_searched >= (is_pv ? 4 : 3) && !noisy && !in_check;
        // LMR-depth Futility Pruning for non-checking quiet moves.
        const int lmr_r = (depth >= 1 && moves_searched >= 1)
            ? g_lmr_table[std::min(depth, 63)][std::min(moves_searched, 63)] : 0;
        const int lmr_depth = std::max(0, depth - lmr_r);
        const bool fp_prune = !noisy && !checks_only && can_prune && lmr_depth <= 5 &&
                              static_eval + 120 + 110 * lmr_depth <= alpha;
        // Read live history only for moves that can use it. Earlier children
        // may have changed it since the picker ordered the quiet moves.
        const bool test_history = !noisy && !checks_only && can_prune && ply >= 2 && depth <= 4;
        const int qh = (test_history || reduce) ? get_quiet_history(pos.side_to_move(), m, moved_p, ply) : 0;
        const bool history_prune = test_history && qh < -2500 * depth;
        const bool pruning = !noisy && (checks_only || fp_prune || history_prune);
        const bool gives_chk = (pruning || reduce) && picker.gives_check(m);
        if (pruning && !gives_chk) continue;

#ifndef NEKOCHESS_DISABLE_QUIET_SEE
        // The quiet stage already excludes TT, killers and countermove.
        // Checks, castles and the first searched move are always exempt.
        if (picker.stage == STAGE_QUIETS && can_prune && depth <= 6 &&
            !verifying && !is_excluded && !gives_chk && !is_castle(m) &&
            SEE_VALUES[type_of(moved_p)] > 20 * depth * depth &&
            std::abs(alpha) < SCORE_TB_WIN_IN_MAX_PLY && nnue::is_loaded() &&
            !Searcher::see_ge(pos, m, -20 * depth * depth) &&
            (reduce || !picker.gives_check(m))) continue;
#endif

#ifndef NEKOCHESS_DISABLE_CAPTURE_SEE
        // Only deferred captures failed SEE(0). The TT move and every good
        // capture already passed through earlier stages. Keep checks, all
        // promotions, and at least one searched move even on a fail low.
        // The Phase 2 advantage disappeared after rescaling qsearch.
        if (picker.stage == STAGE_BAD_NOISY && can_prune && depth <= 6 &&
            !verifying && !is_excluded && !is_promotion(m) &&
            std::abs(alpha) < SCORE_TB_WIN_IN_MAX_PLY &&
            !Searcher::see_ge(pos, m, -90 * depth) && !pos.gives_check(m)) continue;
#endif

#ifndef NEKOCHESS_DISABLE_CHECK_SEE
        // Skip a late quiet check only when the defender can legally take it.
        if (picker.stage == STAGE_QUIETS && can_prune && !is_castle(m) &&
            !verifying && !is_excluded && std::abs(alpha) < SCORE_TB_WIN_IN_MAX_PLY &&
            depth <= 4 && nnue::is_loaded() && (gives_chk || picker.gives_check(m)) &&
            !Searcher::see_ge(pos, m, -100 * depth) && can_recapture(pos, m)) continue;
#endif

        // Singular Extensions on deep, recent, lower/exact TT move
        int extension = 0;
        if (!is_root && !is_excluded && !verifying && !in_check && depth >= 8 && ply < max_ext_ply &&
            tb_limit == SCORE_NONE &&
            m == tt_move && tt_hit &&
            static_cast<int>(tte.depth) >= depth - 3 &&
            (tte.bound() == BOUND_LOWER || tte.bound() == BOUND_EXACT) &&
            std::abs(tt_score) < SCORE_TB_WIN_IN_MAX_PLY) {
            int s_beta = std::max(-SCORE_MATE + 1, tt_score - 2 * depth);
            int s_depth = (depth - 1) / 2;
            // A same-ply exclusion is only run on the first (TT) move.
            // It may use our scratch before we start the next stage.
            assert(moves_searched == 0);
            picker.have_noisy = false;
            int s_score = alphabeta(pos, s_beta - 1, s_beta, s_depth, ply, cutnode, true, false, m);
            if (is_stopped()) return 0;
            if (s_score < s_beta) {
                extension = 1;
            } else if (s_beta >= beta) {
                return s_beta;
            } else if (tt_score >= beta || cutnode) {
                extension = -1;
            }
        }

        bool is_killer = (ply < MAX_PLY) && (m == k1 || m == k2);
        int new_depth = depth - 1 + extension;

        const uint64_t nodes_before = local_nodes_;
        if (!try_count_node()) return 0;
        move_stack_[ply] = m;
        piece_stack_[ply] = moved_p;
        pos.make_move(m);
        owner_.tt_.prefetch(pos.tt_key(tablebase_pieces_));

        int score;
        if (moves_searched == 0) {
            score = -alphabeta(pos, -beta, -alpha, new_depth, ply + 1, is_pv ? false : !cutnode, true);
        } else {
            // Late Move Reductions (LMR) indexed by moves_searched
            int r = 0;
            if (reduce && !gives_chk) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(moves_searched, 63);
                r = g_lmr_table[d_idx][m_idx];
                if (is_pv) --r;
                else if (tt_pv && !cutnode) --r;
                if (cutnode && !is_pv) ++r;
                if (has_prev_eval && !improving) ++r;
                if (is_killer) --r;
                r -= std::clamp(qh / 12288, -2, 2);
                r = std::clamp(r, 0, std::max(0, new_depth - 1));
            }

            // PVS zero-window search (with optional reduction)
            score = -alphabeta(pos, -alpha - 1, -alpha, new_depth - r, ply + 1, true, true);

            // Re-search at full depth if LMR failed high
            if (score > alpha && r > 0 && !is_stopped()) {
                score = -alphabeta(pos, -alpha - 1, -alpha, new_depth, ply + 1, !cutnode, true);
            }

            // Full-window PV re-search if zero-window failed high
            if (score > alpha && (is_pv || is_root) && !is_stopped()) {
                score = -alphabeta(pos, -beta, -alpha, new_depth, ply + 1, false, true);
            }
        }

        pos.unmake_move();

        if (is_root && thread_id_ == 0 && !is_excluded && owner_.time_mgr_.is_clock_mode()) {
            owner_.effort_.for_move(m) += local_nodes_ - nodes_before;
        }

        if (is_stopped()) return 0;

        ++moves_searched;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                if (!is_excluded) {
                    update_pv(ply, m);
                }

                if (score >= beta) {
                    int bonus = history_bonus(depth);
                    if (!noisy) {
                        Color stm = pos.side_to_move();
                        if (!is_excluded && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        if (prev_move != MOVE_NONE) {
                            countermoves_[~stm][geometry_index(prev_move)] = m;
                        }
                        update_quiet_history(stm, m, moved_p, ply, bonus);
                        for (int q = 0; q < quiets_tried; ++q) {
                            Move prev = tried[q];
                            update_quiet_history(stm, prev, pos.piece_on(from_sq(prev)), ply, -bonus);
                        }
                    } else {
                        auto update = [&](Move capture, int amount) {
                            PieceType victim = is_enpassant(capture) ? PAWN : type_of(pos.piece_on(to_sq(capture)));
                            update_capture_history(pos.piece_on(from_sq(capture)), to_sq(capture), victim, amount);
                        };
                        update(m, bonus);
                        for (int n = 0; n < noisy_count; ++n) update(tried[255 - n], -bonus);
                    }
                    break;
                }
            }
        }

        assert(quiets_tried + noisy_count < 256);
        if (noisy) tried[255 - noisy_count++] = m;
        else tried[quiets_tried++] = m;
    }

    if (legal_moves_seen == 0) {
        return is_excluded ? alpha : (in_check ? (-SCORE_MATE + ply) : 0);
    }

    if (!is_excluded) {
        Bound bound = (best_score >= beta) ? BOUND_LOWER :
                      (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
        if (tb_limit != SCORE_NONE) {
            if (tb_limit > 0 && best_score < tb_limit) {
                best_score = tb_limit;
                bound = BOUND_LOWER;
            } else if (tb_limit < 0 && best_score > tb_limit) {
                best_score = tb_limit;
                bound = BOUND_UPPER;
            }
        }
        owner_.tt_.store(key, best_move, best_score, raw_static_eval, depth, bound, ply, tt_pv);

        if (!in_check && raw_static_eval != SCORE_NONE &&
            std::abs(best_score) < SCORE_TB_WIN_IN_MAX_PLY &&
            (best_move == MOVE_NONE || (!is_capture(best_move) && !is_promotion(best_move))) &&
            (bound == BOUND_EXACT ||
             (bound == BOUND_LOWER && best_score > static_eval) ||
             (bound == BOUND_UPPER && best_score < static_eval))) {
            update_correction(pos, depth, best_score, raw_static_eval);
        }
    }
    return best_score;
}

void SearchWorker::run_helper(Board& pos, int max_depth) {
    if (is_stopped()) return;
    NnueScopeGuard nnue_guard(pos, nnue_state_);

    const int stride = 2 + (thread_id_ % 3); // diversified depth skips: strides 2, 3, 4
    int prev_score = 0;
    for (int depth = 1; depth <= max_depth && !is_stopped(); ++depth) {
        if (depth > 1 && ((depth + thread_id_) % stride == 0)) continue;

        root_depth_ = depth;
        int alpha = -SCORE_INFINITE;
        int beta  =  SCORE_INFINITE;
        int delta = 25;
        bool use_aspiration = (depth >= 5 && std::abs(prev_score) < 25000);

        if (use_aspiration) {
            alpha = std::max(-SCORE_INFINITE, prev_score - delta);
            beta  = std::min( SCORE_INFINITE, prev_score + delta);
        }

        int score = 0;
        while (true) {
            seldepth_ = 0;
            score = alphabeta(pos, alpha, beta, depth, 0, false, false);

            if (is_stopped()) break;

            if (use_aspiration && score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INFINITE, score - delta);
                delta += delta / 2;
                if (delta > 500) alpha = -SCORE_INFINITE;
                continue;
            }
            if (use_aspiration && score >= beta) {
                beta = std::min(SCORE_INFINITE, score + delta);
                delta += delta / 2;
                if (delta > 500) beta = SCORE_INFINITE;
                continue;
            }
            break;
        }

        publish_nodes();
        if (is_stopped()) break;
        prev_score = score;

        if (pv_length_[0] > 0) {
            completed_depth_ = depth;
            completed_seldepth_ = seldepth_;
            completed_score_ = score;
            completed_best_move_ = pv_table_[0];
            completed_pv_len_ = std::min(pv_length_[0], MAX_PLY);
            std::memcpy(completed_pv_, pv_table_, static_cast<size_t>(completed_pv_len_) * sizeof(Move));
        }
    }
    publish_nodes();
}

// ============================================================================
// Searcher
// ============================================================================

void Searcher::init_tables() {
    for (int depth = 1; depth < 64; ++depth) {
        for (int played = 1; played < 64; ++played) {
            g_lmr_table[depth][played] = static_cast<int>(0.77 + std::log(depth) * std::log(played) / 2.36);
        }
    }
}

Searcher::Searcher(size_t hash_mb) : tt_(hash_mb) {
    workers_.push_back(std::make_unique<SearchWorker>(*this, 0));
}

Searcher::~Searcher() {
    stop_pool();
}

void Searcher::helper_loop(int worker_idx, uint64_t initial_gen) {
    uint64_t seen_gen = initial_gen;
    std::optional<Board> hpos; // retain undo capacity after the first job
    while (true) {
        int max_d = 0;
        {
            std::unique_lock<std::mutex> lock(pool_mtx_);
            pool_cv_.wait(lock, [this, seen_gen]() {
                return pool_shutdown_ || pool_gen_ != seen_gen;
            });
            if (pool_shutdown_) break;
            max_d = pool_max_depth_;
            seen_gen = pool_gen_;
            // A skipped worker may miss entire generations. It must inspect
            // only the current membership under the pool lock. Only included
            // workers copy the detached root and acknowledge completion.
            if (worker_idx >= pool_active_threads_) continue;
        }

        // The root is immutable until every helper has acknowledged the job.
        // Do not serialize history copies behind the pool mutex.
        if (!is_helper_stopped()) {
            if (hpos) *hpos = pool_root_pos_;
            else hpos.emplace(pool_root_pos_);
            workers_[worker_idx]->run_helper(*hpos, max_d);
        }

        {
            std::lock_guard<std::mutex> lock(pool_mtx_);
            assert(active_helpers_ > 0);
            --active_helpers_;
            if (active_helpers_ == 0) {
                done_cv_.notify_one();
            }
        }
    }
}

void Searcher::stop_pool() {
    if (helper_threads_.empty()) return;
    {
        std::lock_guard<std::mutex> lock(pool_mtx_);
        pool_shutdown_ = true;
        search_stop_.store(true, std::memory_order_release);
    }
    pool_cv_.notify_all();
    for (auto& t : helper_threads_) {
        if (t.joinable()) t.join();
    }
    helper_threads_.clear();
    {
        std::lock_guard<std::mutex> lock(pool_mtx_);
        pool_shutdown_ = false;
        pool_gen_ = 0;
        active_helpers_ = 0;
        search_stop_.store(false, std::memory_order_release);
    }
}

void Searcher::set_threads(int n) {
    n = std::clamp(n, 1, 256);
    if (n == num_threads_) return;
    stop_pool();
    num_threads_ = 1;
    helpers_used_ = false;
    workers_.resize(1);
    workers_[0]->clear_heuristics();
    if (n == 1) return;

    // Never advertise helpers that failed to start. A partial pool would
    // leave the next search waiting for acknowledgements that cannot arrive.
    try {
        // Start the requested threads here so startup failures are
        // reported to the GUI. A helper needs history only if it plays.
        workers_.resize(static_cast<size_t>(n));
        helper_threads_.reserve(static_cast<size_t>(n - 1));
        const uint64_t start_gen = pool_gen_;
        for (int i = 1; i < n; ++i)
            helper_threads_.emplace_back([this, i, start_gen]() { helper_loop(i, start_gen); });
        num_threads_ = n;
    } catch (...) {
        stop_pool();
        workers_.resize(1);
        throw;
    }
}

void Searcher::clear() {
    search_stop_.store(false, std::memory_order_release);
    external_stop_.store(false, std::memory_order_release);
    prev_search_score_ = SCORE_NONE;
    prev_root_ = 0;
    tt_.clear();
    workers_[0]->clear_heuristics();
    // Node-limited jobs never train helpers. Avoid writing every inactive
    // history on each ucinewgame, but release stale states on net unload.
    if (helpers_used_ || !nnue::is_loaded()) {
        for (int i = 1; i < num_threads_ && workers_[i]; ++i) {
            if (helpers_used_) workers_[i]->clear_heuristics();
            else workers_[i]->nnue_state_.reset();
        }
        helpers_used_ = false;
    }
}

bool Searcher::see_ge(const Board& pos, Move m, int threshold) {
    if (is_castle(m)) return 0 >= threshold;

    Square from = from_sq(m);
    Square to = to_sq(m);
    Color us = pos.side_to_move();

    PieceType next_victim = type_of(pos.piece_on(from));
    int balance = 0;

    if (is_enpassant(m)) {
        balance += SEE_VALUES[PAWN];
    } else {
        Piece cap = pos.piece_on(to);
        if (cap != NO_PIECE) balance += SEE_VALUES[type_of(cap)];
    }

    if (is_promotion(m)) {
        PieceType promo = promo_piece_type(m);
        balance += SEE_VALUES[promo] - SEE_VALUES[PAWN];
        next_victim = promo;
    }

    balance -= threshold;
    if (balance < 0) return false;

    balance -= SEE_VALUES[next_victim];
    if (balance >= 0) return true;

    Bitboard occ = pos.occupied() ^ bitboard::sq_bb(from) ^ bitboard::sq_bb(to);
    if (is_enpassant(m)) {
        occ ^= bitboard::sq_bb(static_cast<Square>(to ^ 8));
    }

    // A pawn is always the least valuable reply. If even that exchange
    // crosses the threshold there is no reason to enumerate the sliders.
    if (balance < -SEE_VALUES[PAWN] &&
        (bitboard::pawn_attacks(us, to) & pos.pieces(~us, PAWN) & occ)) return false;

    Bitboard attackers = pos.attackers_to(to, occ);
    Bitboard diag_sliders = pos.pieces(BISHOP) | pos.pieces(QUEEN);
    Bitboard ortho_sliders = pos.pieces(ROOK) | pos.pieces(QUEEN);

    Color side = ~us;
    while (true) {
        attackers &= occ;
        PieceType pt = PT_NONE;
        Bitboard lva = least_valuable_attacker(pos, attackers, side, pt);
        if (!lva) break;

        side = ~side;
        balance = -balance - 1 - SEE_VALUES[pt];
        if (balance >= 0) {
            if (pt == KING && (attackers & pos.pieces(side))) {
                side = ~side;
            }
            break;
        }

        occ ^= lva;
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) {
            attackers |= bitboard::bishop_attacks(to, occ) & diag_sliders;
        }
        if (pt == ROOK || pt == QUEEN) {
            attackers |= bitboard::rook_attacks(to, occ) & ortho_sliders;
        }
    }

    return side != us;
}

void Searcher::init_root(const Board& pos, const SearchLimits& limits) {
    const int game_ply = std::max(0, (pos.fullmove_number() - 1) * 2 + (pos.side_to_move() == BLACK ? 1 : 0));
    time_mgr_.start(limits, pos.side_to_move(), game_ply, move_overhead_ms_, ponder_enabled_);
    const bool analysis = limits.infinite || limits.depth > 0 || limits.mate > 0 ||
                          limits.nodes > 0 || limits.soft_nodes > 0;
    const bool shortcut = !analysis && !limits.ponder && !time_mgr_.should_stop_hard() &&
                          !external_stop_.load(std::memory_order_acquire);
    // The book already validates its selected move against the legal list.
    book_move_ = shortcut && own_book_ ? book_.probe(pos) : MOVE_NONE;
    root_moves_.clear();
    if (book_move_ == MOVE_NONE) movegen::generate_legal(pos, root_moves_);
    forced_reply_ = root_moves_.count == 1 && time_mgr_.is_clock_mode() &&
                    !analysis && limits.movetime < 0;
    try_dtz_ = shortcut && syzygy::max_pieces() >= 3 && pos.castling_rights() == 0 &&
               bitboard::popcount(pos.occupied()) <= syzygy::max_pieces();
}

bool Searcher::prepare_search(const Board& pos, const SearchLimits& limits) {
    std::lock_guard<std::mutex> lock(stop_mtx_);
    external_stop_.store(false, std::memory_order_release);
    search_stop_.store(false, std::memory_order_release);
    init_root(pos, limits);
    root_prepared_ = true;
    // Never block the UCI loop for a ponder release, a stop or tablebase I/O.
    if (limits.ponder || limits.infinite) return true;
    if (root_moves_.empty() || time_mgr_.should_stop_hard()) return false;
    return try_dtz_ || !forced_reply_;
}

void Searcher::stop() {
    {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        external_stop_.store(true, std::memory_order_release);
        search_stop_.store(true, std::memory_order_release);
        time_mgr_.stop_pondering();
    }
    stop_cv_.notify_all();
}

void Searcher::ponderhit() {
    {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        time_mgr_.on_ponderhit();
    }
    stop_cv_.notify_all();
}

void Searcher::wait_for_release(const SearchLimits& limits) {
    if (!limits.infinite && !time_mgr_.is_pondering()) return;
    std::unique_lock<std::mutex> lock(stop_mtx_);
    stop_cv_.wait(lock, [this, &limits]() {
        return external_stop_.load(std::memory_order_acquire) ||
               (!limits.infinite && !time_mgr_.is_pondering());
    });
}

// Overcommitting a CPU can delay the last helper's acknowledgement.
// Ramp up gradually on short budgets. Fixed movetime and the last move
// before a time control have no spare bank to absorb a long drain.
int Searcher::timed_threads(int configured, unsigned cpus, int64_t hard_ms, int64_t bank_ms) {
    if (!cpus || static_cast<unsigned>(configured) <= cpus) return configured;
    if (hard_ms <= 25) return 1;
    const int cores = static_cast<int>(cpus);
    const int half = (cores + 1) / 2;
    if (hard_ms < 40) return 1 + (half - 1) * static_cast<int>(hard_ms - 25) / 15;
    if (hard_ms <= 100) return half;

    // At 250 ms reach the hardware count. Only let the remaining
    // workers join in proportion to the time left after the hard cap.
    const int64_t spare = std::clamp<int64_t>(bank_ms - hard_ms, 0, hard_ms);
    const int target = cores + static_cast<int>((configured - cores) * spare / hard_ms);
    const int rise = static_cast<int>(std::min<int64_t>(hard_ms - 100, 150));
    return half + (target - half) * rise / 150;
}

uint64_t Searcher::total_nodes(int active_threads) const {
    uint64_t sum = 0;
    int limit = std::min(active_threads, static_cast<int>(workers_.size()));
    for (int i = 0; i < limit; ++i) {
        sum += workers_[i]->published_nodes_.load(std::memory_order_relaxed);
    }
    return sum;
}

// Called only after all helpers have acknowledged this job. Never let a
// deeper, slightly lower vote displace a shorter winning mate. When every
// completed line loses by force, prefer the longest defense.
int Searcher::select_worker(int active_threads) const {
    int best = -1, min_score = SCORE_INFINITE, max_score = -SCORE_INFINITE;
    for (int i = 0; i < active_threads; ++i) {
        const auto& w = *workers_[i];
        if (!w.completed_depth_ || w.completed_best_move_ == MOVE_NONE) continue;
        min_score = std::min(min_score, w.completed_score_);
        if (w.completed_score_ > max_score) {
            best = i;
            max_score = w.completed_score_;
        }
    }
    if (best < 0) return 0;
    if (max_score >= SCORE_MATE_IN_MAX_PLY || max_score <= SCORE_MATED_IN_MAX_PLY) return best;

    struct Vote { Move move; int64_t weight; };
    Vote votes[256];
    int count = 0;
    auto weight = [&](Move move) -> int64_t& {
        for (int i = 0; i < count; ++i)
            if (votes[i].move == move) return votes[i].weight;
        votes[count] = {move, 0};
        return votes[count++].weight;
    };
    best = -1;
    for (int i = 0; i < active_threads; ++i) {
        const auto& w = *workers_[i];
        if (!w.completed_depth_ || w.completed_best_move_ == MOVE_NONE) continue;
        if (best < 0) best = i;
        weight(w.completed_best_move_) +=
            static_cast<int64_t>(w.completed_score_ - min_score + 10) * w.completed_depth_;
    }
    for (int i = best + 1; i < active_threads; ++i) {
        const auto& w = *workers_[i];
        const auto& b = *workers_[best];
        if (!w.completed_depth_ || w.completed_best_move_ == MOVE_NONE) continue;
        const bool better = (w.completed_depth_ >= b.completed_depth_ && w.completed_score_ > b.completed_score_) ||
                            (w.completed_depth_ > b.completed_depth_ && w.completed_score_ >= b.completed_score_ - 10);
        if (better && weight(w.completed_best_move_) > weight(b.completed_best_move_)) best = i;
    }
    return best;
}

int Searcher::qsearch(Board& pos, int alpha, int beta, int ply) {
    return workers_[0]->qsearch(pos, alpha, beta, ply);
}

int Searcher::alphabeta(Board& pos, int alpha, int beta, int depth, int ply,
                        bool cutnode, bool allow_null, bool verifying,
                        Move excluded_move) {
    return workers_[0]->alphabeta(pos, alpha, beta, depth, ply, cutnode, allow_null, verifying, excluded_move);
}

SearchInfo Searcher::search(Board& pos, const SearchLimits& limits, bool print_uci,
                            AnalysisReply* analysis) {
    SearchInfo info;
    {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        if (!root_prepared_) {
            search_stop_.store(false, std::memory_order_release);
            init_root(pos, limits);
        }
        root_prepared_ = false;
    }
    tb_hits_.store(0, std::memory_order_relaxed);
    print_uci_ = print_uci;

    const auto& root_moves = root_moves_;
    // Shortcuts and deterministic node jobs never need to reset the pool.
    const bool immediate = root_moves.empty() || forced_reply_ || time_mgr_.should_stop_hard();
    const auto tt_job_nodes = limits.nodes && limits.soft_nodes ? std::min(limits.nodes, limits.soft_nodes)
                                                               : std::max(limits.nodes, limits.soft_nodes);
    if (!immediate && time_mgr_.timed() && !limits.nodes && !limits.soft_nodes)
        tt_.prepare_clock();
    tt_.new_search(tt_job_nodes > 0, immediate, tt_job_nodes);
    int active_threads = (limits.nodes || limits.soft_nodes || immediate) ? 1 : num_threads_;
    // Waking and draining an oversubscribed pool can eat a short deadline.
    // Keep the configured workers available for the next ordinary search.
    if (active_threads > 1 && time_mgr_.timed()) {
        static const unsigned cpus = std::thread::hardware_concurrency();
        int bank = pos.side_to_move() == WHITE ? limits.wtime : limits.btime;
        if (limits.movetime >= 0 && (bank < 0 || limits.movetime < bank)) bank = limits.movetime;
        const int64_t spendable = static_cast<int64_t>(bank) - std::max(0, move_overhead_ms_);
        active_threads = timed_threads(active_threads, cpus, time_mgr_.hard_limit_ms(), spendable);
    }
    // Allocate a contiguous prefix before publishing the job. Dormant
    // helpers never read the vector, and its size is fixed for the pool.
    for (int i = 0; i < active_threads; ++i) {
        if (!workers_[i]) {
            try {
                workers_[i] = std::make_unique<SearchWorker>(*this, i);
            } catch (const std::bad_alloc&) {
                // Main is always initialized, even under memory pressure.
                active_threads = 1;
                break;
            }
        }
        workers_[i]->reset_for_search();
    }

    SearchWorker& main_worker = *workers_[0];

    if (book_move_ != MOVE_NONE) {
        info.best_move = book_move_;
        info.from_book = true;
        if (print_uci_) {
            std::lock_guard<std::mutex> output_lock(uci::output_mutex);
            std::cout << "info depth 0 score cp 0 nodes 0 time 0 pv " << pos.move_to_uci(book_move_) << "\n";
            std::cout << "bestmove " << pos.move_to_uci(book_move_) << "\n" << std::flush;
        }
        return info;
    }

    if (root_moves.empty()) {
        wait_for_release(limits);
        if (print_uci_) {
            std::lock_guard<std::mutex> output_lock(uci::output_mutex);
            std::cout << "bestmove 0000\n" << std::flush;
        }
        return info;
    }

    // Syzygy DTZ root probe (exact 50-move conversion; disabled when pondering/infinite/limited)
    if (try_dtz_ && !time_mgr_.should_stop_hard() && !external_stop_.load(std::memory_order_acquire)) {
        Move tb_move = MOVE_NONE;
        int tb_score = 0;
        if (syzygy::probe_root_dtz(pos, tb_move, tb_score)) {
            tb_hits_.fetch_add(1, std::memory_order_relaxed);
            info.best_move = tb_move;
            info.score = tb_score;
            info.depth = 1;
            info.nodes = 1;
            info.elapsed_ms = time_mgr_.elapsed_ms();
            if (print_uci_) {
                std::lock_guard<std::mutex> output_lock(uci::output_mutex);
                std::cout << "info depth 1 seldepth 1 ";
                format_score(tb_score, std::cout);
                std::cout << " nodes 1 nps 1 tbhits 1 time " << info.elapsed_ms
                          << " pv " << pos.move_to_uci(tb_move) << "\n";
                std::cout << "bestmove " << pos.move_to_uci(tb_move) << "\n" << std::flush;
            }
            return info;
        }
    }

    if (forced_reply_) {
        wait_for_release(limits);
        info.best_move = root_moves.moves[0];
        info.depth = 1;
        info.nodes = 1;
        info.elapsed_ms = time_mgr_.elapsed_ms();
        if (print_uci_) {
            std::lock_guard<std::mutex> output_lock(uci::output_mutex);
            std::cout << "info depth 1 seldepth 1 score cp 0 nodes 1 time " << info.elapsed_ms
                      << " pv " << pos.move_to_uci(info.best_move) << "\n";
            std::cout << "bestmove " << pos.move_to_uci(info.best_move) << "\n" << std::flush;
        }
        return info;
    }

    info.best_move = root_moves.moves[0];
    if (time_mgr_.should_stop_hard() || external_stop_.load(std::memory_order_acquire)) {
        // The clock may have expired between prepare_search and thread startup.
        // No helper dispatch, allocations or clock debt for a future increment.
        // Reuse a previous search's move only if it matches the legal list.
        TTEntry hint;
        if (time_mgr_.timed() && !limits.nodes && !limits.soft_nodes &&
            tt_.probe(pos.tt_key(main_worker.tablebase_pieces_), hint) && hint.move != MOVE_NONE &&
            std::find(root_moves.begin(), root_moves.end(), hint.move) != root_moves.end())
            info.best_move = hint.move;
        wait_for_release(limits);
        info.elapsed_ms = time_mgr_.elapsed_ms();
        if (print_uci_) {
            std::lock_guard<std::mutex> output_lock(uci::output_mutex);
            std::cout << "bestmove " << pos.move_to_uci(info.best_move) << "\n" << std::flush;
        }
        return info;
    }
    // In fixed-time analysis and explicit mate searches, reserve a small
    // bounded slice for an exact short proof. No proof search in datagen,
    // ordinary clock play, fixed-depth benchmarks or infinite analysis.
    if (!limits.infinite && !limits.nodes && !limits.soft_nodes && limits.depth == 0 &&
        (limits.mate > 0 || (limits.movetime >= 0 && !time_mgr_.is_clock_mode()))) {
        const int64_t budget = limits.mate > 0
            ? (time_mgr_.timed() ? time_mgr_.soft_limit_ms() / 8 : 100)
            : time_mgr_.hard_limit_ms() / 100;
        if (budget > 0) {
            const int target = limits.mate > 0 ? limits.mate : MateProof::MAX_MOVES;
            MateProof proof = prove_short_mate(pos, target, std::min<int64_t>(budget, 100),
                                                time_mgr_, external_stop_);
            main_worker.local_nodes_ += proof.nodes;
            if (proof.length) {
                main_worker.publish_nodes();
                info.best_move = proof.pv[0];
                info.nodes = proof.nodes;
                info.score = SCORE_MATE - proof.length;
                info.depth = info.seldepth = main_worker.seldepth_ = proof.length;
                main_worker.print_info(pos, info.depth, info.score, BOUND_EXACT, 1,
                                       proof.pv, proof.length);
                wait_for_release(limits);
                info.elapsed_ms = time_mgr_.elapsed_ms();
                if (print_uci_) {
                    std::lock_guard<std::mutex> output_lock(uci::output_mutex);
                    std::cout << "bestmove " << pos.move_to_uci(info.best_move) << "\n" << std::flush;
                }
                return info;
            }
        }
    }
    int max_depth = limits.depth > 0 ? std::min(limits.depth, MAX_PLY - 2) : MAX_PLY - 2;
    if (limits.mate > 0 && !time_mgr_.timed() && !limits.infinite && !limits.depth &&
        !limits.nodes && !limits.soft_nodes) {
        max_depth = 2 * std::min(limits.mate, (MAX_PLY - 2) / 2);
    }

    // RAII guard ensures persistent pool helpers finish before any shared state is read
    struct PoolWaitGuard {
        Searcher& owner;
        bool launched = false;
        explicit PoolWaitGuard(Searcher& s) : owner(s) {}
        void stop_and_wait() {
            if (launched) {
                owner.search_stop_.store(true, std::memory_order_release);
                {
                    std::unique_lock<std::mutex> lock(owner.pool_mtx_);
                    owner.done_cv_.wait(lock, [this]() { return owner.active_helpers_ == 0; });
                }
                launched = false;
            }
            owner.search_stop_.store(false, std::memory_order_release);
        }
        ~PoolWaitGuard() { stop_and_wait(); }
    } pool_guard(*this);

    if (active_threads > 1 && !external_stop_.load(std::memory_order_acquire)) {
        helpers_used_ = true;
        {
            std::lock_guard<std::mutex> lock(pool_mtx_);
            pool_root_pos_.set_helper_root(pos);
            pool_max_depth_ = max_depth;
            pool_active_threads_ = active_threads;
            active_helpers_ = active_threads - 1;
            ++pool_gen_;
            pool_guard.launched = true;
        }
        pool_cv_.notify_all();
    }

    NnueScopeGuard nnue_guard(pos, main_worker.nnue_state_);
    const bool previous_game_move = prev_search_score_ != SCORE_NONE && pos.follows_root(prev_root_);
    int prev_score = 0;
    Move prev_best = MOVE_NONE;
    int stable_depths = 0;

    for (int depth = 1; depth <= max_depth && !main_worker.is_stopped(); ++depth) {
        main_worker.root_depth_ = depth;
        const uint64_t iter_start_nodes = main_worker.local_nodes_;
        effort_.count = 0;

        int alpha = -SCORE_INFINITE;
        int beta  =  SCORE_INFINITE;
        int delta = 25;
        bool use_aspiration = (depth >= 5 && std::abs(prev_score) < 25000);

        if (use_aspiration) {
            alpha = std::max(-SCORE_INFINITE, prev_score - delta);
            beta  = std::min( SCORE_INFINITE, prev_score + delta);
        }

        int score = 0;
        while (true) {
            main_worker.seldepth_ = 0;
            score = main_worker.alphabeta(pos, alpha, beta, depth, 0, false, false);

            if (main_worker.is_stopped()) break;

            if (use_aspiration && score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INFINITE, score - delta);
                delta += delta / 2;
                if (delta > 500) alpha = -SCORE_INFINITE;
                continue;
            }
            if (use_aspiration && score >= beta) {
                beta = std::min(SCORE_INFINITE, score + delta);
                delta += delta / 2;
                if (delta > 500) beta = SCORE_INFINITE;
                continue;
            }
            break;
        }

        main_worker.publish_nodes();
        if (main_worker.is_stopped()) break;

        Move iter_best = main_worker.pv_length_[0] > 0 ? main_worker.pv_table_[0] : info.best_move;
        bool changed = (iter_best != prev_best);
        if (changed) stable_depths = 0;
        else ++stable_depths;
        int score_drop_iter = (depth > 1 && std::abs(score) < SCORE_TB_WIN_IN_MAX_PLY &&
                               std::abs(prev_score) < SCORE_TB_WIN_IN_MAX_PLY)
                              ? (prev_score - score) : 0;
        int score_drop_prev_search = (previous_game_move &&
                                      std::abs(score) < SCORE_TB_WIN_IN_MAX_PLY)
                                     ? (prev_search_score_ - score) : 0;

        prev_best = iter_best;
        prev_score = score;

        info.best_move = iter_best;
        info.score = score;
        info.depth = depth;
        info.seldepth = main_worker.seldepth_;
        info.nodes = total_nodes(active_threads);
        info.elapsed_ms = time_mgr_.elapsed_ms();

        main_worker.completed_depth_ = depth;
        main_worker.completed_seldepth_ = main_worker.seldepth_;
        main_worker.completed_score_ = score;
        main_worker.completed_best_move_ = iter_best;
        main_worker.completed_pv_len_ = std::min(main_worker.pv_length_[0], MAX_PLY);
        if (main_worker.completed_pv_len_ > 0) {
            std::memcpy(main_worker.completed_pv_, main_worker.pv_table_,
                        static_cast<size_t>(main_worker.completed_pv_len_) * sizeof(Move));
        }

        main_worker.print_info(pos, depth, score, BOUND_EXACT, active_threads, nullptr, -1, analysis);

        if (limits.mate > 0 && score >= SCORE_MATE_IN_MAX_PLY) {
            int plies = SCORE_MATE - score;
            if ((plies + 1) / 2 <= limits.mate) break;
        }

        const uint64_t iter_nodes = main_worker.local_nodes_ - iter_start_nodes;
        double node_share = 0.0;
        if (time_mgr_.is_clock_mode() && iter_nodes > 0 && iter_best != MOVE_NONE) {
            uint64_t best_nodes = effort_.for_move(iter_best);
            node_share = static_cast<double>(best_nodes) / static_cast<double>(iter_nodes);
        }

        if (time_mgr_.should_stop_soft(depth, changed, stable_depths, score_drop_iter,
                                       score_drop_prev_search, node_share)) break;
        if (time_mgr_.node_limit() > 0 && main_worker.local_nodes_ >= time_mgr_.node_limit()) break;
        if (limits.soft_nodes > 0 && main_worker.local_nodes_ >= limits.soft_nodes) break;
    }

    // Release the helpers even when a ponder/depth search must wait for
    // permission to publish its completed result.
    pool_guard.stop_and_wait();

    wait_for_release(limits);

    main_worker.publish_nodes();
    info.nodes = total_nodes(active_threads);
    info.elapsed_ms = time_mgr_.elapsed_ms();

    int winning_idx = 0;
    if (active_threads > 1 && limits.mate == 0) {
        const int best_idx = select_worker(active_threads);
        const SearchWorker& winner = *workers_[best_idx];
        if (best_idx && movegen::is_legal(pos, winner.completed_best_move_)) {
            winning_idx = best_idx;
            info.best_move = winner.completed_best_move_;
            info.score = winner.completed_score_;
            info.depth = winner.completed_depth_;
            info.seldepth = winner.completed_seldepth_;
            winner.print_info(pos, info.depth, info.score, BOUND_EXACT, active_threads,
                              winner.completed_pv_, winner.completed_pv_len_);
        }
    }

    // Defense-in-depth legality guard before emitting bestmove
    if (info.best_move == MOVE_NONE || !movegen::is_legal(pos, info.best_move)) {
        info.best_move = root_moves.moves[0];
        winning_idx = -1;
    }

    prev_root_ = pos.hash();
    if (info.depth > 0 && std::abs(info.score) < SCORE_TB_WIN_IN_MAX_PLY) {
        prev_search_score_ = info.score;
    } else {
        prev_search_score_ = SCORE_NONE;
    }

    if (print_uci_) {
        std::lock_guard<std::mutex> output_lock(uci::output_mutex);
        if (!analysis || !analysis->sent) {
            const auto& winner = *workers_[std::max(0, winning_idx)];
            std::cout << "bestmove " << format_reply(pos, info.best_move, winner.completed_pv_,
                winning_idx >= 0 ? winner.completed_pv_len_ : 0) << "\n" << std::flush;
            if (analysis) analysis->sent = true;
        }
    }
    return info;
}

} // namespace nekochess
