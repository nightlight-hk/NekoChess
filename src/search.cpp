#include "search.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "syzygy.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

namespace nekochess {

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

constexpr int MVV_VALUES[PIECE_TYPE_NB + 1] = {
    100, 320, 330, 500, 900, 20000, 0
};

int g_lmr_table[64][64];

constexpr int HISTORY_MAX = 16384;

inline void update_i16_gravity(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    int v = static_cast<int>(entry);
    v += clamped - (v * std::abs(clamped)) / HISTORY_MAX;
    entry = static_cast<int16_t>(std::clamp(v, -HISTORY_MAX, HISTORY_MAX));
}

inline void update_int_gravity(int& entry, int bonus) {
    int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    entry += clamped - (entry * std::abs(clamped)) / HISTORY_MAX;
}

inline int history_bonus(int depth) {
    return std::min(150 * depth - 100, 1500);
}

Bitboard least_valuable_attacker(const Board& pos, Bitboard attackers, Color side, PieceType& out_pt) {
    for (int pt = PAWN; pt <= KING; ++pt) {
        Bitboard subset = attackers & pos.pieces(side, static_cast<PieceType>(pt));
        if (subset) {
            out_pt = static_cast<PieceType>(pt);
            return subset & (0ULL - subset);
        }
    }
    out_pt = PT_NONE;
    return 0;
}

void pick_next(movegen::MoveList& list, int* scores, int idx) {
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

void format_score(int score, std::ostream& os) {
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

struct MovePicker {
    const Board& pos;
    Move tt_move;
    Move k1;
    Move k2;
    Move cm;
    const int (*history)[SQUARE_NB][SQUARE_NB];
    const ContHistTable* conthist;
    const int16_t (*caphist)[SQUARE_NB][PIECE_TYPE_NB];
    const Move* move_stack;
    const Piece* piece_stack;
    int ply;
    bool in_check;

    PickStage stage;
    movegen::MoveList list;
    int scores[256];
    int idx = 0;

    Move bad_noisy[128];
    int bad_count = 0;
    int bad_idx = 0;

    MovePicker(const Board& p, Move tt, Move killer1, Move killer2, Move counter,
               const int (*hist)[SQUARE_NB][SQUARE_NB],
               const ContHistTable* ch,
               const int16_t (*cap_h)[SQUARE_NB][PIECE_TYPE_NB],
               const Move* mstack, const Piece* pstack, int pl, bool chk)
        : pos(p), tt_move(tt), k1(killer1), k2(killer2), cm(counter),
          history(hist), conthist(ch), caphist(cap_h),
          move_stack(mstack), piece_stack(pstack), ply(pl),
          in_check(chk), stage(STAGE_TT) {}

    bool is_special_quiet(Move m) const {
        return m == tt_move || m == k1 || m == k2 || m == cm;
    }

    int score_quiet(Color stm, Move m) const {
        Square from = from_sq(m);
        Square to = to_sq(m);
        int s = history[stm][from][to];
        Piece p = pos.piece_on(from);
        if (conthist != nullptr && p < PIECE_NB) {
            if (ply >= 1 && move_stack[ply - 1] != MOVE_NONE && piece_stack[ply - 1] < PIECE_NB) {
                s += conthist->table[piece_stack[ply - 1]][to_sq(move_stack[ply - 1])][p][to];
            }
            if (ply >= 2 && move_stack[ply - 2] != MOVE_NONE && piece_stack[ply - 2] < PIECE_NB) {
                s += conthist->table[piece_stack[ply - 2]][to_sq(move_stack[ply - 2])][p][to];
            }
        }
        return s;
    }

    int score_noisy(Move m) const {
        Piece attacker_p = pos.piece_on(from_sq(m));
        PieceType attacker = type_of(attacker_p);
        PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
        int s = MVV_VALUES[victim] * 64 - MVV_VALUES[attacker];
        if (is_promotion(m)) s += MVV_VALUES[promo_piece_type(m)] * 64;
        if (caphist != nullptr && attacker_p < PIECE_NB && victim < PIECE_TYPE_NB) {
            s += caphist[attacker_p][to_sq(m)][victim];
        }
        return s;
    }

    Move next() {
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
                    for (int i = 0; i < list.count; ++i) {
                        Move m = list.moves[i];
                        if (m == tt_move) {
                            scores[i] = -2000000;
                        } else if (is_capture(m) || is_promotion(m)) {
                            scores[i] = 100000 + score_noisy(m);
                        } else {
                            scores[i] = score_quiet(pos.side_to_move(), m);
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
                    movegen::generate_noisy(pos, list);
                    for (int i = 0; i < list.count; ++i) {
                        Move m = list.moves[i];
                        scores[i] = (m == tt_move) ? -2000000 : score_noisy(m);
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
                        if (bad_count < 128) bad_noisy[bad_count++] = m;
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
                    movegen::generate_quiets(pos, list);
                    {
                        Color stm = pos.side_to_move();
                        for (int i = 0; i < list.count; ++i) {
                            scores[i] = score_quiet(stm, list.moves[i]);
                        }
                    }
                    idx = 0;
                    stage = STAGE_QUIETS;
                    break;

                case STAGE_QUIETS:
                    while (idx < list.count) {
                        pick_next(list, scores, idx);
                        Move m = list.moves[idx++];
                        if (!is_special_quiet(m)) return m;
                    }
                    bad_idx = 0;
                    stage = STAGE_BAD_NOISY;
                    break;

                case STAGE_BAD_NOISY:
                    if (bad_idx < bad_count) {
                        return bad_noisy[bad_idx++];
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
    NnueScopeGuard(Board& board, nnue::State* worker_state)
        : b(board), prev(board.nnue_state()) {
        if (nnue::is_loaded() && worker_state != nullptr) {
            worker_state->reset(b, *nnue::current_network());
            b.attach_nnue(worker_state);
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

SearchWorker::SearchWorker(Searcher& owner, int thread_id)
    : owner_(owner),
      thread_id_(thread_id),
      nnue_state_(std::make_unique<nnue::State>()),
      conthist_(std::make_unique<ContHistTable>()) {
    clear_heuristics();
}

SearchWorker::~SearchWorker() = default;

void SearchWorker::clear_heuristics() {
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(countermoves_, 0, sizeof(countermoves_));
    std::memset(history_, 0, sizeof(history_));
    std::memset(caphist_, 0, sizeof(caphist_));
    std::memset(pawn_corr_, 0, sizeof(pawn_corr_));
    std::memset(nonpawn_corr_, 0, sizeof(nonpawn_corr_));
    if (conthist_) std::memset(conthist_.get(), 0, sizeof(ContHistTable));
    std::memset(move_stack_, 0, sizeof(move_stack_));
    std::fill_n(piece_stack_, MAX_PLY, NO_PIECE);
    std::fill_n(eval_stack_, MAX_PLY, SCORE_NONE);
    std::memset(pv_table_, 0, sizeof(pv_table_));
    std::memset(pv_length_, 0, sizeof(pv_length_));
    std::memset(root_move_nodes_, 0, sizeof(root_move_nodes_));
    reset_for_search();
}

void SearchWorker::reset_for_search() {
    local_nodes_ = 0;
    poll_mask_ = 2047ULL;
    published_nodes_.store(0, std::memory_order_relaxed);
    seldepth_ = 0;
    nmp_min_ply_ = 0;
    root_depth_ = 0;
    internal_stop_ = false;
    completed_depth_ = 0;
    completed_score_ = 0;
    completed_best_move_ = MOVE_NONE;
    completed_pv_len_ = 0;
    std::memset(completed_pv_, 0, sizeof(completed_pv_));
    std::memset(root_move_nodes_, 0, sizeof(root_move_nodes_));
}

bool SearchWorker::is_stopped() const {
    return internal_stop_ || owner_.is_helper_stopped();
}

bool SearchWorker::try_count_node() {
    if (thread_id_ == 0) {
        uint64_t nlim = owner_.time_mgr_.node_limit();
        if (nlim > 0 && local_nodes_ >= nlim) {
            internal_stop_ = true;
            return false;
        }
    }
    ++local_nodes_;
    if ((local_nodes_ & 255ULL) == 0) {
        publish_nodes();
    }
    return true;
}

void SearchWorker::check_time() {
    if (thread_id_ == 0) {
        uint64_t nlim = owner_.time_mgr_.node_limit();
        if (nlim > 0 && local_nodes_ >= nlim) {
            internal_stop_ = true;
            return;
        }
    }
    int64_t rem_hard = owner_.time_mgr_.remaining_hard_ms();
    poll_mask_ = (rem_hard < 100) ? 255ULL : 2047ULL;
    if (rem_hard <= 0) {
        internal_stop_ = true;
    }
}

int SearchWorker::get_quiet_history(Color stm, Move m, Piece p, int ply) const {
    Square from = from_sq(m);
    Square to = to_sq(m);
    int h = history_[stm][from][to];
    if (conthist_ && p < PIECE_NB) {
        if (ply >= 1 && move_stack_[ply - 1] != MOVE_NONE && piece_stack_[ply - 1] < PIECE_NB) {
            h += conthist_->table[piece_stack_[ply - 1]][to_sq(move_stack_[ply - 1])][p][to];
        }
        if (ply >= 2 && move_stack_[ply - 2] != MOVE_NONE && piece_stack_[ply - 2] < PIECE_NB) {
            h += conthist_->table[piece_stack_[ply - 2]][to_sq(move_stack_[ply - 2])][p][to];
        }
    }
    return h;
}

void SearchWorker::update_quiet_history(Color stm, Move m, Piece p, int ply, int bonus) {
    Square from = from_sq(m);
    Square to = to_sq(m);
    update_int_gravity(history_[stm][from][to], bonus);
    if (conthist_ && p < PIECE_NB) {
        if (ply >= 1 && move_stack_[ply - 1] != MOVE_NONE && piece_stack_[ply - 1] < PIECE_NB) {
            update_i16_gravity(conthist_->table[piece_stack_[ply - 1]][to_sq(move_stack_[ply - 1])][p][to], bonus);
        }
        if (ply >= 2 && move_stack_[ply - 2] != MOVE_NONE && piece_stack_[ply - 2] < PIECE_NB) {
            update_i16_gravity(conthist_->table[piece_stack_[ply - 2]][to_sq(move_stack_[ply - 2])][p][to], bonus);
        }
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
    const Color stm = pos.side_to_move();
    const int c = pawn_corr_[stm][pos.pawn_key() & (CORR_SIZE - 1)] * 2
                + nonpawn_corr_[stm][WHITE][pos.nonpawn_key(WHITE) & (CORR_SIZE - 1)]
                + nonpawn_corr_[stm][BLACK][pos.nonpawn_key(BLACK) & (CORR_SIZE - 1)];
    v += c / (4 * CORR_GRAIN);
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
    update_entry(pawn_corr_[stm][pos.pawn_key() & (CORR_SIZE - 1)]);
    update_entry(nonpawn_corr_[stm][WHITE][pos.nonpawn_key(WHITE) & (CORR_SIZE - 1)]);
    update_entry(nonpawn_corr_[stm][BLACK][pos.nonpawn_key(BLACK) & (CORR_SIZE - 1)]);
}

void SearchWorker::update_pv(int ply, Move m) {
    pv_table_[ply][0] = m;
    for (int i = 0; i < pv_length_[ply + 1]; ++i) {
        pv_table_[ply][i + 1] = pv_table_[ply + 1][i];
    }
    pv_length_[ply] = pv_length_[ply + 1] + 1;
}

void SearchWorker::print_info(const Board& pos, int depth, int score, int bound_flag,
                              int active_threads, const Move* override_pv, int override_pv_len) const {
    if (!owner_.print_uci_) return;
    int64_t elapsed = std::max<int64_t>(1, owner_.time_mgr_.elapsed_ms());
    uint64_t nodes = owner_.total_nodes(active_threads);
    uint64_t nps = (nodes * 1000ULL) / static_cast<uint64_t>(elapsed);

    std::cout << "info depth " << depth
              << " seldepth " << seldepth_ << " ";
    format_score(score, std::cout);
    if (bound_flag == BOUND_LOWER) std::cout << " lowerbound";
    else if (bound_flag == BOUND_UPPER) std::cout << " upperbound";

    std::cout << " nodes " << nodes
              << " nps " << nps
              << " hashfull " << owner_.tt_.hashfull();
    if (syzygy::max_pieces() > 0) {
        std::cout << " tbhits " << owner_.tb_hits_.load(std::memory_order_relaxed);
    }
    std::cout << " time " << owner_.time_mgr_.elapsed_ms()
              << " pv";

    Board copy = pos;
    copy.attach_nnue(nullptr);
    const Move* pv = (override_pv != nullptr) ? override_pv : pv_table_[0];
    const int len = (override_pv_len >= 0) ? override_pv_len : pv_length_[0];
    for (int i = 0; i < len; ++i) {
        Move m = pv[i];
        if (m == MOVE_NONE) break;
        std::cout << " " << copy.move_to_uci(m);
        copy.make_move(m);
    }
    std::cout << "\n" << std::flush;
}

int SearchWorker::qsearch(Board& pos, int alpha, int beta, int ply) {
    if (ply > seldepth_) seldepth_ = ply;

    if ((local_nodes_ & poll_mask_) == 0) {
        check_time();
        if (is_stopped()) return 0;
    }

    const bool is_pv = (beta - alpha > 1);
    const bool in_check = pos.in_check();
    const bool is_draw_state = (pos.halfmove_clock() >= 100 ||
                                pos.is_repetition(ply) ||
                                pos.is_insufficient_material());

    // Unified terminal & draw handling BEFORE TT probe and stand pat
    if (in_check) {
        if (!movegen::has_legal_move(pos)) return -SCORE_MATE + ply;
        if (is_draw_state) return 0;
    } else {
        if (is_draw_state) return 0;
        if (!movegen::has_legal_move(pos)) return 0; // Stalemate
    }

    if (ply >= MAX_PLY - 1) return eval::evaluate(pos);

    const Key key = pos.tt_key();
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

    if (!in_check) {
        raw_static_eval = (tt_hit && tte.static_eval != SCORE_NONE) ? static_cast<int>(tte.static_eval)
                                                                    : eval::evaluate(pos);
        static_eval = adjust_eval(pos, raw_static_eval);
        if (static_eval >= beta) return static_eval;
        if (static_eval > alpha) alpha = static_eval;
        best_score = static_eval;
    }

    movegen::MoveList list;
    movegen::generate_noisy(pos, list);

    int scores[256];
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (m == tt_move) {
            scores[i] = 2000000;
        } else if (is_capture(m) || is_promotion(m)) {
            Piece att_p = pos.piece_on(from_sq(m));
            PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
            PieceType attacker = type_of(att_p);
            scores[i] = MVV_VALUES[victim] * 64 - MVV_VALUES[attacker];
            if (is_promotion(m)) scores[i] += MVV_VALUES[promo_piece_type(m)] * 64;
            if (att_p < PIECE_NB && victim < PIECE_TYPE_NB) {
                scores[i] += caphist_[att_p][to_sq(m)][victim];
            }
        } else {
            scores[i] = -1000;
        }
    }

    Move best_move = MOVE_NONE;

    for (int i = 0; i < list.count; ++i) {
        pick_next(list, scores, i);
        Move m = list.moves[i];

        if (!in_check) {
            if (!is_promotion(m) && static_eval != SCORE_NONE) {
                PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
                if (static_eval + SEE_VALUES[victim] + 200 < alpha && !pos.gives_check(m)) continue;
            }
            if (!Searcher::see_ge(pos, m, 0) && !pos.gives_check(m)) continue;
        }

        if (!try_count_node()) return 0;
        pos.make_move(m);
        owner_.tt_.prefetch(pos.tt_key());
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

    if ((local_nodes_ & poll_mask_) == 0) {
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
        return qsearch(pos, alpha, beta, ply);
    }

    const Key key = pos.tt_key();

    // TT Probe (disabled for score cutoff during NMP verification or singular exclusion)
    TTEntry tte{};
    Move tt_move = MOVE_NONE;
    int tt_score = SCORE_NONE;
    bool tt_hit = !is_excluded && owner_.tt_.probe(key, tte);
    bool tt_pv = is_pv || (tt_hit && tte.tt_pv());
    if (tt_hit) {
        tt_move = tte.move;
        tt_score = TranspositionTable::score_from_tt(tte.score, ply);
        if (!is_pv && !verifying && static_cast<int>(tte.depth) >= depth) {
            Bound b = tte.bound();
            if (b == BOUND_EXACT ||
                (b == BOUND_LOWER && tt_score >= beta) ||
                (b == BOUND_UPPER && tt_score <= alpha)) {
                return tt_score;
            }
        }
    }

    // Syzygy WDL probing (only with no castling rights and halfmove_clock == 0)
    if (!is_root && !is_excluded && depth >= owner_.syzygy_probe_depth_ &&
        syzygy::max_pieces() >= 3 &&
        pos.castling_rights() == 0 && pos.halfmove_clock() == 0 &&
        bitboard::popcount(pos.occupied()) <= syzygy::max_pieces()) {
        int wdl = 0;
        if (syzygy::probe_wdl(pos, wdl)) {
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
        if (!is_excluded) {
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
    } else if (!is_excluded) {
        eval_stack_[ply] = SCORE_NONE;
    }

    // Pruning techniques (non-PV, not in check, not verifying NMP, not singular-excluded)
    if (!is_pv && !in_check && !verifying && !is_excluded && std::abs(beta) < SCORE_TB_WIN_IN_MAX_PLY) {
        // Reverse Futility Pruning (RFP) — tighter when improving, never looser than baseline 85*d
        if (depth <= 7 && eval - (85 - 15 * (improving ? 1 : 0)) * depth >= beta) {
            if (!movegen::has_legal_move(pos)) return 0;
            return eval;
        }

        // Razoring (confirm with qsearch at low depth)
        if (depth <= 2 && eval + 350 + 180 * depth < alpha) {
            if (!movegen::has_legal_move(pos)) return 0;
            int rz = qsearch(pos, alpha, alpha + 1, ply);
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
            owner_.tt_.prefetch(pos.tt_key());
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
                        return (score >= SCORE_MATE_IN_MAX_PLY) ? beta : score;
                    }
                } else {
                    return (score >= SCORE_MATE_IN_MAX_PLY) ? beta : score;
                }
            }
        }

        // ProbCut (shallow capture confirmation above beta + margin)
        if (depth >= 5) {
            const int pc_beta = std::min(beta + 180, SCORE_TB_WIN_IN_MAX_PLY - 1);
            if (!(tt_hit && static_cast<int>(tte.depth) >= depth - 3 && tt_score < pc_beta)) {
                movegen::MoveList pc_list;
                movegen::generate_noisy(pos, pc_list);
                int pc_scores[256];
                for (int i = 0; i < pc_list.count; ++i) {
                    Move pm = pc_list.moves[i];
                    Piece att_p = pos.piece_on(from_sq(pm));
                    PieceType victim = is_enpassant(pm) ? PAWN : type_of(pos.piece_on(to_sq(pm)));
                    PieceType attacker = type_of(att_p);
                    int s = MVV_VALUES[victim] * 64 - MVV_VALUES[attacker];
                    if (is_promotion(pm)) s += MVV_VALUES[promo_piece_type(pm)] * 64;
                    if (att_p < PIECE_NB && victim < PIECE_TYPE_NB) {
                        s += caphist_[att_p][to_sq(pm)][victim];
                    }
                    pc_scores[i] = s;
                }
                const int see_thresh = pc_beta - static_eval;
                for (int i = 0; i < pc_list.count; ++i) {
                    pick_next(pc_list, pc_scores, i);
                    Move pm = pc_list.moves[i];
                    if (!Searcher::see_ge(pos, pm, see_thresh)) continue;
                    if (!try_count_node()) return 0;
                    move_stack_[ply] = pm;
                    piece_stack_[ply] = pos.piece_on(from_sq(pm));
                    pos.make_move(pm);
                    owner_.tt_.prefetch(pos.tt_key());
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
    Move cm = (prev_move != MOVE_NONE) ? countermoves_[~pos.side_to_move()][from_sq(prev_move)][to_sq(prev_move)] : MOVE_NONE;

    MovePicker picker(pos, tt_move, k1, k2, cm, history_, conthist_.get(), caphist_,
                      move_stack_, piece_stack_, ply, in_check);

    int orig_alpha = alpha;
    int best_score = -SCORE_INFINITE;
    Move best_move = MOVE_NONE;
    int legal_moves_seen = 0;
    int moves_searched = 0;
    int quiets_tried = 0;
    Move quiet_moves[256];
    Piece quiet_pieces[256];
    int quiet_count = 0;
    Move noisy_moves[128];
    Piece noisy_attackers[128];
    PieceType noisy_victims[128];
    int noisy_count = 0;

    Move m;
    while ((m = picker.next()) != MOVE_NONE) {
        if (m == excluded_move) continue;
        ++legal_moves_seen;

        bool noisy = is_capture(m) || is_promotion(m);
        Piece moved_p = pos.piece_on(from_sq(m));
        PieceType cap_victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
        int qh = noisy ? 0 : get_quiet_history(pos.side_to_move(), m, moved_p, ply);

        const int lmp_div = (has_prev_eval && !improving) ? 2 : 1;
        const int lmp_limit = (5 + depth * depth) / lmp_div;
        const bool need_check = !noisy && !in_check &&
            ((depth >= 3 && moves_searched >= (is_pv ? 4 : 3)) ||
             (!is_root && !is_pv && best_score > SCORE_MATED_IN_MAX_PLY &&
              ((depth <= 4 && quiets_tried >= lmp_limit) ||
               (depth <= 2 && eval + 150 * depth <= alpha) ||
               (ply >= 2 && depth <= 2 && qh < -4000 * depth))));
        bool gives_chk = need_check && pos.gives_check(m);

        // Quiet pruning at non-PV, non-check, non-mate nodes
        if (!is_root && !is_pv && !in_check && !gives_chk && !noisy &&
            best_score > SCORE_MATED_IN_MAX_PLY) {
            if (depth <= 4 && quiets_tried >= lmp_limit) continue;
            if (depth <= 2 && eval + 150 * depth <= alpha) continue;
            if (ply >= 2 && depth <= 2 && qh < -4000 * depth) continue;
        }

        // Singular Extensions on deep, recent, lower/exact TT move
        int extension = 0;
        if (!is_root && !is_excluded && !verifying && !in_check && depth >= 8 && ply < max_ext_ply &&
            m == tt_move && tt_hit &&
            static_cast<int>(tte.depth) >= depth - 3 &&
            (tte.bound() == BOUND_LOWER || tte.bound() == BOUND_EXACT) &&
            std::abs(tt_score) < SCORE_TB_WIN_IN_MAX_PLY) {
            int s_beta = std::max(-SCORE_MATE + 1, tt_score - 2 * depth);
            int s_depth = (depth - 1) / 2;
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
        owner_.tt_.prefetch(pos.tt_key());

        int score;
        if (moves_searched == 0) {
            score = -alphabeta(pos, -beta, -alpha, new_depth, ply + 1, is_pv ? false : !cutnode, true);
        } else {
            // Late Move Reductions (LMR) indexed by moves_searched
            int r = 0;
            if (depth >= 3 && moves_searched >= (is_pv ? 4 : 3) && !noisy && !in_check && !gives_chk) {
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
            if (score > alpha && r > 0) {
                score = -alphabeta(pos, -alpha - 1, -alpha, new_depth, ply + 1, !cutnode, true);
            }

            // Full-window PV re-search if zero-window failed high
            if (score > alpha && (is_pv || is_root)) {
                score = -alphabeta(pos, -beta, -alpha, new_depth, ply + 1, false, true);
            }
        }

        pos.unmake_move();

        if (is_root && thread_id_ == 0 && !is_excluded) {
            root_move_nodes_[from_sq(m)][to_sq(m)] += (local_nodes_ - nodes_before);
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
                            countermoves_[~stm][from_sq(prev_move)][to_sq(prev_move)] = m;
                        }
                        update_quiet_history(stm, m, moved_p, ply, bonus);
                        for (int q = 0; q < quiet_count; ++q) {
                            update_quiet_history(stm, quiet_moves[q], quiet_pieces[q], ply, -bonus);
                        }
                    } else {
                        update_capture_history(moved_p, to_sq(m), cap_victim, bonus);
                        for (int n = 0; n < noisy_count; ++n) {
                            update_capture_history(noisy_attackers[n], to_sq(noisy_moves[n]), noisy_victims[n], -bonus);
                        }
                    }
                    break;
                }
            }
        }

        if (!noisy) {
            ++quiets_tried;
            quiet_moves[quiet_count] = m;
            quiet_pieces[quiet_count] = moved_p;
            ++quiet_count;
        } else if (noisy_count < 128) {
            noisy_moves[noisy_count] = m;
            noisy_attackers[noisy_count] = moved_p;
            noisy_victims[noisy_count] = cap_victim;
            ++noisy_count;
        }
    }

    if (legal_moves_seen == 0) {
        return is_excluded ? alpha : (in_check ? (-SCORE_MATE + ply) : 0);
    }

    if (!is_excluded) {
        Bound bound = (best_score >= beta) ? BOUND_LOWER :
                      (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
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

void SearchWorker::run_helper(Board pos, int max_depth) {
    NnueScopeGuard nnue_guard(pos, nnue_state_.get());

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
            completed_score_ = score;
            completed_best_move_ = pv_table_[0][0];
            completed_pv_len_ = std::min(pv_length_[0], MAX_PLY);
            std::memcpy(completed_pv_, pv_table_[0], static_cast<size_t>(completed_pv_len_) * sizeof(Move));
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

Searcher::Searcher() {
    tt_.resize(128);
    workers_.push_back(std::make_unique<SearchWorker>(*this, 0));
    clear();
}

Searcher::~Searcher() {
    stop_pool();
}

void Searcher::helper_loop(int worker_idx, uint64_t initial_gen) {
    uint64_t seen_gen = initial_gen;
    while (true) {
        Board hpos;
        int max_d = 0;
        {
            std::unique_lock<std::mutex> lock(pool_mtx_);
            pool_cv_.wait(lock, [this, seen_gen]() {
                return pool_shutdown_ || pool_gen_ != seen_gen;
            });
            if (pool_shutdown_) break;
            hpos = pool_root_pos_;
            max_d = pool_max_depth_;
            seen_gen = pool_gen_;
        }

        workers_[worker_idx]->run_helper(std::move(hpos), max_d);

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
    num_threads_ = n;
    workers_.clear();
    workers_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        workers_.push_back(std::make_unique<SearchWorker>(*this, i));
    }
    if (n > 1) {
        uint64_t start_gen = 0;
        {
            std::lock_guard<std::mutex> lock(pool_mtx_);
            start_gen = pool_gen_;
        }
        helper_threads_.reserve(static_cast<size_t>(n - 1));
        for (int i = 1; i < n; ++i) {
            helper_threads_.emplace_back([this, i, start_gen]() { helper_loop(i, start_gen); });
        }
    }
}

void Searcher::clear() {
    search_stop_.store(false, std::memory_order_release);
    prev_search_score_ = SCORE_NONE;
    tt_.clear();
    for (auto& w : workers_) {
        w->clear_heuristics();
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

    Bitboard attackers = pos.attackers_to(to, occ) & occ;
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

void Searcher::prepare_search(const Board& pos, const SearchLimits& limits) {
    std::lock_guard<std::mutex> lock(stop_mtx_);
    external_stop_.store(false, std::memory_order_release);
    search_stop_.store(false, std::memory_order_release);
    const int game_ply = std::max(0, (pos.fullmove_number() - 1) * 2 + (pos.side_to_move() == BLACK ? 1 : 0));
    time_mgr_.start(limits, pos.side_to_move(), game_ply, move_overhead_ms_, ponder_enabled_);
    time_prepared_ = true;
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

uint64_t Searcher::total_nodes(int active_threads) const {
    uint64_t sum = 0;
    int limit = std::min(active_threads, static_cast<int>(workers_.size()));
    for (int i = 0; i < limit; ++i) {
        sum += workers_[i]->published_nodes_.load(std::memory_order_relaxed);
    }
    return sum;
}

int Searcher::qsearch(Board& pos, int alpha, int beta, int ply) {
    return workers_[0]->qsearch(pos, alpha, beta, ply);
}

int Searcher::alphabeta(Board& pos, int alpha, int beta, int depth, int ply,
                        bool cutnode, bool allow_null, bool verifying,
                        Move excluded_move) {
    return workers_[0]->alphabeta(pos, alpha, beta, depth, ply, cutnode, allow_null, verifying, excluded_move);
}

SearchInfo Searcher::search(Board& pos, const SearchLimits& limits, bool print_uci) {
    SearchInfo info;
    {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        if (!time_prepared_) {
            search_stop_.store(false, std::memory_order_release);
            const int game_ply = std::max(0, (pos.fullmove_number() - 1) * 2 + (pos.side_to_move() == BLACK ? 1 : 0));
            time_mgr_.start(limits, pos.side_to_move(), game_ply, move_overhead_ms_, ponder_enabled_);
        }
        time_prepared_ = false;
    }
    tb_hits_.store(0, std::memory_order_relaxed);
    print_uci_ = print_uci;
    tt_.new_search();

    // Enforce single-thread search for exact node limits and deterministic datagen
    const int active_threads = (limits.nodes > 0 || limits.soft_nodes > 0) ? 1 : num_threads_;
    for (int i = 0; i < active_threads; ++i) {
        workers_[i]->reset_for_search();
    }

    // Prepare detached copy of root position for helpers BEFORE attaching worker 0 NNUE
    Board detached_root = pos;
    detached_root.attach_nnue(nullptr);

    SearchWorker& main_worker = *workers_[0];
    NnueScopeGuard nnue_guard(pos, main_worker.nnue_state_.get());

    // Polyglot opening book probe (0 ms reply for moves 1-8; disabled while pondering or node-limited)
    if (own_book_ && book_.is_loaded() && !limits.infinite && !limits.ponder && limits.depth == 0 &&
        limits.nodes == 0 && limits.soft_nodes == 0) {
        Move bm = book_.probe(pos, 8, false);
        if (bm != MOVE_NONE) {
            info.best_move = bm;
            info.from_book = true;
            if (print_uci_) {
                std::cout << "info depth 0 score cp 0 nodes 0 time 0 pv " << pos.move_to_uci(bm) << "\n";
                std::cout << "bestmove " << pos.move_to_uci(bm) << "\n" << std::flush;
            }
            return info;
        }
    }

    movegen::MoveList root_moves;
    movegen::generate_legal(pos, root_moves);
    if (root_moves.empty()) {
        if (print_uci_) {
            std::cout << "bestmove 0000\n" << std::flush;
        }
        return info;
    }

    // Syzygy DTZ root probe (exact 50-move conversion; disabled when pondering/infinite/limited)
    if (!limits.ponder && !limits.infinite && limits.depth == 0 &&
        limits.nodes == 0 && limits.soft_nodes == 0 &&
        syzygy::max_pieces() >= 3 && pos.castling_rights() == 0 &&
        bitboard::popcount(pos.occupied()) <= syzygy::max_pieces()) {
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
                std::cout << "info depth 1 seldepth 1 ";
                format_score(tb_score, std::cout);
                std::cout << " nodes 1 nps 1 tbhits 1 time " << info.elapsed_ms
                          << " pv " << pos.move_to_uci(tb_move) << "\n";
                std::cout << "bestmove " << pos.move_to_uci(tb_move) << "\n" << std::flush;
            }
            return info;
        }
    }

    if (root_moves.count == 1 && time_mgr_.is_clock_mode() && !limits.ponder) {
        info.best_move = root_moves.moves[0];
        info.depth = 1;
        info.nodes = 1;
        info.elapsed_ms = time_mgr_.elapsed_ms();
        if (print_uci_) {
            std::cout << "info depth 1 seldepth 1 score cp 0 nodes 1 time " << info.elapsed_ms
                      << " pv " << pos.move_to_uci(info.best_move) << "\n";
            std::cout << "bestmove " << pos.move_to_uci(info.best_move) << "\n" << std::flush;
        }
        return info;
    }

    info.best_move = root_moves.moves[0];
    const int max_depth = (limits.depth > 0) ? std::min(limits.depth, MAX_PLY - 2) : (MAX_PLY - 2);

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
        {
            std::lock_guard<std::mutex> lock(pool_mtx_);
            pool_root_pos_ = detached_root;
            pool_max_depth_ = max_depth;
            active_helpers_ = active_threads - 1;
            ++pool_gen_;
            pool_guard.launched = true;
        }
        pool_cv_.notify_all();
    }

    int prev_score = 0;
    Move prev_best = MOVE_NONE;
    int stable_depths = 0;

    for (int depth = 1; depth <= max_depth && !main_worker.is_stopped(); ++depth) {
        main_worker.root_depth_ = depth;
        const uint64_t iter_start_nodes = main_worker.local_nodes_;
        std::memset(main_worker.root_move_nodes_, 0, sizeof(main_worker.root_move_nodes_));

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

        Move iter_best = main_worker.pv_length_[0] > 0 ? main_worker.pv_table_[0][0] : info.best_move;
        bool changed = (iter_best != prev_best);
        if (changed) stable_depths = 0;
        else ++stable_depths;
        int score_drop_iter = (depth > 1 && std::abs(score) < SCORE_TB_WIN_IN_MAX_PLY &&
                               std::abs(prev_score) < SCORE_TB_WIN_IN_MAX_PLY)
                              ? (prev_score - score) : 0;
        int score_drop_prev_search = (prev_search_score_ != SCORE_NONE &&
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
        main_worker.completed_score_ = score;
        main_worker.completed_best_move_ = iter_best;
        main_worker.completed_pv_len_ = std::min(main_worker.pv_length_[0], MAX_PLY);
        if (main_worker.completed_pv_len_ > 0) {
            std::memcpy(main_worker.completed_pv_, main_worker.pv_table_[0],
                        static_cast<size_t>(main_worker.completed_pv_len_) * sizeof(Move));
        }

        main_worker.print_info(pos, depth, score, BOUND_EXACT, active_threads);

        if (limits.mate > 0 && score >= SCORE_MATE_IN_MAX_PLY) {
            int plies = SCORE_MATE - score;
            if ((plies + 1) / 2 <= limits.mate) break;
        }

        const uint64_t iter_nodes = main_worker.local_nodes_ - iter_start_nodes;
        double node_share = 0.0;
        if (iter_nodes > 0 && iter_best != MOVE_NONE) {
            uint64_t best_nodes = main_worker.root_move_nodes_[from_sq(iter_best)][to_sq(iter_best)];
            node_share = static_cast<double>(best_nodes) / static_cast<double>(iter_nodes);
        }

        if (time_mgr_.should_stop_soft(depth, changed, stable_depths, score_drop_iter,
                                       score_drop_prev_search, node_share)) break;
        if (time_mgr_.node_limit() > 0 && main_worker.local_nodes_ >= time_mgr_.node_limit()) break;
        if (limits.soft_nodes > 0 && main_worker.local_nodes_ >= limits.soft_nodes) break;
    }

    // In infinite or ponder mode (if max_depth reached before ponderhit/stop), wait safely
    if ((limits.infinite || time_mgr_.is_pondering()) && !external_stop_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lock(stop_mtx_);
        stop_cv_.wait(lock, [this, &limits]() {
            return external_stop_.load(std::memory_order_acquire) ||
                   (!limits.infinite && !time_mgr_.is_pondering());
        });
    }

    // Stop and wait for all persistent helpers before reading helper snapshots
    pool_guard.stop_and_wait();

    main_worker.publish_nodes();
    info.nodes = total_nodes(active_threads);
    info.elapsed_ms = time_mgr_.elapsed_ms();

    int winning_idx = 0;
    // Best-thread voting & mate-preference across completed workers (after all helpers stopped)
    if (active_threads > 1 && limits.mate == 0) {
        int best_idx = 0;
        int min_score = SCORE_INFINITE;
        for (int i = 0; i < active_threads; ++i) {
            const SearchWorker& w = *workers_[i];
            if (w.completed_best_move_ != MOVE_NONE && w.completed_depth_ > 0) {
                min_score = std::min(min_score, w.completed_score_);
            }
        }

        if (min_score != SCORE_INFINITE) {
            // Check strictly better forced mate first
            bool picked_mate = false;
            int best_mate_score = info.score;
            for (int i = 1; i < active_threads; ++i) {
                const SearchWorker& w = *workers_[i];
                if (w.completed_best_move_ != MOVE_NONE &&
                    w.completed_score_ >= SCORE_MATE_IN_MAX_PLY &&
                    w.completed_score_ > best_mate_score) {
                    best_mate_score = w.completed_score_;
                    best_idx = i;
                    picked_mate = true;
                }
            }

            if (!picked_mate) {
                // Accumulate vote weights per move across all completed workers
                struct Vote { Move m; int64_t weight; };
                std::vector<Vote> votes;
                votes.reserve(static_cast<size_t>(active_threads));
                auto add_vote = [&](Move m, int64_t wt) {
                    for (auto& v : votes) {
                        if (v.m == m) { v.weight += wt; return; }
                    }
                    votes.push_back({ m, wt });
                };
                auto get_vote = [&](Move m) -> int64_t {
                    for (const auto& v : votes) {
                        if (v.m == m) return v.weight;
                    }
                    return 0;
                };

                for (int i = 0; i < active_threads; ++i) {
                    const SearchWorker& w = *workers_[i];
                    if (w.completed_best_move_ != MOVE_NONE && w.completed_depth_ > 0) {
                        int64_t wt = static_cast<int64_t>(w.completed_score_ - min_score + 10) *
                                     static_cast<int64_t>(w.completed_depth_);
                        add_vote(w.completed_best_move_, wt);
                    }
                }

                int64_t main_vote = get_vote(info.best_move);
                int best_depth = info.depth;
                int best_score = info.score;
                for (int i = 1; i < active_threads; ++i) {
                    const SearchWorker& w = *workers_[i];
                    if (w.completed_best_move_ == MOVE_NONE || w.completed_depth_ <= 0) continue;
                    int64_t w_vote = get_vote(w.completed_best_move_);
                    bool better = (w.completed_depth_ >= best_depth && w.completed_score_ > best_score) ||
                                  (w.completed_depth_ > best_depth && w.completed_score_ >= best_score - 10);
                    if (w_vote > main_vote && better) {
                        main_vote = w_vote;
                        best_depth = w.completed_depth_;
                        best_score = w.completed_score_;
                        best_idx = i;
                    }
                }
            }

            if (best_idx != 0) {
                const SearchWorker& winner = *workers_[best_idx];
                if (movegen::is_legal(pos, winner.completed_best_move_)) {
                    winning_idx = best_idx;
                    info.best_move = winner.completed_best_move_;
                    info.score = winner.completed_score_;
                    info.depth = winner.completed_depth_;
                    info.seldepth = winner.seldepth_;
                    winner.print_info(pos, info.depth, info.score, BOUND_EXACT, active_threads,
                                      winner.completed_pv_, winner.completed_pv_len_);
                }
            }
        }
    }

    // Defense-in-depth legality guard before emitting bestmove
    if (info.best_move == MOVE_NONE || !movegen::is_legal(pos, info.best_move)) {
        info.best_move = root_moves.moves[0];
        winning_idx = -1;
    }

    if (info.depth > 0 && std::abs(info.score) < SCORE_TB_WIN_IN_MAX_PLY) {
        prev_search_score_ = info.score;
    } else if (info.depth > 0) {
        prev_search_score_ = SCORE_NONE;
    }

    if (print_uci_) {
        std::cout << "bestmove " << pos.move_to_uci(info.best_move);
        if (winning_idx >= 0) {
            const SearchWorker& winner = *workers_[winning_idx];
            if (winner.completed_pv_len_ >= 2 && winner.completed_pv_[0] == info.best_move) {
                Move pm = winner.completed_pv_[1];
                if (pm != MOVE_NONE) {
                    Board copy = pos;
                    copy.attach_nnue(nullptr);
                    copy.make_move(info.best_move);
                    if (movegen::is_legal(copy, pm)) {
                        std::cout << " ponder " << copy.move_to_uci(pm);
                    }
                }
            }
        }
        std::cout << "\n" << std::flush;
    }
    return info;
}

} // namespace nekochess
