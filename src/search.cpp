#include "search.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace nekochess {

namespace {

constexpr int SEE_VALUES[PIECE_TYPE_NB + 1] = {
    100,  // PAWN
    325,  // KNIGHT
    335,  // BISHOP
    500,  // ROOK
    975,  // QUEEN
    20000,// KING
    0     // PT_NONE
};

constexpr int MVV_VALUES[PIECE_TYPE_NB + 1] = {
    100, 320, 330, 500, 900, 20000, 0
};

int g_lmr_table[64][64];

constexpr int HISTORY_MAX = 16384;

Bitboard least_valuable_attacker(const Board& pos, Bitboard attackers, Color side, PieceType& out_pt) {
    for (int pt = PAWN; pt <= KING; ++pt) {
        Bitboard subset = attackers & pos.pieces(side, static_cast<PieceType>(pt));
        if (subset) {
            out_pt = static_cast<PieceType>(pt);
            return subset & (0ULL - subset); // Isolate LSB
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

} // namespace

void Searcher::init_tables() {
    for (int depth = 1; depth < 64; ++depth) {
        for (int played = 1; played < 64; ++played) {
            g_lmr_table[depth][played] = static_cast<int>(0.77 + std::log(depth) * std::log(played) / 2.36);
        }
    }
}

Searcher::Searcher() : nnue_state_(std::make_unique<nnue::State>()) {
    clear();
}

Searcher::~Searcher() = default;

void Searcher::clear() {
    tt_.clear();
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(countermoves_, 0, sizeof(countermoves_));
    std::memset(history_, 0, sizeof(history_));
    std::memset(move_stack_, 0, sizeof(move_stack_));
    std::memset(pv_table_, 0, sizeof(pv_table_));
    std::memset(pv_length_, 0, sizeof(pv_length_));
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
            // If the king captures while the opponent still has attackers, that capture is illegal
            if (pt == KING && (attackers & pos.pieces(side))) {
                side = ~side;
            }
            break;
        }

        occ ^= lva;
        // Uncover X-ray sliders behind the captured/capturing piece
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) {
            attackers |= bitboard::bishop_attacks(to, occ) & diag_sliders;
        }
        if (pt == ROOK || pt == QUEEN) {
            attackers |= bitboard::rook_attacks(to, occ) & ortho_sliders;
        }
    }

    return side != us;
}

void Searcher::stop() {
    {
        std::lock_guard<std::mutex> lock(stop_mtx_);
        external_stop_.store(true, std::memory_order_release);
    }
    stop_cv_.notify_all();
}

bool Searcher::try_count_node() {
    uint64_t nlim = time_mgr_.node_limit();
    if (nlim > 0 && nodes_ >= nlim) {
        internal_stop_ = true;
        return false;
    }
    ++nodes_;
    return true;
}

void Searcher::check_time() {
    uint64_t nlim = time_mgr_.node_limit();
    if (nlim > 0 && nodes_ >= nlim) {
        internal_stop_ = true;
        return;
    }
    if (time_mgr_.should_stop_hard()) {
        internal_stop_ = true;
    }
}

void Searcher::update_quiet_history(Color stm, Move m, int bonus) {
    int& h = history_[stm][from_sq(m)][to_sq(m)];
    int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    h += clamped - (h * std::abs(clamped)) / HISTORY_MAX;
}

int Searcher::score_move(const Board& pos, Move m, Move tt_move, int ply, Move prev_move) const {
    if (m == tt_move) return 2000000;

    if (is_capture(m) || is_promotion(m)) {
        PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
        PieceType attacker = type_of(pos.piece_on(from_sq(m)));
        int mvv_lva = MVV_VALUES[victim] * 16 - MVV_VALUES[attacker];
        if (is_promotion(m)) mvv_lva += MVV_VALUES[promo_piece_type(m)] * 16;

        bool good = see_ge(pos, m, 0);
        return good ? (1000000 + mvv_lva) : (-1000000 + mvv_lva);
    }

    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 900000;
        if (m == killers_[ply][1]) return 850000;
    }

    if (prev_move != MOVE_NONE) {
        Color them = ~pos.side_to_move();
        if (m == countermoves_[them][from_sq(prev_move)][to_sq(prev_move)]) {
            return 800000;
        }
    }

    return history_[pos.side_to_move()][from_sq(m)][to_sq(m)];
}

void Searcher::update_pv(int ply, Move m) {
    pv_table_[ply][0] = m;
    for (int i = 0; i < pv_length_[ply + 1]; ++i) {
        pv_table_[ply][i + 1] = pv_table_[ply + 1][i];
    }
    pv_length_[ply] = pv_length_[ply + 1] + 1;
}

void Searcher::print_info(const Board& pos, int depth, int score, int bound_flag) {
    if (!print_uci_) return;
    int64_t elapsed = std::max<int64_t>(1, time_mgr_.elapsed_ms());
    uint64_t nps = (nodes_ * 1000ULL) / static_cast<uint64_t>(elapsed);

    std::cout << "info depth " << depth
              << " seldepth " << seldepth_ << " ";
    format_score(score, std::cout);
    if (bound_flag == BOUND_LOWER) std::cout << " lowerbound";
    else if (bound_flag == BOUND_UPPER) std::cout << " upperbound";

    std::cout << " nodes " << nodes_
              << " nps " << nps
              << " hashfull " << tt_.hashfull()
              << " time " << time_mgr_.elapsed_ms()
              << " pv";

    Board copy = pos;
    copy.attach_nnue(nullptr);
    for (int i = 0; i < pv_length_[0]; ++i) {
        Move m = pv_table_[0][i];
        if (m == MOVE_NONE) break;
        std::cout << " " << copy.move_to_uci(m);
        copy.make_move(m);
    }
    std::cout << "\n" << std::flush;
}

int Searcher::qsearch(Board& pos, int alpha, int beta, int ply) {
    if (ply > seldepth_) seldepth_ = ply;

    if ((nodes_ & 2047ULL) == 0) {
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
    bool tt_hit = tt_.probe(key, tte);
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

    int static_eval = SCORE_NONE;
    int best_score = -SCORE_INFINITE;

    if (!in_check) {
        static_eval = tt_hit && tte.static_eval != SCORE_NONE ? static_cast<int>(tte.static_eval)
                                                              : eval::evaluate(pos);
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
            PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
            PieceType attacker = type_of(pos.piece_on(from_sq(m)));
            scores[i] = MVV_VALUES[victim] * 16 - MVV_VALUES[attacker];
            if (is_promotion(m)) scores[i] += MVV_VALUES[promo_piece_type(m)] * 16;
        } else {
            scores[i] = -1000; // Quiet check evasion
        }
    }

    Move best_move = MOVE_NONE;

    for (int i = 0; i < list.count; ++i) {
        pick_next(list, scores, i);
        Move m = list.moves[i];

        if (!in_check) {
            // Delta pruning (skip on promotions and checking captures)
            if (!is_promotion(m) && static_eval != SCORE_NONE) {
                PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
                if (static_eval + SEE_VALUES[victim] + 200 < alpha && !pos.gives_check(m)) continue;
            }
            // SEE pruning: skip losing captures/exchanges (never discard checking captures)
            if (!see_ge(pos, m, 0) && !pos.gives_check(m)) continue;
        }

        if (!try_count_node()) return 0;
        pos.make_move(m);
        tt_.prefetch(pos.tt_key());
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
    tt_.store(key, best_move, best_score, static_eval, 0, b, ply);
    return best_score;
}

namespace {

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
    bool in_check;

    PickStage stage;
    movegen::MoveList list;
    int scores[256];
    int idx = 0;

    Move bad_noisy[128];
    int bad_count = 0;
    int bad_idx = 0;

    MovePicker(const Board& p, Move tt, Move killer1, Move killer2, Move counter,
               const int (*hist)[SQUARE_NB][SQUARE_NB], bool chk)
        : pos(p), tt_move(tt), k1(killer1), k2(killer2), cm(counter),
          history(hist), in_check(chk), stage(STAGE_TT) {}

    bool is_special_quiet(Move m) const {
        return m == tt_move || m == k1 || m == k2 || m == cm;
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
                            PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
                            PieceType attacker = type_of(pos.piece_on(from_sq(m)));
                            scores[i] = 100000 + MVV_VALUES[victim] * 16 - MVV_VALUES[attacker];
                            if (is_promotion(m)) scores[i] += MVV_VALUES[promo_piece_type(m)] * 16;
                        } else {
                            scores[i] = history[pos.side_to_move()][from_sq(m)][to_sq(m)];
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
                        if (m == tt_move) {
                            scores[i] = -2000000;
                        } else {
                            PieceType victim = is_enpassant(m) ? PAWN : type_of(pos.piece_on(to_sq(m)));
                            PieceType attacker = type_of(pos.piece_on(from_sq(m)));
                            scores[i] = MVV_VALUES[victim] * 16 - MVV_VALUES[attacker];
                            if (is_promotion(m)) scores[i] += MVV_VALUES[promo_piece_type(m)] * 16;
                        }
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
                            Move m = list.moves[i];
                            scores[i] = history[stm][from_sq(m)][to_sq(m)];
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

} // namespace

int Searcher::alphabeta(Board& pos, int alpha, int beta, int depth, int ply, bool cutnode, bool allow_null, bool verifying) {
    pv_length_[ply] = 0;

    if ((nodes_ & 2047ULL) == 0) {
        check_time();
        if (is_stopped()) return 0;
    }

    if (ply > seldepth_) seldepth_ = ply;

    const bool is_root = (ply == 0);
    const bool is_pv = (beta - alpha > 1);
    const bool in_check = pos.in_check();

    if (!is_root) {
        if (pos.halfmove_clock() >= 100 || pos.is_insufficient_material() || pos.is_repetition(ply)) {
            // Mate takes precedence over draw claims
            if (in_check && !movegen::has_legal_move(pos)) return -SCORE_MATE + ply;
            return 0;
        }
        // Mate distance pruning
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta, SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    if (ply >= MAX_PLY - 1) {
        if (!movegen::has_legal_move(pos)) return in_check ? (-SCORE_MATE + ply) : 0;
        return eval::evaluate(pos);
    }

    // Check extension
    if (in_check && ply < MAX_PLY - 2) {
        ++depth;
    }

    if (depth <= 0) {
        return qsearch(pos, alpha, beta, ply);
    }

    const Key key = pos.tt_key();

    // TT Probe (keep tt_move for ordering, but disallow TT score cutoff at verification entry)
    TTEntry tte{};
    Move tt_move = MOVE_NONE;
    bool tt_hit = tt_.probe(key, tte);
    if (tt_hit) {
        tt_move = tte.move;
        if (!is_pv && !verifying && static_cast<int>(tte.depth) >= depth) {
            int tt_score = TranspositionTable::score_from_tt(tte.score, ply);
            Bound b = tte.bound();
            if (b == BOUND_EXACT ||
                (b == BOUND_LOWER && tt_score >= beta) ||
                (b == BOUND_UPPER && tt_score <= alpha)) {
                return tt_score;
            }
        }
    }

    int static_eval = SCORE_NONE;
    if (!in_check) {
        static_eval = (tt_hit && tte.static_eval != SCORE_NONE) ? static_cast<int>(tte.static_eval)
                                                                : eval::evaluate(pos);
    }

    // Pruning techniques (non-PV, not in check, not verifying NMP, away from mate bounds)
    if (!is_pv && !in_check && !verifying && std::abs(beta) < SCORE_MATE_IN_MAX_PLY) {
        // Reverse Futility Pruning (RFP)
        if (depth <= 7 && static_eval - 85 * depth >= beta) {
            if (!movegen::has_legal_move(pos)) return 0; // Stalemate
            return static_eval;
        }

        // Null-Move Pruning (NMP) — disabled near the 50-move boundary and during verification
        if (allow_null && ply >= nmp_min_ply_ && depth >= 3 && pos.halfmove_clock() < 96 &&
            static_eval >= beta && pos.has_non_pawn_material(pos.side_to_move())) {
            if (!movegen::has_legal_move(pos)) return 0; // Stalemate
            int r = 3 + depth / 4 + std::min((static_eval - beta) / 200, 3);
            move_stack_[ply] = MOVE_NONE;
            if (!try_count_node()) return 0;
            pos.make_null_move();
            tt_.prefetch(pos.tt_key());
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
    }

    // Internal Iterative Reduction (IIR) — do not shorten NMP verification entry
    if (depth >= 4 && tt_move == MOVE_NONE && !in_check && !verifying) {
        --depth;
    }

    Move prev_move = (ply > 0) ? move_stack_[ply - 1] : MOVE_NONE;
    Move k1 = (ply < MAX_PLY) ? killers_[ply][0] : MOVE_NONE;
    Move k2 = (ply < MAX_PLY) ? killers_[ply][1] : MOVE_NONE;
    Move cm = (prev_move != MOVE_NONE) ? countermoves_[~pos.side_to_move()][from_sq(prev_move)][to_sq(prev_move)] : MOVE_NONE;

    MovePicker picker(pos, tt_move, k1, k2, cm, history_, in_check);

    int orig_alpha = alpha;
    int best_score = -SCORE_INFINITE;
    Move best_move = MOVE_NONE;
    int legal_moves_seen = 0;
    int moves_searched = 0;
    int quiets_tried = 0;
    Move quiet_moves[256];
    int quiet_count = 0;

    Move m;
    while ((m = picker.next()) != MOVE_NONE) {
        ++legal_moves_seen;
        bool noisy = is_capture(m) || is_promotion(m);
        const bool need_check = !noisy && !in_check &&
            ((depth >= 3 && moves_searched >= (is_pv ? 4 : 3)) ||
             (!is_root && !is_pv && best_score > SCORE_MATED_IN_MAX_PLY &&
              ((depth <= 4 && quiets_tried >= (5 + depth * depth)) ||
               (depth <= 2 && static_eval + 150 * depth <= alpha))));
        bool gives_chk = need_check && pos.gives_check(m);

        // Conservative quiet pruning at low depth (never skips bad captures in STAGE_BAD_NOISY!)
        if (!is_root && !is_pv && !in_check && !gives_chk && !noisy &&
            best_score > SCORE_MATED_IN_MAX_PLY) {
            if (depth <= 4 && quiets_tried >= (5 + depth * depth)) {
                continue;
            }
            if (depth <= 2 && static_eval + 150 * depth <= alpha) {
                continue;
            }
        }

        bool is_killer = (ply < MAX_PLY) && (m == k1 || m == k2);

        if (!try_count_node()) return 0;
        move_stack_[ply] = m;
        pos.make_move(m);
        tt_.prefetch(pos.tt_key());

        int score;
        if (moves_searched == 0) {
            score = -alphabeta(pos, -beta, -alpha, depth - 1, ply + 1, false, true);
        } else {
            // Late Move Reductions (LMR)
            int r = 0;
            if (depth >= 3 && moves_searched >= (is_pv ? 4 : 3) && !noisy && !in_check && !gives_chk) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(moves_searched, 63);
                r = g_lmr_table[d_idx][m_idx];
                if (is_pv) --r;
                if (is_killer) --r;
                int hist = history_[~pos.side_to_move()][from_sq(m)][to_sq(m)];
                r -= hist / 8192;
                r = std::clamp(r, 0, depth - 2);
            }

            // PVS zero-window search (with optional reduction)
            score = -alphabeta(pos, -alpha - 1, -alpha, depth - 1 - r, ply + 1, true, true);

            // Re-search at full depth if LMR failed high
            if (score > alpha && r > 0) {
                score = -alphabeta(pos, -alpha - 1, -alpha, depth - 1, ply + 1, !cutnode, true);
            }

            // Full-window PV re-search if zero-window failed high
            if (score > alpha && (is_pv || is_root)) {
                score = -alphabeta(pos, -beta, -alpha, depth - 1, ply + 1, false, true);
            }
        }

        pos.unmake_move();

        if (is_stopped()) return 0;

        ++moves_searched;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                update_pv(ply, m);

                if (score >= beta) {
                    if (!noisy) {
                        Color stm = pos.side_to_move();
                        if (killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        if (prev_move != MOVE_NONE) {
                            countermoves_[~stm][from_sq(prev_move)][to_sq(prev_move)] = m;
                        }
                        int bonus = depth * depth;
                        update_quiet_history(stm, m, bonus);
                        for (int q = 0; q < quiet_count; ++q) {
                            update_quiet_history(stm, quiet_moves[q], -bonus);
                        }
                    }
                    break;
                }
            }
        }

        if (!noisy) {
            ++quiets_tried;
            quiet_moves[quiet_count++] = m;
        }
    }

    if (legal_moves_seen == 0) {
        return in_check ? (-SCORE_MATE + ply) : 0;
    }

    Bound bound = (best_score >= beta) ? BOUND_LOWER :
                  (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
    tt_.store(key, best_move, best_score, static_eval, depth, bound, ply);
    return best_score;
}

SearchInfo Searcher::search(Board& pos, const SearchLimits& limits, bool print_uci) {
    SearchInfo info;
    // Never clear external_stop_ here; the controller resets it via prepare_search()
    // after joining the previous worker and before spawning the new worker.
    internal_stop_ = false;
    nodes_ = 0;
    seldepth_ = 0;
    nmp_min_ply_ = 0;
    print_uci_ = print_uci;
    time_mgr_.start(limits, pos.side_to_move(), move_overhead_ms_);
    tt_.new_search();

    // Attach and reset worker-owned NNUE accumulator state at the root (top = 0)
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
    } nnue_guard(pos, nnue_state_.get());

    // Polyglot opening book probe (0 ms reply for moves 1-8; disabled for node-limited label searches)
    if (own_book_ && book_.is_loaded() && !limits.infinite && limits.depth == 0 &&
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

    // Instant reply on single legal move in clock mode
    if (root_moves.count == 1 && time_mgr_.is_clock_mode()) {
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

    // Fallback best move in case depth 1 is interrupted immediately
    info.best_move = root_moves.moves[0];

    int max_depth = (limits.depth > 0) ? std::min(limits.depth, MAX_PLY - 2) : (MAX_PLY - 2);
    int prev_score = 0;
    Move prev_best = MOVE_NONE;
    int stable_depths = 0;

    for (int depth = 1; depth <= max_depth && !is_stopped(); ++depth) {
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

        if (is_stopped()) break;

        Move iter_best = pv_length_[0] > 0 ? pv_table_[0][0] : info.best_move;
        bool changed = (iter_best != prev_best);
        if (changed) stable_depths = 0;
        else ++stable_depths;
        int score_drop = prev_score - score;

        prev_best = iter_best;
        prev_score = score;

        info.best_move = iter_best;
        info.score = score;
        info.depth = depth;
        info.seldepth = seldepth_;
        info.nodes = nodes_;
        info.elapsed_ms = time_mgr_.elapsed_ms();

        print_info(pos, depth, score, BOUND_EXACT);

        // Stop early if mate limit requested and found
        if (limits.mate > 0 && score >= SCORE_MATE_IN_MAX_PLY) {
            int plies = SCORE_MATE - score;
            if ((plies + 1) / 2 <= limits.mate) break;
        }

        if (time_mgr_.should_stop_soft(depth, changed, stable_depths, score_drop)) break;
        if (time_mgr_.node_limit() > 0 && nodes_ >= time_mgr_.node_limit()) break;
        if (limits.soft_nodes > 0 && nodes_ >= limits.soft_nodes) break;
    }

    // In infinite mode, wait for an explicit stop before emitting bestmove
    if (limits.infinite && !external_stop_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lock(stop_mtx_);
        stop_cv_.wait(lock, [this]() { return external_stop_.load(std::memory_order_acquire); });
    }

    info.nodes = nodes_;
    info.elapsed_ms = time_mgr_.elapsed_ms();

    if (print_uci_) {
        std::cout << "bestmove " << pos.move_to_uci(info.best_move) << "\n" << std::flush;
    }
    return info;
}

} // namespace nekochess
