#include "movegen.h"

#include <iostream>

namespace nekochess::movegen {

namespace {

Bitboard compute_pinned(const Board& pos, Color us, Square king_sq) {
    return pos.slider_blockers(king_sq, ~us, us);
}

bool is_ep_legal(const Board& pos, Color us, Square king_sq, Square from, Square to) {
    Square cap_sq = static_cast<Square>(to ^ 8);
    Bitboard occ = (pos.occupied() ^ bitboard::sq_bb(from) ^ bitboard::sq_bb(cap_sq)) | bitboard::sq_bb(to);
    return !pos.is_square_attacked(king_sq, ~us, occ);
}

bool is_castle_legal(const Board& pos, Color us, Square king_sq, Square rook_sq, bool kingside) {
    Color them = ~us;
    Square k_dst = relative_square(us, kingside ? G1 : C1);
    Square r_dst = relative_square(us, kingside ? F1 : D1);
    Bitboard occ = pos.occupied();
    Bitboard occ_no_kr = occ ^ bitboard::sq_bb(king_sq) ^ bitboard::sq_bb(rook_sq);

    // 1. All squares strictly between king_sq and k_dst, strictly between rook_sq and r_dst,
    //    plus k_dst and r_dst themselves, must be empty (ignoring original king and rook squares).
    Bitboard path = bitboard::between_bb(king_sq, k_dst) |
                    bitboard::between_bb(rook_sq, r_dst) |
                    bitboard::sq_bb(k_dst) |
                    bitboard::sq_bb(r_dst);
    if (path & occ_no_kr) return false;

    // 2. Every square from king_sq to k_dst inclusive must not be attacked in current occupancy.
    int step = (k_dst > king_sq) ? 1 : -1;
    for (int s = static_cast<int>(king_sq); ; s += step) {
        if (pos.is_square_attacked(static_cast<Square>(s), them, occ)) return false;
        if (s == static_cast<int>(k_dst)) break;
    }

    // 3. In Chess960, verify the rook wasn't blocking a rank attack onto king_dst
    //    (e.g. enemy queen on a1, castling rook on b1, king on e1 -> c1).
    Bitboard occ_after = occ_no_kr | bitboard::sq_bb(r_dst);
    if (pos.is_square_attacked(k_dst, them, occ_after)) return false;

    return true;
}

inline void add_promotions(MoveList& list, Square from, Square to, bool capture) {
    list.push(make_move(from, to, promo_flag(QUEEN, capture)));
    list.push(make_move(from, to, promo_flag(ROOK, capture)));
    list.push(make_move(from, to, promo_flag(BISHOP, capture)));
    list.push(make_move(from, to, promo_flag(KNIGHT, capture)));
}

template <bool NoisyOnly>
Bitboard generate_moves_impl(const Board& pos, MoveList& list) {
    list.clear();
    Color us = pos.side_to_move();
    Color them = ~us;
    Square king_sq = pos.king_square(us);
    Bitboard occ = pos.occupied();
    Bitboard our_pieces = pos.pieces(us);
    Bitboard their_pieces = pos.pieces(them);

    // Evasions always use the full generator. In the capture-only
    // specialization every ordinary target is an enemy square.
    Bitboard checkers = NoisyOnly ? 0 : pos.checkers();
    int num_checkers = !checkers ? 0 : bitboard::more_than_one(checkers) ? 2 : 1;

    // King moves (always legal if destination not attacked without king)
    Bitboard occ_no_king = occ ^ bitboard::sq_bb(king_sq);
    Bitboard k_targets = bitboard::king_attacks(king_sq) & ~our_pieces;
    if constexpr (NoisyOnly) k_targets &= their_pieces;
    while (k_targets) {
        Square to = bitboard::pop_lsb(k_targets);
        if (!pos.is_square_attacked(to, them, occ_no_king)) {
            MoveFlag flag = NoisyOnly || (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
            list.push(make_move(king_sq, to, flag));
        }
    }

    // Double check: only king moves are legal
    if (num_checkers > 1) return 0;

    Bitboard pinned = compute_pinned(pos, us, king_sq);
    Bitboard target_mask = ~our_pieces;
    if (num_checkers == 1) {
        Square chk_sq = bitboard::lsb(checkers);
        target_mask = bitboard::between_bb(king_sq, chk_sq) | bitboard::sq_bb(chk_sq);
    }

    const Bitboard non_pawn_target = NoisyOnly ? their_pieces : target_mask;

    // Pawns
    Bitboard pawns = pos.pieces(us, PAWN);
    Bitboard promo_rank = (us == WHITE) ? bitboard::RANK_7_BB : bitboard::RANK_2_BB;
    Bitboard start_rank = (us == WHITE) ? bitboard::RANK_2_BB : bitboard::RANK_7_BB;
    int push_dir = (us == WHITE) ? 8 : -8;

    Bitboard empty = ~occ;
    Bitboard pawns_promo = pawns & promo_rank;
    Bitboard pawns_normal = pawns & ~promo_rank;

    // Pawn captures (normal)
    {
        Bitboard left_cap  = (us == WHITE) ? bitboard::shift_nw(pawns_normal) : bitboard::shift_sw(pawns_normal);
        Bitboard right_cap = (us == WHITE) ? bitboard::shift_ne(pawns_normal) : bitboard::shift_se(pawns_normal);
        int left_off  = (us == WHITE) ? -7 : 9;
        int right_off = (us == WHITE) ? -9 : 7;

        left_cap  &= their_pieces & target_mask;
        right_cap &= their_pieces & target_mask;

        while (left_cap) {
            Square to = bitboard::pop_lsb(left_cap);
            Square from = static_cast<Square>(static_cast<int>(to) + left_off);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                list.push(make_move(from, to, FLAG_CAPTURE));
            }
        }
        while (right_cap) {
            Square to = bitboard::pop_lsb(right_cap);
            Square from = static_cast<Square>(static_cast<int>(to) + right_off);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                list.push(make_move(from, to, FLAG_CAPTURE));
            }
        }
    }

    // Pawn captures (promotion)
    if (pawns_promo) {
        Bitboard left_cap  = (us == WHITE) ? bitboard::shift_nw(pawns_promo) : bitboard::shift_sw(pawns_promo);
        Bitboard right_cap = (us == WHITE) ? bitboard::shift_ne(pawns_promo) : bitboard::shift_se(pawns_promo);
        int left_off  = (us == WHITE) ? -7 : 9;
        int right_off = (us == WHITE) ? -9 : 7;

        left_cap  &= their_pieces & target_mask;
        right_cap &= their_pieces & target_mask;

        while (left_cap) {
            Square to = bitboard::pop_lsb(left_cap);
            Square from = static_cast<Square>(static_cast<int>(to) + left_off);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                add_promotions(list, from, to, true);
            }
        }
        while (right_cap) {
            Square to = bitboard::pop_lsb(right_cap);
            Square from = static_cast<Square>(static_cast<int>(to) + right_off);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                add_promotions(list, from, to, true);
            }
        }

        // Quiet promotions (always included in NoisyOnly!)
        Bitboard push_promo = (us == WHITE) ? bitboard::shift_north(pawns_promo) : bitboard::shift_south(pawns_promo);
        push_promo &= empty & target_mask;
        while (push_promo) {
            Square to = bitboard::pop_lsb(push_promo);
            Square from = static_cast<Square>(static_cast<int>(to) - push_dir);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                add_promotions(list, from, to, false);
            }
        }
    }

    // Normal pawn pushes
    if constexpr (!NoisyOnly) {
        Bitboard push1 = (us == WHITE) ? bitboard::shift_north(pawns_normal) : bitboard::shift_south(pawns_normal);
        push1 &= empty;
        Bitboard push1_valid = push1 & target_mask;
        while (push1_valid) {
            Square to = bitboard::pop_lsb(push1_valid);
            Square from = static_cast<Square>(static_cast<int>(to) - push_dir);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                list.push(make_move(from, to, FLAG_QUIET));
            }
        }

        Bitboard push2_src = ((us == WHITE) ? bitboard::shift_north(pawns_normal & start_rank)
                                            : bitboard::shift_south(pawns_normal & start_rank)) & empty;
        Bitboard push2 = ((us == WHITE) ? bitboard::shift_north(push2_src)
                                        : bitboard::shift_south(push2_src)) & empty & target_mask;
        while (push2) {
            Square to = bitboard::pop_lsb(push2);
            Square from = static_cast<Square>(static_cast<int>(to) - 2 * push_dir);
            if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
                list.push(make_move(from, to, FLAG_DOUBLE_PUSH));
            }
        }
    }

    // En passant
    Square ep = pos.ep_square();
    if (ep != SQ_NONE) {
        Bitboard ep_attackers = bitboard::pawn_attacks(them, ep) & pawns_normal;
        while (ep_attackers) {
            Square from = bitboard::pop_lsb(ep_attackers);
            if (is_ep_legal(pos, us, king_sq, from, ep)) {
                list.push(make_move(from, ep, FLAG_ENPASSANT));
            }
        }
    }

    // Knights (pinned knights can never move!)
    Bitboard knights = pos.pieces(us, KNIGHT) & ~pinned;
    while (knights) {
        Square from = bitboard::pop_lsb(knights);
        Bitboard targets = bitboard::knight_attacks(from) & non_pawn_target;
        while (targets) {
            Square to = bitboard::pop_lsb(targets);
            MoveFlag flag = NoisyOnly || (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
            list.push(make_move(from, to, flag));
        }
    }

    // Bishops & Queens (diagonal)
    Bitboard diag = pos.pieces(us, BISHOP) | pos.pieces(us, QUEEN);
    while (diag) {
        Square from = bitboard::pop_lsb(diag);
        Bitboard targets = bitboard::bishop_attacks(from, occ) & non_pawn_target;
        if (pinned & bitboard::sq_bb(from)) {
            targets &= bitboard::line_bb(king_sq, from);
        }
        while (targets) {
            Square to = bitboard::pop_lsb(targets);
            MoveFlag flag = NoisyOnly || (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
            list.push(make_move(from, to, flag));
        }
    }

    // Rooks & Queens (orthogonal)
    Bitboard ortho = pos.pieces(us, ROOK) | pos.pieces(us, QUEEN);
    while (ortho) {
        Square from = bitboard::pop_lsb(ortho);
        Bitboard targets = bitboard::rook_attacks(from, occ) & non_pawn_target;
        if (pinned & bitboard::sq_bb(from)) {
            targets &= bitboard::line_bb(king_sq, from);
        }
        while (targets) {
            Square to = bitboard::pop_lsb(targets);
            MoveFlag flag = NoisyOnly || (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
            list.push(make_move(from, to, flag));
        }
    }

    // Castling (only when not in check and not NoisyOnly)
    if constexpr (!NoisyOnly) {
        if (num_checkers == 0) {
            uint8_t rights = pos.castling_rights();
            if (us == WHITE) {
                if ((rights & CASTLE_WK) && is_castle_legal(pos, WHITE, king_sq, pos.castle_rook_sq(0), true))
                    list.push(make_move(king_sq, pos.castle_rook_sq(0), FLAG_CASTLE));
                if ((rights & CASTLE_WQ) && is_castle_legal(pos, WHITE, king_sq, pos.castle_rook_sq(1), false))
                    list.push(make_move(king_sq, pos.castle_rook_sq(1), FLAG_CASTLE));
            } else {
                if ((rights & CASTLE_BK) && is_castle_legal(pos, BLACK, king_sq, pos.castle_rook_sq(2), true))
                    list.push(make_move(king_sq, pos.castle_rook_sq(2), FLAG_CASTLE));
                if ((rights & CASTLE_BQ) && is_castle_legal(pos, BLACK, king_sq, pos.castle_rook_sq(3), false))
                    list.push(make_move(king_sq, pos.castle_rook_sq(3), FLAG_CASTLE));
            }
        }
    }
    return pinned;
}

} // namespace

void generate_legal(const Board& pos, MoveList& list) {
    generate_moves_impl<false>(pos, list);
}

Bitboard generate_noisy(const Board& pos, MoveList& list) {
    if (pos.in_check()) return generate_moves_impl<false>(pos, list);
    return generate_moves_impl<true>(pos, list);
}

void generate_quiets(const Board& pos, MoveList& list, int keep) {
    const Color us = pos.side_to_move();
    generate_quiets(pos, list, keep, compute_pinned(pos, us, pos.king_square(us)));
}

template<bool Direct>
static void generate_quiets_impl(const Board& pos, MoveList& list, int keep, Bitboard pinned,
                                 const Bitboard* checks) {
    list.count = keep;
    Color us = pos.side_to_move();
    Color them = ~us;
    Square king_sq = pos.king_square(us);
    Bitboard occ = pos.occupied();
    Bitboard empty = ~occ;

    Bitboard checkers = pos.checkers();
    if (checkers) {
        // Callers use generate_noisy for all check evasions
        return;
    }

    // A legal non-castling king move can only give discovered check.
    if constexpr (!Direct) {
        // King quiet moves
        Bitboard occ_no_king = occ ^ bitboard::sq_bb(king_sq);
        Bitboard k_targets = bitboard::king_attacks(king_sq) & empty;
        while (k_targets) {
            Square to = bitboard::pop_lsb(k_targets);
            if (!pos.is_square_attacked(to, them, occ_no_king)) {
                list.push(make_move(king_sq, to, FLAG_QUIET));
            }
        }
    }

    // Pawn quiet pushes (excluding promotion rank)
    Bitboard promo_rank = (us == WHITE) ? bitboard::RANK_7_BB : bitboard::RANK_2_BB;
    Bitboard start_rank = (us == WHITE) ? bitboard::RANK_2_BB : bitboard::RANK_7_BB;
    Bitboard pawns_normal = pos.pieces(us, PAWN) & ~promo_rank;
    int push_dir = (us == WHITE) ? 8 : -8;

    Bitboard push1 = ((us == WHITE) ? bitboard::shift_north(pawns_normal)
                                    : bitboard::shift_south(pawns_normal)) & empty;
    Bitboard p1 = push1;
    if constexpr (Direct) p1 &= checks[PAWN];
    while (p1) {
        Square to = bitboard::pop_lsb(p1);
        Square from = static_cast<Square>(static_cast<int>(to) - push_dir);
        if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
            list.push(make_move(from, to, FLAG_QUIET));
        }
    }

    Bitboard push2_src = ((us == WHITE) ? bitboard::shift_north(pawns_normal & start_rank)
                                        : bitboard::shift_south(pawns_normal & start_rank)) & empty;
    Bitboard push2 = ((us == WHITE) ? bitboard::shift_north(push2_src)
                                    : bitboard::shift_south(push2_src)) & empty;
    if constexpr (Direct) push2 &= checks[PAWN];
    while (push2) {
        Square to = bitboard::pop_lsb(push2);
        Square from = static_cast<Square>(static_cast<int>(to) - 2 * push_dir);
        if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) {
            list.push(make_move(from, to, FLAG_DOUBLE_PUSH));
        }
    }

    // Knights (pinned knights cannot move)
    Bitboard knights = pos.pieces(us, KNIGHT) & ~pinned;
    while (knights) {
        Square from = bitboard::pop_lsb(knights);
        Bitboard targets = bitboard::knight_attacks(from) & empty;
        if constexpr (Direct) targets &= checks[KNIGHT];
        while (targets) {
            list.push(make_move(from, bitboard::pop_lsb(targets), FLAG_QUIET));
        }
    }

    // Bishops & Queens (diagonal)
    Bitboard diag = pos.pieces(us, BISHOP) | pos.pieces(us, QUEEN);
    while (diag) {
        Square from = bitboard::pop_lsb(diag);
        Bitboard targets = bitboard::bishop_attacks(from, occ) & empty;
        if constexpr (Direct) targets &= checks[type_of(pos.piece_on(from))];
        if (pinned & bitboard::sq_bb(from)) targets &= bitboard::line_bb(king_sq, from);
        while (targets) {
            list.push(make_move(from, bitboard::pop_lsb(targets), FLAG_QUIET));
        }
    }

    // Rooks & Queens (orthogonal)
    Bitboard ortho = pos.pieces(us, ROOK) | pos.pieces(us, QUEEN);
    while (ortho) {
        Square from = bitboard::pop_lsb(ortho);
        Bitboard targets = bitboard::rook_attacks(from, occ) & empty;
        if constexpr (Direct) targets &= checks[type_of(pos.piece_on(from))];
        if (pinned & bitboard::sq_bb(from)) targets &= bitboard::line_bb(king_sq, from);
        while (targets) {
            list.push(make_move(from, bitboard::pop_lsb(targets), FLAG_QUIET));
        }
    }

    // Castling
    uint8_t rights = pos.castling_rights();
    if (us == WHITE) {
        if ((rights & CASTLE_WK) && is_castle_legal(pos, WHITE, king_sq, pos.castle_rook_sq(0), true))
            list.push(make_move(king_sq, pos.castle_rook_sq(0), FLAG_CASTLE));
        if ((rights & CASTLE_WQ) && is_castle_legal(pos, WHITE, king_sq, pos.castle_rook_sq(1), false))
            list.push(make_move(king_sq, pos.castle_rook_sq(1), FLAG_CASTLE));
    } else {
        if ((rights & CASTLE_BK) && is_castle_legal(pos, BLACK, king_sq, pos.castle_rook_sq(2), true))
            list.push(make_move(king_sq, pos.castle_rook_sq(2), FLAG_CASTLE));
        if ((rights & CASTLE_BQ) && is_castle_legal(pos, BLACK, king_sq, pos.castle_rook_sq(3), false))
            list.push(make_move(king_sq, pos.castle_rook_sq(3), FLAG_CASTLE));
    }
}

void generate_quiets(const Board& pos, MoveList& list, int keep, Bitboard pinned) {
    generate_quiets_impl<false>(pos, list, keep, pinned, nullptr);
}

void generate_check_candidates(const Board& pos, MoveList& list, int keep, Bitboard pinned,
                               const Bitboard (&direct)[PIECE_TYPE_NB]) {
    generate_quiets_impl<true>(pos, list, keep, pinned, direct);
}

bool is_legal(const Board& pos, Move m) {
    if (m == MOVE_NONE) return false;

    Square from = from_sq(m);
    Square to = to_sq(m);
    MoveFlag flag = move_flag(m);
    if (from == to) return false;

    // Reject unused flag values (5, 6, 7)
    if (flag >= 5 && flag <= 7) return false;

    Color us = pos.side_to_move();
    Color them = ~us;
    Piece moved = pos.piece_on(from);
    if (moved == NO_PIECE || color_of(moved) != us) return false;

    PieceType pt = type_of(moved);
    Square king_sq = pos.king_square(us);
    Bitboard occ = pos.occupied();

    // Castling (must match active right & rook square, king-to-rook internal encoding)
    if (flag == FLAG_CASTLE) {
        if (pt != KING || from != king_sq) return false;
        if (pos.checkers() != 0) return false;
        uint8_t rights = pos.castling_rights();
        if (us == WHITE) {
            if ((rights & CASTLE_WK) && to == pos.castle_rook_sq(0))
                return is_castle_legal(pos, WHITE, king_sq, to, true);
            if ((rights & CASTLE_WQ) && to == pos.castle_rook_sq(1))
                return is_castle_legal(pos, WHITE, king_sq, to, false);
        } else {
            if ((rights & CASTLE_BK) && to == pos.castle_rook_sq(2))
                return is_castle_legal(pos, BLACK, king_sq, to, true);
            if ((rights & CASTLE_BQ) && to == pos.castle_rook_sq(3))
                return is_castle_legal(pos, BLACK, king_sq, to, false);
        }
        return false;
    }

    // Target occupancy vs flag
    Piece target = pos.piece_on(to);
    bool cap_flag = is_capture(m);
    if (flag == FLAG_ENPASSANT) {
        if (pt != PAWN || to != pos.ep_square() || target != NO_PIECE) return false;
        if (!(bitboard::pawn_attacks(us, from) & bitboard::sq_bb(to))) return false;
        Square cap_sq = static_cast<Square>(to ^ 8);
        if (pos.piece_on(cap_sq) != make_piece(them, PAWN)) return false;
        return is_ep_legal(pos, us, king_sq, from, to);
    }

    if (cap_flag) {
        if (target == NO_PIECE || color_of(target) != them || type_of(target) == KING) return false;
    } else {
        if (target != NO_PIECE) return false;
    }

    // Piece movement geometry & flags
    if (pt == PAWN) {
        int rel_from_rank = relative_rank(us, rank_of(from));
        int rel_to_rank = relative_rank(us, rank_of(to));
        bool promo_flag_set = is_promotion(m);
        if ((rel_to_rank == 7) != promo_flag_set) return false;

        int push_dir = (us == WHITE) ? 8 : -8;
        if (flag == FLAG_DOUBLE_PUSH) {
            if (rel_from_rank != 1 || static_cast<int>(to) != static_cast<int>(from) + 2 * push_dir) return false;
            Square mid = static_cast<Square>(static_cast<int>(from) + push_dir);
            if (pos.piece_on(mid) != NO_PIECE) return false;
        } else if (cap_flag) {
            if (!(bitboard::pawn_attacks(us, from) & bitboard::sq_bb(to))) return false;
        } else {
            if (static_cast<int>(to) != static_cast<int>(from) + push_dir) return false;
        }
    } else {
        if (is_promotion(m) || flag == FLAG_DOUBLE_PUSH) return false;
        Bitboard attacks = 0;
        switch (pt) {
            case KNIGHT: attacks = bitboard::knight_attacks(from); break;
            case BISHOP: attacks = bitboard::bishop_attacks(from, occ); break;
            case ROOK:   attacks = bitboard::rook_attacks(from, occ); break;
            case QUEEN:  attacks = bitboard::queen_attacks(from, occ); break;
            case KING:   attacks = bitboard::king_attacks(from); break;
            default:     return false;
        }
        if (!(attacks & bitboard::sq_bb(to))) return false;
    }

    // King safety
    if (pt == KING) {
        return !pos.is_square_attacked(to, them, occ ^ bitboard::sq_bb(from));
    }

    Bitboard checkers = pos.checkers();
    if (checkers) {
        if (bitboard::more_than_one(checkers)) return false;
        Square chk_sq = bitboard::lsb(checkers);
        Bitboard evade_mask = bitboard::between_bb(king_sq, chk_sq) | bitboard::sq_bb(chk_sq);
        if (!(evade_mask & bitboard::sq_bb(to))) return false;
    }

    // The move blocks/captures any checker. Only vacating a king ray can expose another.
    const Bitboard line = bitboard::line_bb(king_sq, from);
    if (!line || (line & bitboard::sq_bb(to))) return true;
    const Bitboard enemy = pos.pieces(them) & line;
    const Bitboard after = (occ ^ bitboard::sq_bb(from)) | bitboard::sq_bb(to);
    if (bitboard::EMPTY_RAYS[king_sq].diagonal & bitboard::sq_bb(from))
        return !(bitboard::bishop_attacks(king_sq, after) & enemy & (pos.pieces(BISHOP) | pos.pieces(QUEEN)));
    return !(bitboard::rook_attacks(king_sq, after) & enemy & (pos.pieces(ROOK) | pos.pieces(QUEEN)));
}

bool has_legal_move(const Board& pos) {
    Color us = pos.side_to_move();
    Color them = ~us;
    Square king_sq = pos.king_square(us);
    Bitboard occ = pos.occupied();
    Bitboard our_pieces = pos.pieces(us);

    Bitboard checkers = pos.checkers();
    int num_checkers = !checkers ? 0 : bitboard::more_than_one(checkers) ? 2 : 1;

    // A single demonstrably legal push suffices. For closed positions and
    // checks fall through to the exact king, pin, EP and castling tests.
    if (!checkers) {
        const Bitboard pawns = pos.pieces(us, PAWN) & bitboard::SAFE_PUSH_FROM[king_sq];
        const Bitboard pushes = us == WHITE ? bitboard::shift_north(pawns) : bitboard::shift_south(pawns);
        if (pushes & ~occ) return true;
    }

    // 1. King moves
    Bitboard occ_no_king = occ ^ bitboard::sq_bb(king_sq);
    Bitboard k_targets = bitboard::king_attacks(king_sq) & ~our_pieces;
    while (k_targets) {
        Square to = bitboard::pop_lsb(k_targets);
        if (!pos.is_square_attacked(to, them, occ_no_king)) return true;
    }

    if (num_checkers > 1) return false;

    Bitboard pinned = compute_pinned(pos, us, king_sq);
    Bitboard their_pieces = pos.pieces(them);
    Bitboard empty = ~occ;
    Bitboard target_mask = ~our_pieces;
    if (num_checkers == 1) {
        Square chk_sq = bitboard::lsb(checkers);
        target_mask = bitboard::between_bb(king_sq, chk_sq) | bitboard::sq_bb(chk_sq);
    }

    // 2. Unpinned knights
    Bitboard knights = pos.pieces(us, KNIGHT) & ~pinned;
    while (knights) {
        Square from = bitboard::pop_lsb(knights);
        if (bitboard::knight_attacks(from) & target_mask) return true;
    }

    // 3. Pawns (captures, pushes, double pushes)
    Bitboard pawns = pos.pieces(us, PAWN);
    int push_dir = (us == WHITE) ? 8 : -8;
    int left_off  = (us == WHITE) ? -7 : 9;
    int right_off = (us == WHITE) ? -9 : 7;

    Bitboard left_cap  = (us == WHITE) ? bitboard::shift_nw(pawns) : bitboard::shift_sw(pawns);
    Bitboard right_cap = (us == WHITE) ? bitboard::shift_ne(pawns) : bitboard::shift_se(pawns);
    left_cap  &= their_pieces & target_mask;
    right_cap &= their_pieces & target_mask;
    while (left_cap) {
        Square to = bitboard::pop_lsb(left_cap);
        Square from = static_cast<Square>(static_cast<int>(to) + left_off);
        if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) return true;
    }
    while (right_cap) {
        Square to = bitboard::pop_lsb(right_cap);
        Square from = static_cast<Square>(static_cast<int>(to) + right_off);
        if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) return true;
    }

    Bitboard push1 = ((us == WHITE) ? bitboard::shift_north(pawns) : bitboard::shift_south(pawns)) & empty;
    Bitboard push1_valid = push1 & target_mask;
    while (push1_valid) {
        Square to = bitboard::pop_lsb(push1_valid);
        Square from = static_cast<Square>(static_cast<int>(to) - push_dir);
        if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) return true;
    }

    Bitboard start_rank = (us == WHITE) ? bitboard::RANK_2_BB : bitboard::RANK_7_BB;
    Bitboard push2_src = ((us == WHITE) ? bitboard::shift_north(pawns & start_rank)
                                        : bitboard::shift_south(pawns & start_rank)) & empty;
    Bitboard push2 = ((us == WHITE) ? bitboard::shift_north(push2_src)
                                    : bitboard::shift_south(push2_src)) & empty & target_mask;
    while (push2) {
        Square to = bitboard::pop_lsb(push2);
        Square from = static_cast<Square>(static_cast<int>(to) - 2 * push_dir);
        if (!(pinned & bitboard::sq_bb(from)) || (bitboard::line_bb(king_sq, from) & bitboard::sq_bb(to))) return true;
    }

    // 4. En passant
    if (pos.has_legal_ep()) return true;

    // 5. Sliders
    Bitboard diag = pos.pieces(us, BISHOP) | pos.pieces(us, QUEEN);
    while (diag) {
        Square from = bitboard::pop_lsb(diag);
        Bitboard targets = bitboard::bishop_attacks(from, occ) & target_mask;
        if (pinned & bitboard::sq_bb(from)) targets &= bitboard::line_bb(king_sq, from);
        if (targets) return true;
    }

    Bitboard ortho = pos.pieces(us, ROOK) | pos.pieces(us, QUEEN);
    while (ortho) {
        Square from = bitboard::pop_lsb(ortho);
        Bitboard targets = bitboard::rook_attacks(from, occ) & target_mask;
        if (pinned & bitboard::sq_bb(from)) targets &= bitboard::line_bb(king_sq, from);
        if (targets) return true;
    }

    // 6. Castling
    if (num_checkers == 0) {
        uint8_t rights = pos.castling_rights();
        if (us == WHITE) {
            if ((rights & CASTLE_WK) && is_castle_legal(pos, WHITE, king_sq, pos.castle_rook_sq(0), true)) return true;
            if ((rights & CASTLE_WQ) && is_castle_legal(pos, WHITE, king_sq, pos.castle_rook_sq(1), false)) return true;
        } else {
            if ((rights & CASTLE_BK) && is_castle_legal(pos, BLACK, king_sq, pos.castle_rook_sq(2), true)) return true;
            if ((rights & CASTLE_BQ) && is_castle_legal(pos, BLACK, king_sq, pos.castle_rook_sq(3), false)) return true;
        }
    }

    return false;
}

uint64_t perft(Board& pos, int depth) {
    if (depth <= 0) return depth == 0 ? 1 : 0;
    MoveList list;
    generate_legal(pos, list);
    if (depth == 1) return static_cast<uint64_t>(list.count);

    uint64_t nodes = 0;
    for (int i = 0; i < list.count; ++i) {
        pos.make_move(list.moves[i]);
        nodes += perft(pos, depth - 1);
        pos.unmake_move();
    }
    return nodes;
}

uint64_t perft_divide(Board& pos, int depth) {
    if (depth <= 0) {
        const uint64_t total = perft(pos, depth);
        std::cout << "\nNodes searched: " << total << "\n";
        return total;
    }
    MoveList list;
    generate_legal(pos, list);
    uint64_t total = 0;
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        std::string uci = pos.move_to_uci(m);
        pos.make_move(m);
        uint64_t n = (depth <= 1) ? 1 : perft(pos, depth - 1);
        pos.unmake_move();
        total += n;
        std::cout << uci << ": " << n << "\n";
    }
    std::cout << "\nNodes searched: " << total << "\n";
    return total;
}

bool run_is_legal_selftest() {
    const char* fens[] = {
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "7k/P7/8/8/8/8/8/K7 w - - 0 1",
        "1r5k/P7/8/8/8/8/8/K7 w - - 0 1",
        "7k/8/8/8/8/8/8/rRK2R2 w BF - 0 1",
        "r2k3r/pp1ppppp/2n2n2/2p5/2P5/2N2N2/PP1PPPPP/R2K3R w AHah - 0 1",
        "k7/8/8/8/8/8/8/4KR1R w F - 0 1",
        "7k/8/8/8/8/8/1q6/KR6 w - - 0 1",
    };

    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    for (const char* f : fens) {
        Board pos;
        if (!pos.set_fen(f, true)) return false;

        MoveList legal, noisy, quiets;
        generate_legal(pos, legal);
        generate_noisy(pos, noisy);
        generate_quiets(pos, quiets);

        // Verify partition: legal == noisy U quiets (disjoint)
        if (noisy.count + quiets.count != legal.count) {
            std::cerr << "FAIL: noisy+quiets count mismatch on " << f
                      << " noisy=" << noisy.count << " quiets=" << quiets.count
                      << " legal=" << legal.count << "\n";
            return false;
        }

        // Every legal move must pass is_legal
        for (Move m : legal) {
            if (!is_legal(pos, m) || pos.uci_to_move(pos.move_to_uci(m)) != m) {
                std::cerr << "FAIL: legality or UCI round trip for " << pos.move_to_uci(m)
                          << " on " << f << "\n";
                return false;
            }
        }

        // Fuzz 4,500 random 16-bit moves per FEN (~50k total)
        auto in_legal = [&](Move m) {
            for (Move lm : legal) if (lm == m) return true;
            return false;
        };
        for (int i = 0; i < 4500; ++i) {
            Move rm = static_cast<Move>(next_u64() & 0xFFFFU);
            bool got = is_legal(pos, rm);
            bool exp = in_legal(rm);
            if (got != exp) {
                std::cerr << "FAIL: is_legal fuzz mismatch move=0x" << std::hex << rm << std::dec
                          << " got=" << got << " exp=" << exp << " on " << f << "\n";
                return false;
            }
        }
    }
    return true;
}

} // namespace nekochess::movegen
