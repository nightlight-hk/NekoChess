#include "movegen.h"

#include <iostream>

namespace nekochess::movegen {

namespace {

Bitboard compute_pinned(const Board& pos, Color us, Square king_sq) {
    Bitboard pinned = 0;
    Color them = ~us;
    Bitboard occ = pos.occupied();
    Bitboard our_pieces = pos.pieces(us);

    Bitboard ortho_attackers = (pos.pieces(them, ROOK) | pos.pieces(them, QUEEN)) &
                               bitboard::rook_attacks(king_sq, pos.pieces(them));
    Bitboard diag_attackers = (pos.pieces(them, BISHOP) | pos.pieces(them, QUEEN)) &
                              bitboard::bishop_attacks(king_sq, pos.pieces(them));

    Bitboard potential = ortho_attackers | diag_attackers;
    while (potential) {
        Square sq = bitboard::pop_lsb(potential);
        Bitboard between = bitboard::between_bb(king_sq, sq) & occ;
        if (between && !bitboard::more_than_one(between) && (between & our_pieces)) {
            pinned |= between;
        }
    }
    return pinned;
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
void generate_moves_impl(const Board& pos, MoveList& list) {
    list.clear();
    Color us = pos.side_to_move();
    Color them = ~us;
    Square king_sq = pos.king_square(us);
    Bitboard occ = pos.occupied();
    Bitboard our_pieces = pos.pieces(us);
    Bitboard their_pieces = pos.pieces(them);

    Bitboard checkers = pos.checkers_to(us);
    int num_checkers = bitboard::popcount(checkers);

    // King moves (always legal if destination not attacked without king)
    Bitboard occ_no_king = occ ^ bitboard::sq_bb(king_sq);
    Bitboard k_targets = bitboard::king_attacks(king_sq) & ~our_pieces;
    if constexpr (NoisyOnly) {
        if (num_checkers == 0) k_targets &= their_pieces;
    }
    while (k_targets) {
        Square to = bitboard::pop_lsb(k_targets);
        if (!pos.is_square_attacked(to, them, occ_no_king)) {
            MoveFlag flag = (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
            list.push(make_move(king_sq, to, flag));
        }
    }

    // Double check: only king moves are legal
    if (num_checkers > 1) return;

    Bitboard pinned = compute_pinned(pos, us, king_sq);
    Bitboard target_mask = ~our_pieces;
    if (num_checkers == 1) {
        Square chk_sq = bitboard::lsb(checkers);
        target_mask = bitboard::between_bb(king_sq, chk_sq) | bitboard::sq_bb(chk_sq);
    }

    Bitboard non_pawn_target = target_mask;
    if constexpr (NoisyOnly) {
        if (num_checkers == 0) non_pawn_target &= their_pieces;
    }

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
    if (!NoisyOnly || num_checkers == 1) {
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
            MoveFlag flag = (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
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
            MoveFlag flag = (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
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
            MoveFlag flag = (their_pieces & bitboard::sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET;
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
}

} // namespace

void generate_legal(const Board& pos, MoveList& list) {
    generate_moves_impl<false>(pos, list);
}

void generate_noisy(const Board& pos, MoveList& list) {
    generate_moves_impl<true>(pos, list);
}

bool has_legal_move(const Board& pos) {
    Color us = pos.side_to_move();
    Color them = ~us;
    Square king_sq = pos.king_square(us);
    Bitboard occ = pos.occupied();
    Bitboard our_pieces = pos.pieces(us);

    Bitboard checkers = pos.checkers_to(us);
    int num_checkers = bitboard::popcount(checkers);

    // 1. Check legal king moves first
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
    if (depth == 0) return 1;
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

} // namespace nekochess::movegen
