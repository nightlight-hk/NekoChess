#include "board.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "zobrist.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <iostream>
#include <sstream>
#include <vector>

namespace nekochess {

namespace {

constexpr char PIECE_CHARS[] = "PNBRQKpnbrqk";

Piece char_to_piece(char ch) {
    for (int i = 0; i < PIECE_NB; ++i) {
        if (PIECE_CHARS[i] == ch) return static_cast<Piece>(i);
    }
    return NO_PIECE;
}

char piece_to_char(Piece p) {
    return (p < PIECE_NB) ? PIECE_CHARS[p] : '?';
}

char promo_char(PieceType pt) {
    switch (pt) {
        case KNIGHT: return 'n';
        case BISHOP: return 'b';
        case ROOK:   return 'r';
        case QUEEN:  return 'q';
        default:     return '\0';
    }
}

} // namespace

Board::Board() {
    reserve_search_plies();
    set_fen(STARTPOS_FEN, false);
}

void Board::clear() {
    for (int i = 0; i < PIECE_TYPE_NB; ++i) pieces_bb_[i] = 0;
    for (int i = 0; i < COLOR_NB; ++i) {
        color_bb_[i] = 0;
        king_sq_[i] = SQ_NONE;
    }
    for (int s = 0; s < SQUARE_NB; ++s) {
        mailbox_[s] = NO_PIECE;
        castling_rights_mask_[s] = CASTLE_ANY;
    }
    for (int i = 0; i < 4; ++i) castle_rook_sq_[i] = SQ_NONE;
    stm_ = WHITE;
    castling_rights_ = CASTLE_NONE;
    ep_sq_ = SQ_NONE;
    ep_hashed_ = false;
    state_ = {};
    fullmove_number_ = 1;
    chess960_ = false;
    phase_ = 0;
    undo_stack_.clear();
}

Key Board::castling_hash(uint8_t rights) const {
    Key h = 0;
    if ((rights & CASTLE_WK) && castle_rook_sq_[0] != SQ_NONE)
        h ^= zobrist::CASTLE_ROOK_FILE[0][file_of(castle_rook_sq_[0])];
    if ((rights & CASTLE_WQ) && castle_rook_sq_[1] != SQ_NONE)
        h ^= zobrist::CASTLE_ROOK_FILE[1][file_of(castle_rook_sq_[1])];
    if ((rights & CASTLE_BK) && castle_rook_sq_[2] != SQ_NONE)
        h ^= zobrist::CASTLE_ROOK_FILE[2][file_of(castle_rook_sq_[2])];
    if ((rights & CASTLE_BQ) && castle_rook_sq_[3] != SQ_NONE)
        h ^= zobrist::CASTLE_ROOK_FILE[3][file_of(castle_rook_sq_[3])];
    return h;
}

bool Board::has_legal_ep() const {
    if (ep_sq_ == SQ_NONE) return false;
    Color us = stm_;
    Color them = ~us;
    Square ksq = king_sq_[us];
    Square cap_sq = static_cast<Square>(ep_sq_ ^ 8);
    Bitboard occ_base = occupied();
    Bitboard attackers = bitboard::pawn_attacks(them, ep_sq_) & pieces(us, PAWN);
    while (attackers) {
        Square from = bitboard::pop_lsb(attackers);
        Bitboard occ = (occ_base ^ bitboard::sq_bb(from) ^ bitboard::sq_bb(cap_sq)) | bitboard::sq_bb(ep_sq_);
        if (!is_square_attacked(ksq, them, occ)) return true;
    }
    return false;
}

Key Board::tt_key(int tablebase_pieces) const {
    // A WDL result at clock zero cannot be reused at a nonzero clock.
    // Keep the normal middlegame sharing policy outside tablebase material.
    if (state_.halfmove_clock >= 50 ||
        (tablebase_pieces > 0 && state_.halfmove_clock > 0 &&
         bitboard::popcount(occupied()) <= tablebase_pieces)) {
        return state_.hash ^ zobrist::HALFMOVE[std::min(state_.halfmove_clock, 100)];
    }
    return state_.hash;
}

void Board::put_piece(Piece p, Square sq) {
    assert(p < PIECE_NB && sq < SQUARE_NB);
    assert(mailbox_[sq] == NO_PIECE);
    Color c = color_of(p);
    PieceType pt = type_of(p);
    Bitboard b = bitboard::sq_bb(sq);
    pieces_bb_[pt] |= b;
    color_bb_[c] |= b;
    mailbox_[sq] = p;
    if (pt == KING) king_sq_[c] = sq;
    Key psq = zobrist::PSQ[p][sq];
    state_.hash ^= psq;
    if (pt == PAWN) state_.pawn_key ^= psq;
    else state_.nonpawn_key[c] ^= psq;
    state_.psq[c] += eval::PSQ[p][sq];
    phase_ += eval::piece_phase(pt);
}

void Board::remove_piece(Square sq) {
    assert(sq < SQUARE_NB);
    Piece p = mailbox_[sq];
    assert(p < PIECE_NB);
    Color c = color_of(p);
    PieceType pt = type_of(p);
    Bitboard b = bitboard::sq_bb(sq);
    pieces_bb_[pt] ^= b;
    color_bb_[c] ^= b;
    mailbox_[sq] = NO_PIECE;
    Key psq = zobrist::PSQ[p][sq];
    state_.hash ^= psq;
    if (pt == PAWN) state_.pawn_key ^= psq;
    else state_.nonpawn_key[c] ^= psq;
    state_.psq[c] -= eval::PSQ[p][sq];
    phase_ -= eval::piece_phase(pt);
}

void Board::move_piece(Piece p, Square from, Square to) {
    assert(mailbox_[from] == p && mailbox_[to] == NO_PIECE);
    const Color c = color_of(p);
    const PieceType pt = type_of(p);
    const Bitboard change = bitboard::sq_bb(from) | bitboard::sq_bb(to);
    pieces_bb_[pt] ^= change;
    color_bb_[c] ^= change;
    mailbox_[from] = NO_PIECE;
    mailbox_[to] = p;
    if (pt == KING) king_sq_[c] = to;
    const Key delta = zobrist::PSQ[p][from] ^ zobrist::PSQ[p][to];
    state_.hash ^= delta;
    if (pt == PAWN) state_.pawn_key ^= delta;
    else state_.nonpawn_key[c] ^= delta;
    state_.psq[c] += eval::PSQ[p][to] - eval::PSQ[p][from];
}

void Board::update_castling_masks() {
    for (int s = 0; s < SQUARE_NB; ++s) castling_rights_mask_[s] = CASTLE_ANY;

    if (king_sq_[WHITE] != SQ_NONE) {
        castling_rights_mask_[king_sq_[WHITE]] &= static_cast<uint8_t>(~(CASTLE_WK | CASTLE_WQ));
    }
    if (king_sq_[BLACK] != SQ_NONE) {
        castling_rights_mask_[king_sq_[BLACK]] &= static_cast<uint8_t>(~(CASTLE_BK | CASTLE_BQ));
    }
    if ((castling_rights_ & CASTLE_WK) && castle_rook_sq_[0] != SQ_NONE)
        castling_rights_mask_[castle_rook_sq_[0]] &= static_cast<uint8_t>(~CASTLE_WK);
    if ((castling_rights_ & CASTLE_WQ) && castle_rook_sq_[1] != SQ_NONE)
        castling_rights_mask_[castle_rook_sq_[1]] &= static_cast<uint8_t>(~CASTLE_WQ);
    if ((castling_rights_ & CASTLE_BK) && castle_rook_sq_[2] != SQ_NONE)
        castling_rights_mask_[castle_rook_sq_[2]] &= static_cast<uint8_t>(~CASTLE_BK);
    if ((castling_rights_ & CASTLE_BQ) && castle_rook_sq_[3] != SQ_NONE)
        castling_rights_mask_[castle_rook_sq_[3]] &= static_cast<uint8_t>(~CASTLE_BQ);
}

bool Board::set_fen(std::string_view fen, bool is_chess960) {
    std::istringstream iss{ std::string(fen) };
    std::string board_part, stm_part, castle_part, ep_part;
    if (!(iss >> board_part >> stm_part)) return false;
    if (!(iss >> castle_part)) castle_part = "-";
    if (!(iss >> ep_part)) ep_part = "-";
    int hmc = 0, fmn = 1;
    if (!(iss >> hmc)) hmc = 0;
    if (!(iss >> fmn)) fmn = 1;

    clear();
    chess960_ = is_chess960;

    int rank = 7;
    int file = 0;
    for (char ch : board_part) {
        if (ch == '/') {
            if (file != 8) return false;
            --rank;
            file = 0;
        } else if (std::isdigit(static_cast<unsigned char>(ch))) {
            if (ch < '1' || ch > '8') return false;
            file += ch - '0';
        } else {
            Piece p = char_to_piece(ch);
            if (p == NO_PIECE || rank < 0 || rank > 7 || file < 0 || file > 7) return false;
            if (type_of(p) == KING && king_sq_[color_of(p)] != SQ_NONE) return false;
            if (type_of(p) == PAWN && (rank == 0 || rank == 7)) return false;
            if (bitboard::popcount(color_bb_[color_of(p)]) >= 16) return false;
            put_piece(p, make_square(file, rank));
            ++file;
        }
    }
    if (rank != 0 || file != 8) return false;
    if (king_sq_[WHITE] == SQ_NONE || king_sq_[BLACK] == SQ_NONE) return false;

    if (stm_part == "w") {
        stm_ = WHITE;
    } else if (stm_part == "b") {
        stm_ = BLACK;
        state_.hash ^= zobrist::SIDE;
    } else {
        return false;
    }

    // A king left in check by the previous move would be capturable.
    if (checkers_to(~stm_)) return false;
    state_.checkers = checkers_to(stm_);

    // Parse castling rights (supports standard KQkq and Shredder-FEN / X-FEN A-H / a-h)
    auto find_outer_rook = [&](Color c, bool kingside) -> Square {
        int r = (c == WHITE) ? 0 : 7;
        if (rank_of(king_sq_[c]) != r) return SQ_NONE;
        int kf = file_of(king_sq_[c]);
        Piece rook_piece = make_piece(c, ROOK);
        if (kingside) {
            for (int f = 7; f > kf; --f) {
                Square sq = make_square(f, r);
                if (mailbox_[sq] == rook_piece) return sq;
            }
        } else {
            for (int f = 0; f < kf; ++f) {
                Square sq = make_square(f, r);
                if (mailbox_[sq] == rook_piece) return sq;
            }
        }
        return SQ_NONE;
    };

    if (castle_part != "-") {
        for (char ch : castle_part) {
            if (ch == 'K') {
                Square rsq = find_outer_rook(WHITE, true);
                if (rsq != SQ_NONE) {
                    castling_rights_ |= CASTLE_WK;
                    castle_rook_sq_[0] = rsq;
                }
            } else if (ch == 'Q') {
                Square rsq = find_outer_rook(WHITE, false);
                if (rsq != SQ_NONE) {
                    castling_rights_ |= CASTLE_WQ;
                    castle_rook_sq_[1] = rsq;
                }
            } else if (ch == 'k') {
                Square rsq = find_outer_rook(BLACK, true);
                if (rsq != SQ_NONE) {
                    castling_rights_ |= CASTLE_BK;
                    castle_rook_sq_[2] = rsq;
                }
            } else if (ch == 'q') {
                Square rsq = find_outer_rook(BLACK, false);
                if (rsq != SQ_NONE) {
                    castling_rights_ |= CASTLE_BQ;
                    castle_rook_sq_[3] = rsq;
                }
            } else if (ch >= 'A' && ch <= 'H') {
                int rf = ch - 'A';
                Square rsq = make_square(rf, 0);
                if (mailbox_[rsq] == W_ROOK && king_sq_[WHITE] != SQ_NONE && rank_of(king_sq_[WHITE]) == 0) {
                    chess960_ = true;
                    if (rf > file_of(king_sq_[WHITE])) {
                        castling_rights_ |= CASTLE_WK;
                        castle_rook_sq_[0] = rsq;
                    } else if (rf < file_of(king_sq_[WHITE])) {
                        castling_rights_ |= CASTLE_WQ;
                        castle_rook_sq_[1] = rsq;
                    }
                }
            } else if (ch >= 'a' && ch <= 'h') {
                int rf = ch - 'a';
                Square rsq = make_square(rf, 7);
                if (mailbox_[rsq] == B_ROOK && king_sq_[BLACK] != SQ_NONE && rank_of(king_sq_[BLACK]) == 7) {
                    chess960_ = true;
                    if (rf > file_of(king_sq_[BLACK])) {
                        castling_rights_ |= CASTLE_BK;
                        castle_rook_sq_[2] = rsq;
                    } else if (rf < file_of(king_sq_[BLACK])) {
                        castling_rights_ |= CASTLE_BQ;
                        castle_rook_sq_[3] = rsq;
                    }
                }
            }
        }
    }
    state_.hash ^= castling_hash(castling_rights_);
    update_castling_masks();

    if (ep_part != "-" && ep_part.size() == 2) {
        int ef = ep_part[0] - 'a';
        int er = ep_part[1] - '1';
        if (ef >= 0 && ef < 8 && er == (stm_ == WHITE ? 5 : 2) &&
            mailbox_[make_square(ef, er)] == NO_PIECE &&
            mailbox_[make_square(ef, er ^ 1)] == make_piece(~stm_, PAWN)) {
            ep_sq_ = make_square(ef, er);
            ep_hashed_ = has_legal_ep();
            if (ep_hashed_) {
                state_.hash ^= zobrist::EP_FILE[ef];
            }
        }
    }

    state_.halfmove_clock = std::clamp(hmc, 0, 1000000000);
    fullmove_number_ = std::clamp(fmn, 1, 1000000000);

    if (nnue_state_ && nnue::is_loaded()) {
        nnue_state_->reset(*this, *nnue::current_network());
    }

    assert(verify_consistency());
    return true;
}

std::string Board::to_fen() const {
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    fen += static_cast<char>('0' + empty);
                    empty = 0;
                }
                fen += piece_to_char(p);
            }
        }
        if (empty > 0) fen += static_cast<char>('0' + empty);
        if (r > 0) fen += '/';
    }

    fen += (stm_ == WHITE) ? " w " : " b ";

    std::string cs;
    if (!chess960_) {
        if (castling_rights_ & CASTLE_WK) cs += 'K';
        if (castling_rights_ & CASTLE_WQ) cs += 'Q';
        if (castling_rights_ & CASTLE_BK) cs += 'k';
        if (castling_rights_ & CASTLE_BQ) cs += 'q';
    } else {
        if (castling_rights_ & CASTLE_WK) cs += static_cast<char>('A' + file_of(castle_rook_sq_[0]));
        if (castling_rights_ & CASTLE_WQ) cs += static_cast<char>('A' + file_of(castle_rook_sq_[1]));
        if (castling_rights_ & CASTLE_BK) cs += static_cast<char>('a' + file_of(castle_rook_sq_[2]));
        if (castling_rights_ & CASTLE_BQ) cs += static_cast<char>('a' + file_of(castle_rook_sq_[3]));
    }
    fen += cs.empty() ? "-" : cs;
    fen += ' ';
    fen += (ep_sq_ == SQ_NONE) ? "-" : square_to_string(ep_sq_);
    fen += ' ' + std::to_string(state_.halfmove_clock) + ' ' + std::to_string(fullmove_number_);
    return fen;
}

std::string Board::pretty() const {
    std::ostringstream oss;
    oss << "\n +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        oss << " |";
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            oss << ' ' << (p == NO_PIECE ? ' ' : piece_to_char(p)) << " |";
        }
        oss << ' ' << (r + 1) << "\n +---+---+---+---+---+---+---+---+\n";
    }
    oss << "   a   b   c   d   e   f   g   h\n\n";
    oss << "FEN: " << to_fen() << "\n";
    oss << "Zobrist: 0x" << std::hex << state_.hash << std::dec << "\n";
    return oss.str();
}

UndoInfo& Board::save_state(Move m, Piece moved) {
    // Save the contiguous reversible state in one copy. Aggregate
    // construction avoids zeroing a 64-byte slot before filling it.
    undo_stack_.push_back({state_, m, moved, NO_PIECE, castling_rights_, ep_sq_, ep_hashed_, phase_});
    return undo_stack_.back();
}

void Board::make_move(Move m) {
    Square from = from_sq(m);
    Square to = to_sq(m);
    MoveFlag flag = move_flag(m);
    Color us = stm_;
    Color them = ~us;
    Piece moved = mailbox_[from];
    assert(moved != NO_PIECE && color_of(moved) == us);

    UndoInfo& saved = save_state(m, moved);

    // Clear old EP hash
    if (ep_hashed_) {
        state_.hash ^= zobrist::EP_FILE[file_of(ep_sq_)];
        ep_hashed_ = false;
    }
    ep_sq_ = SQ_NONE;

    ++state_.halfmove_clock;
    ++state_.plies_from_null;
    if (type_of(moved) == PAWN) state_.halfmove_clock = 0;

    if (flag == FLAG_CASTLE) {
        // Internal castling encoding: from = king_sq, to = rook_sq
        bool kingside = (to > from);
        Square k_dst = relative_square(us, kingside ? G1 : C1);
        Square r_dst = relative_square(us, kingside ? F1 : D1);
        Piece rook = make_piece(us, ROOK);

        assert(type_of(moved) == KING);
        assert(mailbox_[to] == rook);

        // CRITICAL Chess960 order: remove BOTH before placing BOTH
        remove_piece(from);
        remove_piece(to);

        put_piece(moved, k_dst);
        put_piece(rook, r_dst);

        castling_rights_ &= castling_rights_mask_[from];
    } else {
        if (flag == FLAG_ENPASSANT) {
            Square cap_sq = static_cast<Square>(to ^ 8);
            Piece cap = mailbox_[cap_sq];
            assert(cap == make_piece(them, PAWN));
            saved.captured_piece = cap;
            remove_piece(cap_sq);
            state_.halfmove_clock = 0;
        } else if (is_capture(m)) {
            Piece cap = mailbox_[to];
            assert(cap != NO_PIECE && color_of(cap) == them && type_of(cap) != KING);
            saved.captured_piece = cap;
            remove_piece(to);
            state_.halfmove_clock = 0;
        }

        if (is_promotion(m)) {
            Piece placed = make_piece(us, promo_piece_type(m));
            remove_piece(from);
            put_piece(placed, to);
        } else {
            move_piece(moved, from, to);
        }

        if (flag == FLAG_DOUBLE_PUSH) {
            ep_sq_ = static_cast<Square>((static_cast<int>(from) + static_cast<int>(to)) / 2);
        }

        castling_rights_ &= castling_rights_mask_[from];
        castling_rights_ &= castling_rights_mask_[to];
    }

    if (saved.castling_rights != castling_rights_) {
        state_.hash ^= castling_hash(saved.castling_rights ^ castling_rights_);
    }

    if (us == BLACK) ++fullmove_number_;
    stm_ = them;
    state_.checkers = checkers_to(stm_);
    state_.hash ^= zobrist::SIDE;

    // Hash EP only if the side now to move has a legal en-passant capture
    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        ep_hashed_ = true;
        state_.hash ^= zobrist::EP_FILE[file_of(ep_sq_)];
    }

    // Assemble the feature delta once, directly in its destination.
    // The victim always comes first, including for en passant. The
    // two-ply recapture shortcut relies on that ordering.
    if (nnue_state_ && nnue::is_loaded()) {
        auto& dp = nnue_state_->push_lazy();
        dp.king_sq[WHITE] = king_sq_[WHITE];
        dp.king_sq[BLACK] = king_sq_[BLACK];
        if (flag == FLAG_CASTLE) {
            dp.rem_count = dp.add_count = 2;
            dp.rem_p[0] = dp.add_p[0] = moved;
            dp.rem_p[1] = dp.add_p[1] = make_piece(us, ROOK);
            dp.rem_sq[0] = from;
            dp.rem_sq[1] = to;
            dp.add_sq[0] = king_sq_[us];
            dp.add_sq[1] = relative_square(us, to > from ? F1 : D1);
        } else {
            const int captured = saved.captured_piece != NO_PIECE;
            dp.rem_count = 1 + captured;
            dp.add_count = 1;
            dp.rem_p[0] = saved.captured_piece;
            dp.rem_sq[0] = is_enpassant(m) ? static_cast<Square>(to ^ 8) : to;
            dp.rem_p[captured] = moved;
            dp.rem_sq[captured] = from;
            dp.add_p[0] = mailbox_[to];
            dp.add_sq[0] = to;
        }
    }

    assert(verify_consistency());
}

void Board::unmake_move() {
    assert(!undo_stack_.empty());
    const UndoInfo& u = undo_stack_.back();
    if (u.moved_piece == NO_PIECE) {
        unmake_null_move();
        return;
    }
    assert(u.move != MOVE_NONE);

    if (nnue_state_ != nullptr && nnue::is_loaded()) {
        nnue_state_->pop();
    }

    Move m = u.move;
    Square from = from_sq(m);
    Square to = to_sq(m);
    MoveFlag flag = move_flag(m);

    stm_ = ~stm_;
    Color us = stm_;

    if (flag == FLAG_CASTLE) {
        bool kingside = (to > from);
        Square k_dst = relative_square(us, kingside ? G1 : C1);
        Square r_dst = relative_square(us, kingside ? F1 : D1);
        Piece king = make_piece(us, KING);
        Piece rook = make_piece(us, ROOK);

        // Remove BOTH before placing BOTH (Chess960 safe)
        Bitboard bk_dst = bitboard::sq_bb(k_dst);
        Bitboard br_dst = bitboard::sq_bb(r_dst);
        pieces_bb_[KING] ^= bk_dst;
        color_bb_[us] ^= bk_dst;
        mailbox_[k_dst] = NO_PIECE;

        pieces_bb_[ROOK] ^= br_dst;
        color_bb_[us] ^= br_dst;
        mailbox_[r_dst] = NO_PIECE;

        Bitboard bk_src = bitboard::sq_bb(from);
        Bitboard br_src = bitboard::sq_bb(to);
        pieces_bb_[KING] |= bk_src;
        color_bb_[us] |= bk_src;
        mailbox_[from] = king;
        king_sq_[us] = from;

        pieces_bb_[ROOK] |= br_src;
        color_bb_[us] |= br_src;
        mailbox_[to] = rook;
    } else {
        const PieceType moved_pt = type_of(u.moved_piece);
        const Bitboard bto = bitboard::sq_bb(to);
        const Bitboard bfrom = bitboard::sq_bb(from);
        if (is_promotion(m)) {
            pieces_bb_[promo_piece_type(m)] ^= bto;
            pieces_bb_[PAWN] |= bfrom;
        } else {
            pieces_bb_[moved_pt] ^= bfrom | bto;
        }
        color_bb_[us] ^= bfrom | bto;
        mailbox_[to] = NO_PIECE;
        mailbox_[from] = u.moved_piece;
        if (moved_pt == KING) king_sq_[us] = from;

        if (u.captured_piece != NO_PIECE) {
            Color cap_c = color_of(u.captured_piece);
            PieceType cap_pt = type_of(u.captured_piece);
            const Square cap_sq = is_enpassant(m) ? static_cast<Square>(to ^ 8) : to;
            Bitboard bcap = bitboard::sq_bb(cap_sq);
            pieces_bb_[cap_pt] |= bcap;
            color_bb_[cap_c] |= bcap;
            mailbox_[cap_sq] = u.captured_piece;
        }
    }

    castling_rights_ = u.castling_rights;
    ep_sq_ = u.ep_sq;
    ep_hashed_ = u.ep_hashed;
    state_ = u.state;
    fullmove_number_ -= (stm_ == BLACK);
    phase_ = u.phase;
    undo_stack_.pop_back();

    assert(verify_consistency());
}

void Board::make_null_move() {
    save_state(MOVE_NONE, NO_PIECE);

    if (ep_hashed_) {
        state_.hash ^= zobrist::EP_FILE[file_of(ep_sq_)];
        ep_hashed_ = false;
    }
    ep_sq_ = SQ_NONE;
    // Do NOT increment state_.halfmove_clock on a synthetic null pass
    state_.plies_from_null = 0;
    if (stm_ == BLACK) ++fullmove_number_;
    stm_ = ~stm_;
    state_.checkers = 0; // the previous mover cannot have left their own king in check
    state_.hash ^= zobrist::SIDE;

    assert(verify_consistency());
}

void Board::unmake_null_move() {
    assert(!undo_stack_.empty());
    const UndoInfo& u = undo_stack_.back();
    assert(u.move == MOVE_NONE);

    stm_ = ~stm_;
    ep_sq_ = u.ep_sq;
    ep_hashed_ = u.ep_hashed;
    state_ = u.state;
    fullmove_number_ -= (stm_ == BLACK);
    undo_stack_.pop_back();

    assert(verify_consistency());
}

Bitboard Board::attackers_to(Square sq, Bitboard occ) const {
    Bitboard attackers = 0;
    attackers |= bitboard::pawn_attacks(BLACK, sq) & pieces(WHITE, PAWN);
    attackers |= bitboard::pawn_attacks(WHITE, sq) & pieces(BLACK, PAWN);
    attackers |= bitboard::knight_attacks(sq) & pieces(KNIGHT);
    attackers |= bitboard::king_attacks(sq) & pieces(KING);
    attackers |= bitboard::bishop_attacks(sq, occ) & (pieces(BISHOP) | pieces(QUEEN));
    attackers |= bitboard::rook_attacks(sq, occ) & (pieces(ROOK) | pieces(QUEEN));
    return attackers;
}

bool Board::is_square_attacked(Square sq, Color by_color, Bitboard occ) const {
    Bitboard them = color_bb_[by_color] & occ;
    if (bitboard::pawn_attacks(~by_color, sq) & pieces_bb_[PAWN] & them) return true;
    if (bitboard::knight_attacks(sq) & pieces_bb_[KNIGHT] & them) return true;
    if (bitboard::king_attacks(sq) & pieces_bb_[KING] & them) return true;
    Bitboard diag_sliders = (pieces_bb_[BISHOP] | pieces_bb_[QUEEN]) & them;
    if (diag_sliders && (bitboard::bishop_attacks(sq, occ) & diag_sliders)) return true;
    Bitboard ortho_sliders = (pieces_bb_[ROOK] | pieces_bb_[QUEEN]) & them;
    if (ortho_sliders && (bitboard::rook_attacks(sq, occ) & ortho_sliders)) return true;
    return false;
}

Bitboard Board::checkers_to(Color side) const {
    const Square k = king_sq_[side];
    const Bitboard occ = occupied();
    const Bitboard attackers = (bitboard::pawn_attacks(side, k) & pieces_bb_[PAWN]) |
        (bitboard::knight_attacks(k) & pieces_bb_[KNIGHT]) |
        (bitboard::king_attacks(k) & pieces_bb_[KING]) |
        (bitboard::bishop_attacks(k, occ) & (pieces_bb_[BISHOP] | pieces_bb_[QUEEN])) |
        (bitboard::rook_attacks(k, occ) & (pieces_bb_[ROOK] | pieces_bb_[QUEEN]));
    return attackers & color_bb_[~side];
}

// A single intervening friendly piece is pinned to our king or can
// uncover a check on theirs. A second blocker rules out even a far slider.
Bitboard Board::slider_blockers(Square king, Color sliders, Color blockers) const {
    const auto rays = bitboard::EMPTY_RAYS[king];
    Bitboard candidates = ((rays.diagonal & (pieces(BISHOP) | pieces(QUEEN))) |
                           (rays.straight & (pieces(ROOK) | pieces(QUEEN)))) & pieces(sliders);
    Bitboard result = 0;
    while (candidates) {
        const Square sq = bitboard::pop_lsb(candidates);
        const Bitboard between = bitboard::between_bb(king, sq) & occupied();
        if (!bitboard::more_than_one(between)) result |= between;
    }
    return result & pieces(blockers);
}

bool Board::gives_check(Move m) const {
    // Fast exact check by checking direct and discovered checks on enemy king
    Color us = stm_;
    Color them = ~us;
    Square their_k = king_sq_[them];
    Square from = from_sq(m);
    Square to = to_sq(m);
    MoveFlag flag = move_flag(m);
    Bitboard occ = occupied();

    if (flag == FLAG_CASTLE) {
        bool kingside = (to > from);
        Square k_dst = relative_square(us, kingside ? G1 : C1);
        Square r_dst = relative_square(us, kingside ? F1 : D1);
        Bitboard new_occ = (occ ^ bitboard::sq_bb(from) ^ bitboard::sq_bb(to)) |
                           bitboard::sq_bb(k_dst) | bitboard::sq_bb(r_dst);
        return (bitboard::rook_attacks(r_dst, new_occ) & bitboard::sq_bb(their_k)) != 0;
    }

    PieceType pt = is_promotion(m) ? promo_piece_type(m) : type_of(mailbox_[from]);
    Bitboard new_occ = (occ ^ bitboard::sq_bb(from)) | bitboard::sq_bb(to);
    if (flag == FLAG_ENPASSANT) {
        new_occ ^= bitboard::sq_bb(static_cast<Square>(to ^ 8));
    }

    const Bitboard dst = bitboard::sq_bb(to);
    if (pt == PAWN && (bitboard::pawn_attacks(them, their_k) & dst)) return true;
    if (pt == KNIGHT && (bitboard::knight_attacks(their_k) & dst)) return true;

    // Test direct and discovered slider checks together from the king.
    const Bitboard stationary = color_bb_[us] ^ bitboard::sq_bb(from);
    Bitboard diagonal = (pieces(BISHOP) | pieces(QUEEN)) & stationary;
    Bitboard straight = (pieces(ROOK) | pieces(QUEEN)) & stationary;
    if (pt == BISHOP || pt == QUEEN) diagonal |= dst;
    if (pt == ROOK || pt == QUEEN) straight |= dst;
    const auto rays = bitboard::EMPTY_RAYS[their_k];
    return ((rays.diagonal & diagonal) && (bitboard::bishop_attacks(their_k, new_occ) & diagonal)) ||
           ((rays.straight & straight) && (bitboard::rook_attacks(their_k, new_occ) & straight));
}

void Board::set_helper_root(const Board& root) {
    *this = root;
    nnue_state_ = nullptr;
    // Helpers never undo game moves. Retain the entire range accessible to
    // is_repetition(), trimming once before the pool copies this snapshot.
    const int keep = std::min({state_.halfmove_clock, state_.plies_from_null, undo_count()});
    undo_stack_.erase(undo_stack_.begin(), undo_stack_.end() - keep);
}

bool Board::is_repetition(int search_ply) const {
    // A position cannot repeat in two real plies. Captures, pawn
    // moves, a null pass and a fresh FEN all shorten the window.
    const int reversible = std::min(state_.halfmove_clock, state_.plies_from_null);
    if (reversible < 4) return false;
    const int limit = std::min(reversible, undo_count());
    int seen = 0;
    for (int i = 4; i <= limit; i += 2) {
        const UndoInfo& u = undo_stack_[undo_stack_.size() - static_cast<size_t>(i)];
        if (u.state.hash == state_.hash) {
            if (i <= search_ply) return true; // 2-fold within search tree
            ++seen;
            if (seen >= 2) return true; // 3-fold overall
        }
    }
    return false;
}

bool Board::is_insufficient_material() const {
    if (pieces_bb_[PAWN] | pieces_bb_[ROOK] | pieces_bb_[QUEEN]) return false;
    if (pieces_bb_[KNIGHT] == 0) {
        Bitboard b = pieces_bb_[BISHOP];
        if (b == 0) return true; // K vs K
        constexpr Bitboard LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        return (b & LIGHT_SQ) == b || (b & ~LIGHT_SQ) == b; // All bishops on one color complex
    }
    return pieces_bb_[BISHOP] == 0 && bitboard::popcount(pieces_bb_[KNIGHT]) <= 1; // K+N vs K
}

Key Board::compute_hash() const {
    Key h = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        if (mailbox_[s] != NO_PIECE) h ^= zobrist::PSQ[mailbox_[s]][s];
    }
    h ^= castling_hash(castling_rights_);
    if (has_legal_ep()) h ^= zobrist::EP_FILE[file_of(ep_sq_)];
    if (stm_ == BLACK) h ^= zobrist::SIDE;
    return h;
}

bool Board::verify_consistency() const {
#ifdef DEBUG
    if (state_.checkers != (attackers_to(king_sq_[stm_], occupied()) & color_bb_[~stm_])) {
        std::cerr << "Cached checkers mismatch! FEN=" << to_fen() << "\n";
        return false;
    }
    if (compute_hash() != state_.hash) {
        std::cerr << "Hash mismatch! incremental=0x" << std::hex << state_.hash
                  << " computed=0x" << compute_hash() << std::dec
                  << " FEN=" << to_fen() << "\n";
        return false;
    }
    int rmg[2] = { 0, 0 }, reg[2] = { 0, 0 }, rphase = 0;
    Key rpawn = 0;
    Key rnonpawn[COLOR_NB] = { 0, 0 };
    for (int s = 0; s < SQUARE_NB; ++s) {
        Piece p = mailbox_[s];
        if (p == NO_PIECE) continue;
        Color c = color_of(p);
        PieceType pt = type_of(p);
        Key psq = zobrist::PSQ[p][s];
        if (pt == PAWN) rpawn ^= psq;
        else rnonpawn[c] ^= psq;
        rmg[c] += eval::psq_mg(p, static_cast<Square>(s));
        reg[c] += eval::psq_eg(p, static_cast<Square>(s));
        rphase += eval::piece_phase(pt);
    }
    if (rpawn != state_.pawn_key || rnonpawn[WHITE] != state_.nonpawn_key[WHITE] || rnonpawn[BLACK] != state_.nonpawn_key[BLACK]) {
        std::cerr << "Correction key mismatch! FEN=" << to_fen() << "\n";
        return false;
    }
    if (rmg[0] != mg_score(WHITE) || rmg[1] != mg_score(BLACK) || reg[0] != eg_score(WHITE) || reg[1] != eg_score(BLACK) || rphase != phase_) {
        std::cerr << "PeSTO incremental mismatch! FEN=" << to_fen() << "\n";
        return false;
    }
    if (mailbox_[king_sq_[WHITE]] != W_KING || mailbox_[king_sq_[BLACK]] != B_KING) {
        std::cerr << "King square mismatch!\n";
        return false;
    }
#endif
    return true;
}

std::string Board::move_to_uci(Move m) const {
    if (m == MOVE_NONE) return "0000";
    Square from = from_sq(m);
    Square to = to_sq(m);
    if (is_castle(m) && !chess960_) {
        // The home rank is in the move itself, even later in a PV.
        to = make_square(to > from ? 6 : 2, rank_of(from));
    }
    std::string s{static_cast<char>('a' + file_of(from)), static_cast<char>('1' + rank_of(from)),
                  static_cast<char>('a' + file_of(to)), static_cast<char>('1' + rank_of(to))};
    if (is_promotion(m)) s += promo_char(promo_piece_type(m));
    return s;
}

Move Board::uci_to_move(std::string_view s) const {
    if (s.size() < 4 || s.size() > 5) return MOVE_NONE;
    auto square = [&](int i) {
        const unsigned file = s[i] - 'a', rank = s[i + 1] - '1';
        return file < 8 && rank < 8 ? make_square(file, rank) : SQ_NONE;
    };
    Square from = square(0), to = square(2);
    if (from == SQ_NONE || to == SQ_NONE || mailbox_[from] == NO_PIECE) return MOVE_NONE;
    const PieceType pt = type_of(mailbox_[from]);
    const bool capture = mailbox_[to] != NO_PIECE;
    MoveFlag flag = capture ? FLAG_CAPTURE : FLAG_QUIET;
    if (s.size() == 5) {
        constexpr std::string_view promos = "nbrq";
        const auto i = promos.find(s[4]);
        if (i == std::string_view::npos) return MOVE_NONE;
        flag = promo_flag(static_cast<PieceType>(KNIGHT + i), capture);
    } else if (pt == PAWN) {
        if (to == ep_sq_ && file_of(from) != file_of(to)) flag = FLAG_ENPASSANT;
        else if (std::abs(int(from) - int(to)) == 16) flag = FLAG_DOUBLE_PUSH;
    } else if (pt == KING) {
        if (mailbox_[to] == make_piece(stm_, ROOK)) flag = FLAG_CASTLE;
        else if (!chess960_ && from == relative_square(stm_, E1) &&
                 (to == relative_square(stm_, G1) || to == relative_square(stm_, C1))) {
            to = castle_rook_sq_[2 * stm_ + (to < from)];
            if (to == SQ_NONE) return MOVE_NONE;
            flag = FLAG_CASTLE;
        }
    }
    const Move m = nekochess::make_move(from, to, flag);
    return movegen::is_legal(*this, m) ? m : MOVE_NONE;
}

} // namespace nekochess
