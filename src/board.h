#pragma once

#include "bitboard.h"
#include "eval.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace nekochess {

namespace nnue {
struct State;
}

constexpr const char* STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// One cache line including the side-to-move checkers. A legal side has
// at most 16 pieces, each worth less than 1100 in either PeSTO table.
struct PositionState {
    Key hash;
    Key pawn_key;
    Key nonpawn_key[COLOR_NB];
    Bitboard checkers;
    int halfmove_clock;
    int plies_from_null;
    uint32_t psq[COLOR_NB];
};
static_assert(sizeof(PositionState) == 56);

struct UndoInfo {
    PositionState state;
    Move move;  // MOVE_NONE denotes a null move
    Piece moved_piece;
    Piece captured_piece;
    uint8_t castling_rights;
    Square ep_sq;
    bool ep_hashed;
    uint8_t phase;
};
static_assert(sizeof(UndoInfo) == 64);

class Board {
public:
    Board();

    bool set_fen(std::string_view fen, bool is_chess960 = false);
    std::string to_fen() const;
    std::string pretty() const;

    void make_move(Move m);
    void unmake_move();
    void make_null_move();
    void unmake_null_move();

    // Queries
    Color side_to_move() const { return stm_; }
    Piece piece_on(Square sq) const { return mailbox_[sq]; }
    Bitboard pieces(PieceType pt) const { return pieces_bb_[pt]; }
    Bitboard pieces(Color c) const { return color_bb_[c]; }
    Bitboard pieces(Color c, PieceType pt) const { return color_bb_[c] & pieces_bb_[pt]; }
    Bitboard occupied() const { return color_bb_[WHITE] | color_bb_[BLACK]; }
    const Bitboard* piece_bbs() const { return pieces_bb_; }
    const Bitboard* color_bbs() const { return color_bb_; }

    Square king_square(Color c) const { return king_sq_[c]; }
    uint8_t castling_rights() const { return castling_rights_; }
    Square castle_rook_sq(int right_idx) const { return castle_rook_sq_[right_idx]; }
    Square ep_square() const { return ep_sq_; }
    int halfmove_clock() const { return state_.halfmove_clock; }
    int fullmove_number() const { return fullmove_number_; }
    Key hash() const { return state_.hash; }
    Key pawn_key() const { return state_.pawn_key; }
    Key nonpawn_key(Color c) const { return state_.nonpawn_key[c]; }
    Key tt_key(int tablebase_pieces = 0) const;
    bool has_legal_ep() const;
    bool is_chess960() const { return chess960_; }
    void set_chess960(bool c960) { chess960_ = c960; }

    int mg_score(Color c) const { return eval::mg_of(state_.psq[c]); }
    int eg_score(Color c) const { return eval::eg_of(state_.psq[c]); }
    int game_phase() const { return phase_; }

    // Attack / check helpers
    Bitboard attackers_to(Square sq, Bitboard occ) const;
    bool is_square_attacked(Square sq, Color by_color, Bitboard occ) const;
    bool is_square_attacked(Square sq, Color by_color) const {
        return is_square_attacked(sq, by_color, occupied());
    }
    Bitboard checkers() const { return state_.checkers; }
    Bitboard checkers_to(Color side) const;
    Bitboard slider_blockers(Square king, Color sliders, Color blockers) const;
    bool in_check() const { return state_.checkers != 0; }
    bool gives_check(Move m) const;

    bool has_non_pawn_material(Color c) const {
        return (pieces(c) & ~(pieces(PAWN) | pieces(KING))) != 0;
    }

    // Draw helpers
    bool is_repetition(int search_ply) const;
    bool follows_root(Key key) const {
        return undo_stack_.size() >= 2 && undo_stack_[undo_stack_.size() - 2].state.hash == key;
    }
    bool is_insufficient_material() const;
    Key compute_hash() const;
    bool verify_consistency() const;

    // Move string conversion
    std::string move_to_uci(Move m) const;
    Move uci_to_move(std::string_view s) const;

    // NNUE state attachment (optional; zero overhead when unloaded)
    void attach_nnue(nnue::State* state) { nnue_state_ = state; }
    nnue::State* nnue_state() { return nnue_state_; }
    const nnue::State* nnue_state() const { return nnue_state_; }

    void set_helper_root(const Board& root);
    void reserve_search_plies() {
        // An incremental position grows by one or two moves between searches.
        // Round the history up in blocks so each turn needn't copy the full game.
        const std::size_t needed = undo_stack_.size() + MAX_PLY;
        if (needed > undo_stack_.capacity()) undo_stack_.reserve((needed + 31) / 32 * 32);
    }
    int undo_count() const { return static_cast<int>(undo_stack_.size()); }

    static constexpr int right_index(CastlingRight cr) {
        switch (cr) {
            case CASTLE_WK: return 0;
            case CASTLE_WQ: return 1;
            case CASTLE_BK: return 2;
            case CASTLE_BQ: return 3;
            default:        return -1;
        }
    }

private:
    void clear();
    void put_piece(Piece p, Square sq);
    void remove_piece(Square sq);
    void move_piece(Piece moved, Square from, Square to);
    UndoInfo& save_state(Move m, Piece moved);
    void update_castling_masks();
    Key castling_hash(uint8_t rights) const;

    Bitboard pieces_bb_[PIECE_TYPE_NB] = {};
    Bitboard color_bb_[COLOR_NB] = {};
    Piece mailbox_[SQUARE_NB];
    Square king_sq_[COLOR_NB] = { SQ_NONE, SQ_NONE };

    Color stm_ = WHITE;
    uint8_t castling_rights_ = CASTLE_NONE;
    Square castle_rook_sq_[4] = { SQ_NONE, SQ_NONE, SQ_NONE, SQ_NONE }; // WK, WQ, BK, BQ
    uint8_t castling_rights_mask_[SQUARE_NB];
    Square ep_sq_ = SQ_NONE;
    bool ep_hashed_ = false;
    int fullmove_number_ = 1;
    bool chess960_ = false;
    PositionState state_{};
    uint8_t phase_ = 0;

    std::vector<UndoInfo> undo_stack_;

    nnue::State* nnue_state_ = nullptr;
};

} // namespace nekochess
