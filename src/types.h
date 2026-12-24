#pragma once

#include <cstdint>
#include <string>

namespace nekochess {

using Bitboard = uint64_t;
using Key = uint64_t;

enum Color : uint8_t {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(static_cast<uint8_t>(c) ^ 1U);
}

enum PieceType : uint8_t {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PT_NONE = 6,
    PIECE_TYPE_NB = 6
};

enum Piece : uint8_t {
    W_PAWN = 0,
    W_KNIGHT = 1,
    W_BISHOP = 2,
    W_ROOK = 3,
    W_QUEEN = 4,
    W_KING = 5,
    B_PAWN = 6,
    B_KNIGHT = 7,
    B_BISHOP = 8,
    B_ROOK = 9,
    B_QUEEN = 10,
    B_KING = 11,
    NO_PIECE = 12,
    PIECE_NB = 12
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>(static_cast<uint8_t>(c) * 6U + static_cast<uint8_t>(pt));
}

constexpr Color color_of(Piece p) {
    return static_cast<Color>(static_cast<uint8_t>(p) >= 6U ? BLACK : WHITE);
}

constexpr PieceType type_of(Piece p) {
    if (p == NO_PIECE) return PT_NONE;
    return static_cast<PieceType>(static_cast<uint8_t>(p) % 6U);
}

enum Square : uint8_t {
    A1 = 0,  B1, C1, D1, E1, F1, G1, H1,
    A2 = 8,  B2, C2, D2, E2, F2, G2, H2,
    A3 = 16, B3, C3, D3, E3, F3, G3, H3,
    A4 = 24, B4, C4, D4, E4, F4, G4, H4,
    A5 = 32, B5, C5, D5, E5, F5, G5, H5,
    A6 = 40, B6, C6, D6, E6, F6, G6, H6,
    A7 = 48, B7, C7, D7, E7, F7, G7, H7,
    A8 = 56, B8, C8, D8, E8, F8, G8, H8,
    SQ_NONE = 64,
    SQUARE_NB = 64
};

constexpr int file_of(Square sq) {
    return static_cast<int>(sq) & 7;
}

constexpr int rank_of(Square sq) {
    return static_cast<int>(sq) >> 3;
}

constexpr Square make_square(int file, int rank) {
    return static_cast<Square>((rank << 3) | file);
}

constexpr Square flip_rank(Square sq) {
    return static_cast<Square>(static_cast<uint8_t>(sq) ^ 56U);
}

constexpr Square flip_file(Square sq) {
    return static_cast<Square>(static_cast<uint8_t>(sq) ^ 7U);
}

constexpr Square relative_square(Color c, Square sq) {
    return c == WHITE ? sq : flip_rank(sq);
}

constexpr int relative_rank(Color c, int rank) {
    return c == WHITE ? rank : (7 - rank);
}

inline std::string square_to_string(Square sq) {
    if (sq >= SQUARE_NB) return "none";
    std::string s;
    s += static_cast<char>('a' + file_of(sq));
    s += static_cast<char>('1' + rank_of(sq));
    return s;
}

// Move encoding (16 bits):
// bits  0-5 : from square
// bits  6-11: to square (for castling, always king -> rook square internally!)
// bits 12-15: MoveFlag
enum MoveFlag : uint8_t {
    FLAG_QUIET       = 0,
    FLAG_DOUBLE_PUSH = 1,
    FLAG_CASTLE      = 2,
    FLAG_ENPASSANT   = 3,
    FLAG_CAPTURE     = 4,
    FLAG_PROMO_N     = 8,
    FLAG_PROMO_B     = 9,
    FLAG_PROMO_R     = 10,
    FLAG_PROMO_Q     = 11,
    FLAG_PROMO_CAP_N = 12,
    FLAG_PROMO_CAP_B = 13,
    FLAG_PROMO_CAP_R = 14,
    FLAG_PROMO_CAP_Q = 15
};

using Move = uint16_t;
constexpr Move MOVE_NONE = 0;

constexpr Move make_move(Square from, Square to, MoveFlag flag = FLAG_QUIET) {
    return static_cast<Move>(
        static_cast<uint16_t>(from) |
        (static_cast<uint16_t>(to) << 6) |
        (static_cast<uint16_t>(flag) << 12)
    );
}

constexpr Square from_sq(Move m) {
    return static_cast<Square>(m & 0x3FU);
}

constexpr Square to_sq(Move m) {
    return static_cast<Square>((m >> 6) & 0x3FU);
}

constexpr MoveFlag move_flag(Move m) {
    return static_cast<MoveFlag>((m >> 12) & 0x0FU);
}

constexpr bool is_promotion(Move m) {
    return (move_flag(m) & 8U) != 0;
}

constexpr bool is_capture(Move m) {
    MoveFlag f = move_flag(m);
    return f == FLAG_CAPTURE || f == FLAG_ENPASSANT || f >= FLAG_PROMO_CAP_N;
}

constexpr bool is_castle(Move m) {
    return move_flag(m) == FLAG_CASTLE;
}

constexpr bool is_enpassant(Move m) {
    return move_flag(m) == FLAG_ENPASSANT;
}

constexpr bool is_double_push(Move m) {
    return move_flag(m) == FLAG_DOUBLE_PUSH;
}

constexpr PieceType promo_piece_type(Move m) {
    return static_cast<PieceType>((move_flag(m) & 3U) + KNIGHT);
}

constexpr MoveFlag promo_flag(PieceType pt, bool capture) {
    return static_cast<MoveFlag>((capture ? 12U : 8U) + static_cast<uint8_t>(pt - KNIGHT));
}

// Castling rights bits
enum CastlingRight : uint8_t {
    CASTLE_NONE = 0,
    CASTLE_WK   = 1,
    CASTLE_WQ   = 2,
    CASTLE_BK   = 4,
    CASTLE_BQ   = 8,
    CASTLE_ANY  = 15
};

// Search / Score constants
constexpr int MAX_PLY = 128;
constexpr int SCORE_INFINITE = 32000;
constexpr int SCORE_MATE = 31000;
constexpr int SCORE_MATE_IN_MAX_PLY = SCORE_MATE - MAX_PLY;
constexpr int SCORE_MATED_IN_MAX_PLY = -SCORE_MATE_IN_MAX_PLY;
constexpr int SCORE_TB_WIN = 29000;
constexpr int SCORE_TB_WIN_IN_MAX_PLY = SCORE_TB_WIN - MAX_PLY;
constexpr int SCORE_TB_LOSS_IN_MAX_PLY = -SCORE_TB_WIN_IN_MAX_PLY;
constexpr int SCORE_NONE = 32001;

// Bound types for TT
enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

} // namespace nekochess
