#include "syzygy.h"
#include "bitboard.h"
#include "movegen.h"

#include <atomic>
#include <cstring>

extern "C" {
#include "tbprobe.h"
}

namespace nekochess::syzygy {

namespace {

std::atomic<int> g_max_pieces{ 0 };

PieceType fathom_promo_to_pt(unsigned promo) {
    switch (promo) {
        case TB_PROMOTES_QUEEN:  return QUEEN;
        case TB_PROMOTES_ROOK:   return ROOK;
        case TB_PROMOTES_BISHOP: return BISHOP;
        case TB_PROMOTES_KNIGHT: return KNIGHT;
        default:                 return PT_NONE;
    }
}

unsigned ep_arg(const Board& pos) {
    Square ep = pos.ep_square();
    return ep != SQ_NONE && pos.has_legal_ep() ? static_cast<unsigned>(ep) : 0u;
}

} // namespace

bool init(const std::string& path) {
    free();
    if (path.empty() || path == "<empty>") {
        return false;
    }
    bool ok = tb_init(path.c_str());
    int largest = ok ? static_cast<int>(TB_LARGEST) : 0;
    if (largest < 3) {
        tb_free(); // Also release a path with no usable tables.
        return false;
    }
    g_max_pieces.store(largest, std::memory_order_release);
    return true;
}

void free() {
    if (g_max_pieces.load(std::memory_order_acquire) > 0) {
        tb_free();
        g_max_pieces.store(0, std::memory_order_release);
    }
}

int max_pieces() {
    return g_max_pieces.load(std::memory_order_acquire);
}

bool probe_wdl(const Board& pos, int& out_wdl) {
    int max_p = g_max_pieces.load(std::memory_order_acquire);
    if (max_p < 3) return false;
    if (pos.castling_rights() != 0 || pos.halfmove_clock() != 0) return false;
    if (bitboard::popcount(pos.occupied()) > max_p) return false;

    unsigned res = tb_probe_wdl(
        pos.pieces(WHITE),
        pos.pieces(BLACK),
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        0u,
        0u,
        ep_arg(pos),
        pos.side_to_move() == WHITE);

    if (res == TB_RESULT_FAILED) return false;
    out_wdl = static_cast<int>(res);
    return true;
}

bool probe_root_dtz(const Board& pos, Move& out_move, int& out_score) {
    int max_p = g_max_pieces.load(std::memory_order_acquire);
    if (max_p < 3) return false;
    if (pos.castling_rights() != 0 || pos.halfmove_clock() >= 100) return false;
    if (bitboard::popcount(pos.occupied()) > max_p) return false;

    unsigned res = tb_probe_root(
        pos.pieces(WHITE),
        pos.pieces(BLACK),
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        static_cast<unsigned>(pos.halfmove_clock()),
        0u,
        ep_arg(pos),
        pos.side_to_move() == WHITE,
        nullptr);

    if (res == TB_RESULT_FAILED || res == TB_RESULT_CHECKMATE || res == TB_RESULT_STALEMATE) {
        return false;
    }

    Square from = static_cast<Square>(TB_GET_FROM(res));
    Square to = static_cast<Square>(TB_GET_TO(res));
    PieceType promo = fathom_promo_to_pt(TB_GET_PROMOTES(res));

    movegen::MoveList legal;
    movegen::generate_legal(pos, legal);
    Move matched = MOVE_NONE;
    for (int i = 0; i < legal.count; ++i) {
        Move m = legal.moves[i];
        PieceType m_promo = is_promotion(m) ? promo_piece_type(m) : PT_NONE;
        if (from_sq(m) == from && to_sq(m) == to && m_promo == promo) {
            matched = m;
            break;
        }
    }
    if (matched == MOVE_NONE) return false;

    unsigned wdl = TB_GET_WDL(res);
    if (wdl == TB_WIN) out_score = SCORE_TB_WIN;
    else if (wdl == TB_LOSS) out_score = -SCORE_TB_WIN;
    else out_score = 0;

    out_move = matched;
    return true;
}

} // namespace nekochess::syzygy
