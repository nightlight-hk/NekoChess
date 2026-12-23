#include "book.h"
#include "movegen.h"
#include "polyglot_keys.h"

#include <algorithm>
#include <fstream>
#include <random>

namespace nekochess::book {

namespace {

uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           static_cast<uint32_t>(p[3]);
}

uint64_t read_be64(const uint8_t* p) {
    return (static_cast<uint64_t>(read_be32(p)) << 32) | read_be32(p + 4);
}

// Polyglot piece kind mapping:
// bP=0, wP=1, bN=2, wN=3, bB=4, wB=5, bR=6, wR=7, bQ=8, wQ=9, bK=10, wK=11
int polyglot_kind(Piece p) {
    static constexpr int MAP[PIECE_NB] = {
        1, 3, 5, 7, 9, 11, // W_PAWN..W_KING
        0, 2, 4, 6, 8, 10  // B_PAWN..B_KING
    };
    return MAP[p];
}

} // namespace

uint64_t polyglot_hash(const Board& pos) {
    uint64_t h = 0;

    // Pieces
    for (int s = 0; s < SQUARE_NB; ++s) {
        Piece p = pos.piece_on(static_cast<Square>(s));
        if (p == NO_PIECE) continue;
        int kind = polyglot_kind(p);
        h ^= POLYGLOT_RANDOM64[64 * kind + s];
    }

    // Castling
    uint8_t cr = pos.castling_rights();
    if (cr & CASTLE_WK) h ^= POLYGLOT_RANDOM64[768];
    if (cr & CASTLE_WQ) h ^= POLYGLOT_RANDOM64[769];
    if (cr & CASTLE_BK) h ^= POLYGLOT_RANDOM64[770];
    if (cr & CASTLE_BQ) h ^= POLYGLOT_RANDOM64[771];

    // En passant: ONLY hashed if an enemy (side-to-move) pawn can legally be adjacent
    // on the double-pushed pawn's rank (per official Polyglot spec).
    Square ep = pos.ep_square();
    if (ep != SQ_NONE) {
        int ef = file_of(ep);
        Color stm = pos.side_to_move();
        int pawn_rank = (stm == WHITE) ? 4 : 3; // rank 5 for white to capture, rank 4 for black
        Piece our_pawn = make_piece(stm, PAWN);
        bool has_adj_pawn = false;
        if (ef > 0 && pos.piece_on(make_square(ef - 1, pawn_rank)) == our_pawn) has_adj_pawn = true;
        if (ef < 7 && pos.piece_on(make_square(ef + 1, pawn_rank)) == our_pawn) has_adj_pawn = true;
        if (has_adj_pawn) {
            h ^= POLYGLOT_RANDOM64[772 + ef];
        }
    }

    // Turn: XORed when WHITE to move
    if (pos.side_to_move() == WHITE) {
        h ^= POLYGLOT_RANDOM64[780];
    }

    return h;
}

Move decode_polyglot_move(const Board& pos, uint16_t pg_move) {
    int to_file   = pg_move & 0x7;
    int to_rank   = (pg_move >> 3) & 0x7;
    int from_file = (pg_move >> 6) & 0x7;
    int from_rank = (pg_move >> 9) & 0x7;
    int promo     = (pg_move >> 12) & 0x7;

    Square from = make_square(from_file, from_rank);
    Square to   = make_square(to_file, to_rank);

    PieceType promo_pt = PT_NONE;
    if (promo == 1) promo_pt = KNIGHT;
    else if (promo == 2) promo_pt = BISHOP;
    else if (promo == 3) promo_pt = ROOK;
    else if (promo == 4) promo_pt = QUEEN;

    movegen::MoveList list;
    movegen::generate_legal(pos, list);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (from_sq(m) != from) continue;
        if (promo_pt != PT_NONE) {
            if (is_promotion(m) && promo_piece_type(m) == promo_pt && to_sq(m) == to) return m;
        } else if (is_castle(m)) {
            // Polyglot always encodes castling as king -> rook square (e1h1, e1a1, e8h8, e8a8)
            if (to_sq(m) == to) return m;
        } else {
            if (!is_promotion(m) && to_sq(m) == to) return m;
        }
    }
    return MOVE_NONE;
}

bool PolyglotBook::load(const std::string& path) {
    entries_.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize bytes = in.tellg();
    if (bytes <= 0 || (bytes % 16) != 0) return false;
    in.seekg(0, std::ios::beg);

    size_t count = static_cast<size_t>(bytes / 16);
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    if (!in.read(reinterpret_cast<char*>(raw.data()), bytes)) return false;

    entries_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* p = raw.data() + i * 16;
        Entry e;
        e.key    = read_be64(p);
        e.move   = read_be16(p + 8);
        e.weight = read_be16(p + 10);
        e.learn  = read_be32(p + 12);
        entries_.push_back(e);
    }

    // Ensure sorted by key in case a custom book is unsorted
    std::stable_sort(entries_.begin(), entries_.end(),
                     [](const Entry& a, const Entry& b) { return a.key < b.key; });
    return true;
}

void PolyglotBook::clear() {
    entries_.clear();
}

Move PolyglotBook::probe(const Board& pos, int max_fullmove, bool pick_best) const {
    if (entries_.empty() || pos.fullmove_number() > max_fullmove || pos.is_chess960()) {
        return MOVE_NONE;
    }

    uint64_t key = polyglot_hash(pos);
    auto it = std::lower_bound(entries_.begin(), entries_.end(), key,
                               [](const Entry& e, uint64_t k) { return e.key < k; });

    struct Candidate { Move move; uint16_t weight; };
    std::vector<Candidate> cands;
    uint32_t total_weight = 0;

    for (; it != entries_.end() && it->key == key; ++it) {
        if (it->weight == 0) continue;
        Move m = decode_polyglot_move(pos, it->move);
        if (m != MOVE_NONE) {
            cands.push_back({ m, it->weight });
            total_weight += it->weight;
        }
    }

    if (cands.empty()) return MOVE_NONE;

    if (pick_best || cands.size() == 1 || total_weight == 0) {
        auto best = std::max_element(cands.begin(), cands.end(),
                                     [](const Candidate& a, const Candidate& b) { return a.weight < b.weight; });
        return best->move;
    }

    thread_local std::mt19937 rng{ std::random_device{}() };
    std::uniform_int_distribution<uint32_t> dist(0, total_weight - 1);
    uint32_t r = dist(rng);
    uint32_t acc = 0;
    for (const auto& c : cands) {
        acc += c.weight;
        if (r < acc) return c.move;
    }
    return cands.front().move;
}

} // namespace nekochess::book
