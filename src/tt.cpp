#include "tt.h"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace nekochess {

void TranspositionTable::resize(size_t mb) {
    mb = std::clamp<size_t>(mb, 1, 4096);
    size_t count = (mb * 1024ULL * 1024ULL) / sizeof(TTEntry);
    if (count < 1) count = 1;
    table_.assign(count, TTEntry{});
    gen_ = 0;
}

void TranspositionTable::clear() {
    std::memset(table_.data(), 0, table_.size() * sizeof(TTEntry));
    gen_ = 0;
}

void TranspositionTable::prefetch(Key key) const {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(reinterpret_cast<const char*>(&table_[index(key)]), _MM_HINT_T0);
#else
    (void)key;
#endif
}

int TranspositionTable::score_to_tt(int score, int ply) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return score + ply;
    if (score <= SCORE_MATED_IN_MAX_PLY) return score - ply;
    return score;
}

int TranspositionTable::score_from_tt(int score, int ply) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return score - ply;
    if (score <= SCORE_MATED_IN_MAX_PLY) return score + ply;
    return score;
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTEntry& e = table_[index(key)];
    if (e.key == key && e.bound() != BOUND_NONE) {
        out = e;
        return true;
    }
    return false;
}

void TranspositionTable::store(Key key, Move move, int score, int static_eval, int depth, Bound bound, int ply) {
    TTEntry& e = table_[index(key)];
    bool same_key = (e.key == key);

    // Protect deeper same-key main entries from shallow quiescence overwrites
    if (same_key && depth == 0 && e.depth > 0 && e.gen() == gen_) {
        return;
    }

    // Replace policy:
    //  - Always replace empty slot or exact bound or older generation
    //  - On same key, replace if depth >= existing - 3 or exact
    //  - Preserve existing best move if new move is MOVE_NONE on same key
    bool replace = !same_key ||
                   bound == BOUND_EXACT ||
                   e.gen() != gen_ ||
                   depth + 3 >= static_cast<int>(e.depth);

    if (!replace) return;

    Move stored_move = move;
    if (stored_move == MOVE_NONE && same_key) {
        stored_move = e.move;
    }

    int tt_score = score_to_tt(score, ply);
    int clamped_depth = std::clamp(depth, 0, 255);

    e.key = key;
    e.move = stored_move;
    e.score = static_cast<int16_t>(tt_score);
    e.static_eval = static_cast<int16_t>(static_eval);
    e.depth = static_cast<uint8_t>(clamped_depth);
    e.bound_gen = static_cast<uint8_t>((gen_ << 2) | (static_cast<uint8_t>(bound) & 0x03U));
}

int TranspositionTable::hashfull() const {
    size_t samples = std::min<size_t>(1000, table_.size());
    int used = 0;
    for (size_t i = 0; i < samples; ++i) {
        if (table_[i].bound() != BOUND_NONE && table_[i].gen() == gen_) {
            ++used;
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, samples));
}

} // namespace nekochess
