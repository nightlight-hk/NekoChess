#pragma once

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nekochess {

struct TTEntry {
    Key key;
    Move move;
    int16_t score;
    int16_t static_eval;
    uint8_t depth;
    uint8_t bound_gen; // low 2 bits = Bound, high 6 bits = generation

    Bound bound() const { return static_cast<Bound>(bound_gen & 0x03U); }
    uint8_t gen() const { return static_cast<uint8_t>(bound_gen >> 2); }
};

static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }

    void resize(size_t mb);
    void clear();
    void new_search() { gen_ = static_cast<uint8_t>((gen_ + 1) & 0x3FU); }

    void prefetch(Key key) const;
    bool probe(Key key, TTEntry& out) const;
    void store(Key key, Move move, int score, int static_eval, int depth, Bound bound, int ply);

    int hashfull() const;

    static int score_to_tt(int score, int ply);
    static int score_from_tt(int score, int ply);

private:
    size_t index(Key key) const {
#if defined(__SIZEOF_INT128__)
        return static_cast<size_t>((static_cast<unsigned __int128>(key) * table_.size()) >> 64);
#else
        return static_cast<size_t>(key % table_.size());
#endif
    }

    std::vector<TTEntry> table_;
    uint8_t gen_ = 0;
};

} // namespace nekochess
