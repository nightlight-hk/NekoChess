#pragma once

#include "board.h"
#include "types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nekochess::book {

struct Entry {
    uint64_t key;
    uint16_t move;
    uint16_t weight;
    uint32_t learn;
};

uint64_t polyglot_hash(const Board& pos);
Move decode_polyglot_move(const Board& pos, uint16_t pg_move);

class PolyglotBook {
public:
    bool load(const std::string& path);
    void clear();
    bool is_loaded() const { return !entries_.empty(); }
    size_t size() const { return entries_.size(); }

    // Returns MOVE_NONE if position not found or move > max_fullmove.
    Move probe(const Board& pos, int max_fullmove = 8, bool pick_best = false) const;

private:
    std::vector<Entry> entries_;
};

} // namespace nekochess::book
