#pragma once

#include "types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace nekochess {

struct TTEntry {
    Key key = 0;
    Move move = MOVE_NONE;
    int16_t score = 0;
    int16_t static_eval = 0;
    uint8_t depth = 0;
    uint8_t bound_pv_gen = 0; // bits 0-1 = Bound, bit 2 = tt_pv, bits 3-7 = 5-bit generation

    Bound bound() const { return static_cast<Bound>(bound_pv_gen & 0x03U); }
    bool tt_pv() const { return (bound_pv_gen & 0x04U) != 0; }
    uint8_t gen() const { return static_cast<uint8_t>(bound_pv_gen >> 3); }
};

// Race-free lockless XOR slot (16 bytes) packed 4-per-cache-line (64 bytes).
struct RawTTSlot {
    std::atomic<uint64_t> key_xor_data{ 0 };
    std::atomic<uint64_t> data{ 0 };
};

struct alignas(64) TTCluster {
    RawTTSlot slots[4];
};

static_assert(sizeof(RawTTSlot) == 16, "RawTTSlot must be 16 bytes");
static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes");

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }

    void resize(size_t mb);
    void clear();
    void new_search() { gen_ = static_cast<uint8_t>((gen_ + 1) & 0x1FU); }

    void prefetch(Key key) const;
    bool probe(Key key, TTEntry& out) const;
    void store(Key key, Move move, int score, int static_eval, int depth, Bound bound, int ply, bool tt_pv = false);

    int hashfull() const;

    static int score_to_tt(int score, int ply);
    static int score_from_tt(int score, int ply);

private:
    size_t cluster_index(Key key) const {
#if defined(__SIZEOF_INT128__)
        return static_cast<size_t>((static_cast<unsigned __int128>(key) * cluster_count_) >> 64);
#else
        return static_cast<size_t>(key % cluster_count_);
#endif
    }

    static uint64_t pack_data(Move move, int16_t score, int16_t static_eval, uint8_t depth, uint8_t bound_pv_gen) {
        return static_cast<uint64_t>(move) |
               (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16) |
               (static_cast<uint64_t>(static_cast<uint16_t>(static_eval)) << 32) |
               (static_cast<uint64_t>(depth) << 48) |
               (static_cast<uint64_t>(bound_pv_gen) << 56);
    }

    static TTEntry unpack(Key key, uint64_t data) {
        TTEntry e;
        e.key = key;
        e.move = static_cast<Move>(data & 0xFFFFULL);
        e.score = static_cast<int16_t>(static_cast<uint16_t>((data >> 16) & 0xFFFFULL));
        e.static_eval = static_cast<int16_t>(static_cast<uint16_t>((data >> 32) & 0xFFFFULL));
        e.depth = static_cast<uint8_t>((data >> 48) & 0xFFULL);
        e.bound_pv_gen = static_cast<uint8_t>((data >> 56) & 0xFFULL);
        return e;
    }

    std::unique_ptr<TTCluster[]> clusters_;
    size_t cluster_count_ = 0;
    uint8_t gen_ = 0;
};

} // namespace nekochess
