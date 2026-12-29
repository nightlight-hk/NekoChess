#pragma once

#include "types.h"

#include <algorithm>
#include <new>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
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

// Atomic access during play, ordinary zero-initialized storage while
// idle. Keeping the allocation trivial lets calloc supply demand-zero
// pages on systems that support them. No atomic_ref survives a call.
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
struct TTWord {
    alignas(std::atomic_ref<uint64_t>::required_alignment) mutable uint64_t bits;

    uint64_t load(std::memory_order order = std::memory_order_seq_cst) const {
        return std::atomic_ref<uint64_t>(bits).load(order);
    }
    void store(uint64_t value, std::memory_order order) {
        std::atomic_ref<uint64_t>(bits).store(value, order);
    }
};
#else
using TTWord = std::atomic<uint64_t>;
#endif

// The two halves of each XOR entry are independently atomic.
struct RawTTSlot {
    TTWord key_xor_data;
    TTWord data;
};

struct alignas(64) TTCluster {
    RawTTSlot slots[4];
};

static_assert(sizeof(RawTTSlot) == 16, "RawTTSlot must be 16 bytes");
static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes");

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 64) { resize(mb); }

    void resize(size_t mb);
    void clear();
    // short_job requires exclusive access while building a directory.
    // Shared jobs use either a frozen mapping or the ordinary table.
    // A read-only root advances the generation but never needs to write
    // or start shared workers. Keep any existing sparse entries available.
    void new_search(bool short_job = false, bool read_only = false, uint64_t target = 0);

    // Main thread only, before publishing a timed job to any helpers.
    void prepare_clock();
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

#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    static_assert(std::is_trivial_v<TTCluster>);
    struct Release {
        void* allocation;
        void operator()(TTCluster*) const noexcept { std::free(allocation); }
    };
    std::unique_ptr<TTCluster[], Release> clusters_{nullptr, Release{nullptr}};
#else
    std::unique_ptr<TTCluster[]> clusters_;
#endif
    size_t cluster_count_ = 0;
    uint8_t gen_ = 0;

    // A small, empty hash already fits in cache. For larger hashes group
    // the first writes of single-worker jobs in a bounded scratch area.
    // The directory changes addresses only, never key or eviction rules.
    static constexpr uint32_t LOG_CAPACITY = 8192;
    struct Compact {
        static constexpr uint32_t WIDTH = 2 * LOG_CAPACITY;
        // The first n real clusters hold the sparse entries. Row numbers
        // are one-based so an empty directory costs a single zero fill.
        // The last step doubles capacity so long games can stay
        // compact without reserving four times the prior directory.
        static constexpr uint32_t LIMIT = 32 * LOG_CAPACITY;
        std::unique_ptr<uint32_t[]> rows;
        std::unique_ptr<uint32_t[]> targets;
        uint32_t reserved = 0;
        uint32_t mask = 0;

        bool prepare(uint32_t capacity, bool keep_entries = false) {
            if (capacity > reserved) {
                std::unique_ptr<uint32_t[]> entries(new (std::nothrow) uint32_t[2 * capacity]);
                std::unique_ptr<uint32_t[]> keys(new (std::nothrow) uint32_t[capacity]);
                if (!entries || !keys) return false;
                if (keep_entries) std::copy_n(targets.get(), reserved, keys.get());
                rows = std::move(entries);
                targets = std::move(keys);
                reserved = capacity;
            }
            mask = 2 * capacity - 1;
            std::fill_n(rows.get(), mask + 1, 0U);
            return true;
        }

        bool grow(uint32_t n) {
            if (n >= LIMIT || !prepare(std::min(4 * n, LIMIT), true)) return false;
            for (uint32_t j = 0; j < n; ++j) {
                const auto idx = targets[j];
                const auto slot = find(idx);
                if (slot > mask) return false;
                rows[slot] = j + 1;
            }
            return true;
        }

        // A frozen directory is immutable. Mapped clusters keep their
        // original locations. Redirect holes in the populated prefix
        // to unused locations outside it.
        std::unique_ptr<uint32_t[]> displaced;
        uint32_t prefix = 0;
        uint32_t missing(uint32_t idx) const {
            return idx < prefix ? displaced[idx] : idx;
        }

        uint32_t find(uint32_t idx) const {
            // Triangular offsets spread runs of neighboring targets.
            // In this power-of-two directory the first 32 visits are
            // distinct. We never install a target beyond that window.
            uint32_t slot = idx & mask;
            uint32_t step = 0;
            while (rows[slot] && targets[rows[slot] - 1] != idx) {
                if (++step == 32) return mask + 1;
                slot = (slot + step) & mask;
            }
            return slot;
        }
    };
    std::unique_ptr<Compact> scratch_;
    Compact* compact_ = nullptr; // Mutable only during an exclusive job.
    // Zero means clean. The sentinel denotes an ordinary table in use.
    std::atomic<uint32_t> log_count_{0};

    void expand();
    const TTCluster* lookup(size_t index) const {
        if (!compact_) return &clusters_[index];
        const uint32_t i = compact_->find(static_cast<uint32_t>(index));
        const auto id = i <= compact_->mask ? compact_->rows[i] : 0;
        if (id) return &clusters_[id - 1];
        return compact_->prefix ? &clusters_[compact_->missing(static_cast<uint32_t>(index))] : nullptr;
    }
    TTCluster& writable(size_t index);

};

} // namespace nekochess
