#include "tt.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace nekochess {

namespace {

int modular_age(uint8_t curr_gen, uint8_t entry_gen) {
    return (static_cast<int>(curr_gen) - static_cast<int>(entry_gen) + 32) & 31;
}

int entry_quality(uint8_t depth, Bound bound, bool tt_pv, uint8_t curr_gen, uint8_t entry_gen) {
    int age = std::min(modular_age(curr_gen, entry_gen), 8);
    return static_cast<int>(depth) + (bound == BOUND_EXACT ? 2 : 0) + (tt_pv ? 2 : 0) - 4 * age;
}

} // namespace

void TranspositionTable::resize(size_t mb) {
    mb = std::clamp<size_t>(mb, 1, 4096);
    size_t count = (mb * 1024ULL * 1024ULL) / sizeof(TTCluster);
    if (count < 1) count = 1;
    if (count == cluster_count_) {
        clear();
        return;
    }
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    // C++20 calloc creates implicit-lifetime objects. The extra cluster
    // permits cache-line alignment even with a 16-byte aligned allocator.
    // Keep the previous table intact on allocation failure.
    size_t space = (count + 1) * sizeof(TTCluster);
    void* allocation = std::calloc(1, space);
    if (!allocation) throw std::bad_alloc();
    void* start = allocation;
    auto* table = static_cast<TTCluster*>(
        std::align(alignof(TTCluster), count * sizeof(TTCluster), start, space));
    clusters_ = decltype(clusters_)(table, Release{allocation});
#else
    clusters_ = std::make_unique<TTCluster[]>(count);
#endif
    compact_ = nullptr;
    scratch_.reset();
    cluster_count_ = count;
    log_count_.store(0, std::memory_order_relaxed);
    gen_ = 0;
}

void TranspositionTable::prepare_clock() {
    if (!compact_ || compact_->prefix) return;
    const uint32_t n = log_count_.load(std::memory_order_relaxed);
    if (!n) return;
    std::unique_ptr<uint32_t[]> holes(new (std::nothrow) uint32_t[n]{});
    if (!holes) return; // Fall back to the ordinary expansion in new_search.
    // The n distinct logical targets have exactly as many entries
    // outside [0,n) as missing logical indices inside [0,n). Pair
    // those two sets to complete a bijection on the entire table.
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t idx = compact_->targets[i];
        if (idx < n) holes[idx] = UINT32_MAX;
    }
    uint32_t next = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t idx = compact_->targets[i];
        if (idx >= n) {
            while (holes[next] == UINT32_MAX) ++next;
            holes[next++] = idx;
        }
    }
    compact_->displaced = std::move(holes);
    compact_->prefix = n;
}

void TranspositionTable::new_search(bool short_job, bool read_only, uint64_t target) {
    gen_ = static_cast<uint8_t>((gen_ + 1) & 0x1FU);
    if (read_only || (compact_ && compact_->prefix)) return;
    if (!short_job || cluster_count_ * sizeof(TTCluster) < 4 * 1024 * 1024) {
        if (compact_) expand();
        log_count_.store(LOG_CAPACITY, std::memory_order_relaxed);
    } else if (!compact_ && log_count_.load(std::memory_order_relaxed) == 0) {
        if (!scratch_) scratch_.reset(new (std::nothrow) Compact);
        // A new job can start on the second tier. Do not copy
        // stale or never-initialized targets when changing game size.
        const bool large = target >= 16384 &&
                           cluster_count_ >= 16 * 1024 * 1024 / sizeof(TTCluster);
        if (scratch_ && scratch_->prepare(large ? 4 * LOG_CAPACITY : LOG_CAPACITY)) {
            compact_ = scratch_.get();
        } else {
            log_count_.store(LOG_CAPACITY, std::memory_order_relaxed);
        }
    }
}

void TranspositionTable::clear() {
    // Reset only the populated prefix while its directory is active.
    // Ordinary parallel jobs can have written to any physical cluster.
    const uint32_t n = log_count_.exchange(0, std::memory_order_relaxed);
    const size_t count = compact_ && !compact_->prefix ? n : (n ? cluster_count_ : 0);
    if (compact_ && compact_->prefix) {
        compact_->prefix = 0;
        compact_->displaced.reset();
    }
    static_assert(std::is_trivially_destructible_v<TTCluster>);
    for (size_t i = 0; i < count; ++i) std::construct_at(&clusters_[i]);
    compact_ = nullptr;
    gen_ = 0;
}

void TranspositionTable::expand() {
    // Exclusive writer only. Each exchange puts one whole cluster in
    // its final location. The displaced cluster, if present, takes its
    // place in the prefix. Targets outside the prefix start empty.
    const auto n = log_count_.load(std::memory_order_relaxed);
    auto& targets = compact_->targets;
    constexpr uint32_t empty = UINT32_MAX;
#if !defined(__cpp_lib_atomic_ref) || __cpp_lib_atomic_ref < 201806L
    auto exchange_word = [](TTWord& a, TTWord& b) {
        const auto old = a.load(std::memory_order_relaxed);
        a.store(b.load(std::memory_order_relaxed), std::memory_order_relaxed);
        b.store(old, std::memory_order_relaxed);
    };
#endif
    for (uint32_t i = 0; i < n; ++i) {
        while (targets[i] != i && targets[i] != empty) {
            const uint32_t dest = targets[i];
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
            // All workers are idle or the current worker is the only
            // owner. No atomic references are live during the exchange.
            if (dest < n) {
                std::swap(clusters_[i], clusters_[dest]);
            } else {
                clusters_[dest] = clusters_[i];
                clusters_[i] = {};
            }
#else
            for (int j = 0; j < 4; ++j) {
                auto& a = clusters_[i].slots[j];
                auto& b = clusters_[dest].slots[j];
                exchange_word(a.data, b.data);
                exchange_word(a.key_xor_data, b.key_xor_data);
            }
#endif
            if (dest < n) std::swap(targets[i], targets[dest]);
            else targets[i] = empty;
        }
    }
    compact_ = nullptr;
    log_count_.store(LOG_CAPACITY, std::memory_order_relaxed);
}

TTCluster& TranspositionTable::writable(size_t index) {
    if (!compact_) {
        // Also cover direct stores before the first new_search().
        if (!log_count_.load(std::memory_order_relaxed))
            log_count_.store(LOG_CAPACITY, std::memory_order_relaxed);
        return clusters_[index];
    }
    const auto idx = static_cast<uint32_t>(index);
    const uint32_t i = compact_->find(idx);
    if (i > compact_->mask || !compact_->rows[i]) {
        if (compact_->prefix) return clusters_[compact_->missing(idx)];
        const uint32_t n = log_count_.load(std::memory_order_relaxed);
        // Stop before high occupancy or long chains make probing costly.
        if (2 * n > compact_->mask || i > compact_->mask) {
            // Keep growing only for large hashes and full prefixes.
            // The real clusters stay put during a rehash. Allocation
            // failure or excessive displacement falls back to expansion.
            if (2 * n > compact_->mask &&
                cluster_count_ >= 32 * 1024 * 1024 / sizeof(TTCluster) &&
                n < cluster_count_ / 4 && compact_->grow(n))
                return writable(index);
            expand();
            return clusters_[index];
        }
        log_count_.store(n + 1, std::memory_order_relaxed);
        compact_->rows[i] = n + 1;
        compact_->targets[n] = idx;
    }
    return clusters_[compact_->rows[i] - 1];
}

void TranspositionTable::prefetch(Key key) const {
    if (compact_) return;
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(reinterpret_cast<const char*>(&clusters_[cluster_index(key)]), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&clusters_[cluster_index(key)], 0, 3);
#else
    (void)key;
#endif
}

int TranspositionTable::score_to_tt(int score, int ply) {
    if (score >= SCORE_TB_WIN_IN_MAX_PLY) return score + ply;
    if (score <= SCORE_TB_LOSS_IN_MAX_PLY) return score - ply;
    return score;
}

int TranspositionTable::score_from_tt(int score, int ply) {
    if (score >= SCORE_TB_WIN_IN_MAX_PLY) return score - ply;
    if (score <= SCORE_TB_LOSS_IN_MAX_PLY) return score + ply;
    return score;
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTCluster* found = lookup(cluster_index(key));
    if (!found) return false;
    const TTCluster& cluster = *found;
    for (int s = 0; s < 4; ++s) {
        uint64_t d = cluster.slots[s].data.load(std::memory_order_relaxed);
        // Stores fill the first available slot and never erase one. The
        // entire cluster is reset at once, with all workers idle.
        if (!d) return false;
        uint64_t k = cluster.slots[s].key_xor_data.load(std::memory_order_relaxed) ^ d;
        if (k == key) {
            TTEntry e = unpack(key, d);
            if (e.bound() != BOUND_NONE) {
                out = e;
                return true;
            }
        }
    }
    return false;
}

void TranspositionTable::store(Key key, Move move, int score, int static_eval, int depth, Bound bound, int ply, bool tt_pv) {
    if (bound == BOUND_NONE) return;
    TTCluster& cluster = writable(cluster_index(key));
    TTEntry existing{};
    uint64_t candidates[4];
    int target_slot = 0;
    for (; target_slot < 4; ++target_slot) {
        const RawTTSlot& slot = cluster.slots[target_slot];
        const uint64_t d = slot.data.load(std::memory_order_relaxed);
        if (!d) break;
        if ((slot.key_xor_data.load(std::memory_order_relaxed) ^ d) == key) {
            existing = unpack(key, d);
            break;
        }
        candidates[target_slot] = d;
    }
    if (target_slot == 4) {
        // A replacement score is needed only on a full-cluster miss.
        // Use the four original samples without another atomic load.
        int worst = std::numeric_limits<int>::max();
        for (int i = 0; i < 4; ++i) {
            const TTEntry e = unpack(0, candidates[i]);
            const int q = entry_quality(e.depth, e.bound(), e.tt_pv(), gen_, e.gen());
            if (q < worst) {
                worst = q;
                target_slot = i;
            }
        }
    }

    const bool same_key = existing.bound() != BOUND_NONE;
    if (same_key) {
        // Protect deeper same-key main entries from shallow quiescence overwrites
        if (depth == 0 && existing.depth > 0 && existing.gen() == gen_) {
            return;
        }
        // Keep a deeper same-key entry unless new entry is exact, newer gen, or close in depth
        if (bound != BOUND_EXACT && existing.gen() == gen_ && depth + 3 < static_cast<int>(existing.depth)) {
            return;
        }
    }

    Move stored_move = move;
    if (stored_move == MOVE_NONE && same_key) {
        stored_move = existing.move;
    }

    bool stored_pv = tt_pv || (same_key && existing.gen() == gen_ && existing.tt_pv());
    int tt_score = score_to_tt(score, ply);
    uint8_t clamped_depth = static_cast<uint8_t>(std::clamp(depth, 0, 255));
    uint8_t bpg = static_cast<uint8_t>((gen_ << 3) | (stored_pv ? 0x04U : 0x00U) | (static_cast<uint8_t>(bound) & 0x03U));

    uint64_t new_data = pack_data(stored_move, static_cast<int16_t>(tt_score),
                                  static_cast<int16_t>(static_eval), clamped_depth, bpg);
    cluster.slots[target_slot].data.store(new_data, std::memory_order_relaxed);
    cluster.slots[target_slot].key_xor_data.store(key ^ new_data, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    size_t samples = std::min<size_t>(250, cluster_count_);
    int used = 0;
    for (size_t i = 0; i < samples; ++i) {
        const TTCluster* cluster = lookup(i);
        if (!cluster) continue;
        for (int s = 0; s < 4; ++s) {
            uint64_t d = cluster->slots[s].data.load(std::memory_order_relaxed);
            if (!d) break;
            used += unpack(0, d).gen() == gen_;
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, samples * 4));
}

} // namespace nekochess
