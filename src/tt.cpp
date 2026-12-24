#include "tt.h"

#include <algorithm>
#include <limits>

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
    clusters_ = std::make_unique<TTCluster[]>(count);
    cluster_count_ = count;
    gen_ = 0;
}

void TranspositionTable::clear() {
    for (size_t i = 0; i < cluster_count_; ++i) {
        for (int s = 0; s < 4; ++s) {
            clusters_[i].slots[s].key_xor_data.store(0, std::memory_order_relaxed);
            clusters_[i].slots[s].data.store(0, std::memory_order_relaxed);
        }
    }
    gen_ = 0;
}

void TranspositionTable::prefetch(Key key) const {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(reinterpret_cast<const char*>(&clusters_[cluster_index(key)]), _MM_HINT_T0);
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
    const TTCluster& cluster = clusters_[cluster_index(key)];
    for (int s = 0; s < 4; ++s) {
        uint64_t d = cluster.slots[s].data.load(std::memory_order_relaxed);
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
    TTCluster& cluster = clusters_[cluster_index(key)];
    int target_slot = 0;
    int empty_slot = -1;
    int worst_slot = 0;
    int worst_quality = std::numeric_limits<int>::max();
    bool same_key = false;
    TTEntry existing{};

    for (int s = 0; s < 4; ++s) {
        uint64_t d = cluster.slots[s].data.load(std::memory_order_relaxed);
        uint64_t k = cluster.slots[s].key_xor_data.load(std::memory_order_relaxed) ^ d;
        TTEntry e = unpack(k, d);

        if (k == key && e.bound() != BOUND_NONE) {
            target_slot = s;
            same_key = true;
            existing = e;
            break;
        }
        if (e.bound() == BOUND_NONE) {
            if (empty_slot == -1) empty_slot = s;
            continue;
        }
        int q = entry_quality(e.depth, e.bound(), e.tt_pv(), gen_, e.gen());
        if (q < worst_quality) {
            worst_quality = q;
            worst_slot = s;
        }
    }

    if (!same_key) {
        target_slot = (empty_slot != -1) ? empty_slot : worst_slot;
    } else {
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
        for (int s = 0; s < 4; ++s) {
            uint64_t d = clusters_[i].slots[s].data.load(std::memory_order_relaxed);
            TTEntry e = unpack(0, d);
            if (e.bound() != BOUND_NONE && e.gen() == gen_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, samples * 4));
}

} // namespace nekochess
