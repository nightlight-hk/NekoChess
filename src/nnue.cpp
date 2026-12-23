#include "nnue.h"
#include "bitboard.h"
#include "board.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace nekochess::nnue {

namespace {
std::unique_ptr<Network> g_network;
} // namespace

void FinnyTable::reset(const Network& net) {
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int m = 0; m < 2; ++m) {
            for (int b = 0; b < KING_BUCKETS; ++b) {
                FinnyEntry& e = entries[c][m][b];
                std::memcpy(e.values, net.feature_bias, sizeof(e.values));
                std::memset(e.pieces_bb, 0, sizeof(e.pieces_bb));
                std::memset(e.color_bb, 0, sizeof(e.color_bb));
                e.initialized = true;
            }
        }
    }
}

void State::push() {
    if (top + 1 >= MAX_PLY + 8) {
        std::cerr << "FATAL: NNUE accumulator stack overflow (top=" << top << ")\n";
        std::abort();
    }
    stack[top + 1] = stack[top];
    ++top;
}

void State::pop() {
    if (top <= 0) {
        std::cerr << "FATAL: NNUE accumulator stack underflow\n";
        std::abort();
    }
    --top;
}

void State::add_piece(const Network& net, Color perspective, Square king_sq, Piece p, Square sq) {
    int idx = feature_index(perspective, king_sq, p, sq);
    const int16_t* w = net.feature_weights[idx];
    int16_t* acc = stack[top].values[perspective];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
#endif
}

void State::remove_piece(const Network& net, Color perspective, Square king_sq, Piece p, Square sq) {
    int idx = feature_index(perspective, king_sq, p, sq);
    const int16_t* w = net.feature_weights[idx];
    int16_t* acc = stack[top].values[perspective];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, b));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - w[i]);
    }
#endif
}

void State::refresh_perspective(const Network& net, Color perspective, Square king_sq,
                                const Bitboard pieces_bb[PIECE_TYPE_NB],
                                const Bitboard color_bb[COLOR_NB]) {
    Square rel_king = relative_square(perspective, king_sq);
    int mirror = file_of(rel_king) >= 4 ? 1 : 0;
    int bucket = KING_BUCKET[rel_king];
    FinnyEntry& entry = finny.entries[perspective][mirror][bucket];

    if (!entry.initialized) {
        std::memcpy(entry.values, net.feature_bias, sizeof(entry.values));
        std::memset(entry.pieces_bb, 0, sizeof(entry.pieces_bb));
        std::memset(entry.color_bb, 0, sizeof(entry.color_bb));
        entry.initialized = true;
    }

    int16_t* vals = entry.values;
    for (int c = 0; c < COLOR_NB; ++c) {
        Color pc = static_cast<Color>(c);
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            Bitboard prev = entry.pieces_bb[pt] & entry.color_bb[c];
            Bitboard curr = pieces_bb[pt] & color_bb[c];
            Bitboard to_remove = prev & ~curr;
            Bitboard to_add    = curr & ~prev;
            Piece piece = make_piece(pc, static_cast<PieceType>(pt));

            while (to_remove) {
                Square sq = bitboard::pop_lsb(to_remove);
                int idx = feature_index(perspective, king_sq, piece, sq);
                const int16_t* w = net.feature_weights[idx];
#if defined(__AVX2__)
                for (int i = 0; i < HIDDEN_SIZE; i += 16) {
                    __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(vals + i));
                    __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(vals + i), _mm256_sub_epi16(a, b));
                }
#else
                for (int i = 0; i < HIDDEN_SIZE; ++i) vals[i] = static_cast<int16_t>(vals[i] - w[i]);
#endif
            }

            while (to_add) {
                Square sq = bitboard::pop_lsb(to_add);
                int idx = feature_index(perspective, king_sq, piece, sq);
                const int16_t* w = net.feature_weights[idx];
#if defined(__AVX2__)
                for (int i = 0; i < HIDDEN_SIZE; i += 16) {
                    __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(vals + i));
                    __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(vals + i), _mm256_add_epi16(a, b));
                }
#else
                for (int i = 0; i < HIDDEN_SIZE; ++i) vals[i] = static_cast<int16_t>(vals[i] + w[i]);
#endif
            }
        }
    }

    for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) entry.pieces_bb[pt] = pieces_bb[pt];
    for (int c = 0; c < COLOR_NB; ++c) entry.color_bb[c] = color_bb[c];

    std::memcpy(stack[top].values[perspective], vals, sizeof(entry.values));
    stack[top].computed[perspective] = true;
}

void State::recompute_full(const Network& net, Color perspective, Square king_sq,
                           const Bitboard pieces_bb[PIECE_TYPE_NB],
                           const Bitboard color_bb[COLOR_NB],
                           int16_t out[HIDDEN_SIZE]) {
    std::memcpy(out, net.feature_bias, HIDDEN_SIZE * sizeof(int16_t));
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            Bitboard bb = pieces_bb[pt] & color_bb[c];
            Piece piece = make_piece(static_cast<Color>(c), static_cast<PieceType>(pt));
            while (bb) {
                Square sq = bitboard::pop_lsb(bb);
                int idx = feature_index(perspective, king_sq, piece, sq);
                const int16_t* w = net.feature_weights[idx];
                for (int i = 0; i < HIDDEN_SIZE; ++i) {
                    out[i] = static_cast<int16_t>(out[i] + w[i]);
                }
            }
        }
    }
}

void State::reset(const Board& pos, const Network& net) {
    top = 0;
    finny.reset(net);
    refresh_perspective(net, WHITE, pos.king_square(WHITE), pos.piece_bbs(), pos.color_bbs());
    refresh_perspective(net, BLACK, pos.king_square(BLACK), pos.piece_bbs(), pos.color_bbs());
}

bool load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    auto net = std::make_unique<Network>();
    in.read(reinterpret_cast<char*>(net.get()), sizeof(Network));
    if (!in) return false;
    // Enforce output weight bound required for overflow-safe SCReLU int16 multiplication
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) {
            int16_t w = net->output_weights[b][i];
            if (w < -128 || w > 128) return false;
        }
    }
    g_network = std::move(net);
    return true;
}

void unload() {
    g_network.reset();
}

bool is_loaded() {
    return g_network != nullptr;
}

const Network* current_network() {
    return g_network.get();
}

int forward_scalar(const int16_t stm_acc[HIDDEN_SIZE],
                   const int16_t ntm_acc[HIDDEN_SIZE],
                   const int16_t out_weights[2 * HIDDEN_SIZE],
                   int16_t out_bias) {
    int64_t sum = 0;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int64_t a = std::clamp<int64_t>(stm_acc[i], 0, QA);
        int64_t w = out_weights[i];
        sum += (a * w) * a;
    }
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int64_t a = std::clamp<int64_t>(ntm_acc[i], 0, QA);
        int64_t w = out_weights[HIDDEN_SIZE + i];
        sum += (a * w) * a;
    }
    int64_t output = sum / QA;
    output += static_cast<int64_t>(out_bias);
    output *= EVAL_SCALE;
    output /= (QA * QB);
    return static_cast<int>(output);
}

int forward_avx2(const int16_t stm_acc[HIDDEN_SIZE],
                 const int16_t ntm_acc[HIDDEN_SIZE],
                 const int16_t out_weights[2 * HIDDEN_SIZE],
                 int16_t out_bias) {
#if defined(__AVX2__)
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_qa   = _mm256_set1_epi16(QA);
    __m256i v_sum = _mm256_setzero_si256();

    // Overflow-safe SCReLU via vpmaddwd:
    //   clamped in [0, 255]
    //   |weight| <= 128 => |clamped * weight| <= 32640 <= 32767 (signed int16 safe!)
    //   madd_epi16(prod, clamped) accumulates directly into int32.
    auto accumulate_half = [&](const int16_t* acc, const int16_t* weights) {
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
            __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i));
            __m256i c = _mm256_min_epi16(_mm256_max_epi16(a, v_zero), v_qa);
            __m256i prod = _mm256_mullo_epi16(c, w);
            v_sum = _mm256_add_epi32(v_sum, _mm256_madd_epi16(prod, c));
        }
    };

    accumulate_half(stm_acc, out_weights);
    accumulate_half(ntm_acc, out_weights + HIDDEN_SIZE);

    // Horizontal sum widened to int64 so 8 * 256 * 255^2 * 128 cannot overflow int32
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v_sum);
    int64_t sum = 0;
    for (int32_t x : lanes) sum += x;

    int64_t output = sum / QA;
    output += static_cast<int64_t>(out_bias);
    output *= EVAL_SCALE;
    output /= (QA * QB);
    return static_cast<int>(output);
#else
    return forward_scalar(stm_acc, ntm_acc, out_weights, out_bias);
#endif
}

int evaluate(const Board& pos) {
    assert(g_network != nullptr);
    const State* st = pos.nnue_state();
    assert(st != nullptr);
    Color stm = pos.side_to_move();
    int bucket = output_bucket(bitboard::popcount(pos.occupied()));
    const int16_t* stm_acc = st->stack[st->top].values[stm];
    const int16_t* ntm_acc = st->stack[st->top].values[~stm];
    return forward_avx2(stm_acc, ntm_acc,
                        g_network->output_weights[bucket],
                        g_network->output_bias[bucket]);
}

bool run_selftest() {
    auto net = std::make_unique<Network>();
    // Deterministic small-weight synthetic network
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_i16 = [&](int lo, int hi) -> int16_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int span = hi - lo + 1;
        return static_cast<int16_t>(lo + static_cast<int>((rng >> 33) % static_cast<uint64_t>(span)));
    };

    for (int i = 0; i < HIDDEN_SIZE; ++i) net->feature_bias[i] = next_i16(-10, 10);
    for (int f = 0; f < KING_BUCKETS * INPUT_SIZE; ++f) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            net->feature_weights[f][i] = next_i16(-15, 15);
        }
    }
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) {
            net->output_weights[b][i] = next_i16(-128, 128);
        }
        net->output_bias[b] = next_i16(-50, 50);
    }

    // 1. Test boundary SCReLU overflow safety: acc = 255, weight = +/-128 (and negative/over-255 clamped)
    alignas(64) int16_t stm_acc[HIDDEN_SIZE];
    alignas(64) int16_t ntm_acc[HIDDEN_SIZE];
    alignas(64) int16_t weights[2 * HIDDEN_SIZE];
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        stm_acc[i] = (i % 4 == 0) ? 255 : (i % 4 == 1 ? 300 : (i % 4 == 2 ? -50 : 127));
        ntm_acc[i] = (i % 3 == 0) ? 255 : (i % 3 == 1 ? 0 : 200);
        weights[i] = (i % 2 == 0) ? 128 : -128;
        weights[HIDDEN_SIZE + i] = (i % 2 == 0) ? -128 : 128;
    }
    int sc = forward_scalar(stm_acc, ntm_acc, weights, 42);
    int av = forward_avx2(stm_acc, ntm_acc, weights, 42);
    if (sc != av) {
        std::cerr << "NNUE selftest FAIL: boundary scalar=" << sc << " avx2=" << av << "\n";
        return false;
    }

    // 1b. Uniform-weight overflow check (all 2048 activations = 255)
    std::fill_n(stm_acc, HIDDEN_SIZE, static_cast<int16_t>(255));
    std::fill_n(ntm_acc, HIDDEN_SIZE, static_cast<int16_t>(255));
    for (int uw : { 128, -128, 17, -17 }) {
        std::fill_n(weights, 2 * HIDDEN_SIZE, static_cast<int16_t>(uw));
        int s = forward_scalar(stm_acc, ntm_acc, weights, 0);
        int a = forward_avx2(stm_acc, ntm_acc, weights, 0);
        if (s != a) {
            std::cerr << "NNUE selftest FAIL: uniform weight " << uw
                      << " scalar=" << s << " avx2=" << a << "\n";
            return false;
        }
    }

    // 2. Test random weights in [-128, 128]
    for (int t = 0; t < 16; ++t) {
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            stm_acc[i] = next_i16(-300, 400);
            ntm_acc[i] = next_i16(-300, 400);
        }
        int s2 = forward_scalar(stm_acc, ntm_acc, net->output_weights[t % OUTPUT_BUCKETS], net->output_bias[t % OUTPUT_BUCKETS]);
        int a2 = forward_avx2(stm_acc, ntm_acc, net->output_weights[t % OUTPUT_BUCKETS], net->output_bias[t % OUTPUT_BUCKETS]);
        if (s2 != a2) {
            std::cerr << "NNUE selftest FAIL: random scalar=" << s2 << " avx2=" << a2 << "\n";
            return false;
        }
    }

    // 3. Test incremental updates + Finny king bucket & mirror refreshes on real moves
    // Save and restore any live network so selftest never destroys loaded weights.
    struct NetGuard {
        std::unique_ptr<Network> saved;
        explicit NetGuard(std::unique_ptr<Network> test_net) : saved(std::move(g_network)) {
            g_network = std::move(test_net);
        }
        ~NetGuard() { g_network = std::move(saved); }
    } guard(std::move(net));

    State state;
    Board pos;
    pos.attach_nnue(&state);

    auto verify_pos = [&](const char* label) -> bool {
        alignas(64) int16_t ref_w[HIDDEN_SIZE];
        alignas(64) int16_t ref_b[HIDDEN_SIZE];
        state.recompute_full(*g_network, WHITE, pos.king_square(WHITE), pos.piece_bbs(), pos.color_bbs(), ref_w);
        state.recompute_full(*g_network, BLACK, pos.king_square(BLACK), pos.piece_bbs(), pos.color_bbs(), ref_b);
        if (std::memcmp(ref_w, state.stack[state.top].values[WHITE], sizeof(ref_w)) != 0 ||
            std::memcmp(ref_b, state.stack[state.top].values[BLACK], sizeof(ref_b)) != 0) {
            std::cerr << "NNUE selftest FAIL: incremental mismatch at " << label << "\n";
            return false;
        }
        return true;
    };

    // Standard opening + castling + bishop check + king move (tests mirror & bucket refresh)
    pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false);
    if (!verify_pos("kiwipete_init")) return false;
    const char* kiwi_moves[] = { "e1g1", "e8c8", "e2a6", "c8b8" };
    for (const char* ms : kiwi_moves) {
        Move m = pos.uci_to_move(ms);
        if (m == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: bad move " << ms << "\n"; return false; }
        pos.make_move(m);
        if (!verify_pos(ms)) return false;
    }
    for (int i = 0; i < 4; ++i) {
        pos.unmake_move();
        if (!verify_pos("kiwi_unmake")) return false;
    }

    // Legal quiet promotion test
    pos.set_fen("7k/P7/8/8/8/8/8/K7 w - - 0 1", false);
    if (!verify_pos("promo_init")) return false;
    Move pm = pos.uci_to_move("a7a8q");
    if (pm == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: a7a8q illegal\n"; return false; }
    pos.make_move(pm);
    if (!verify_pos("promo")) return false;
    pos.unmake_move();
    if (!verify_pos("promo_unmake")) return false;

    // Capture promotion test
    pos.set_fen("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", false);
    if (!verify_pos("cap_promo_init")) return false;
    Move cpm = pos.uci_to_move("a7b8q");
    if (cpm == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: a7b8q illegal\n"; return false; }
    pos.make_move(cpm);
    if (!verify_pos("cap_promo")) return false;
    pos.unmake_move();
    if (!verify_pos("cap_promo_unmake")) return false;

    // EP test
    pos.set_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", false);
    Move ep = pos.uci_to_move("e5f6");
    if (ep == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: e5f6 illegal\n"; return false; }
    pos.make_move(ep);
    if (!verify_pos("ep")) return false;
    pos.unmake_move();
    if (!verify_pos("ep_unmake")) return false;

    // Chess960 castling KxR where king crosses mirror line (d1 -> g1)
    pos.set_fen("r2k3r/8/8/8/8/8/8/R2K3R w AHah - 0 1", true);
    Move c960 = pos.uci_to_move("d1h1");
    if (c960 == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: d1h1 illegal\n"; return false; }
    pos.make_move(c960);
    if (!verify_pos("c960_castle_wk")) return false;
    Move c960b = pos.uci_to_move("d8a8");
    if (c960b == MOVE_NONE) { std::cerr << "NNUE selftest FAIL: d8a8 illegal\n"; return false; }
    pos.make_move(c960b);
    if (!verify_pos("c960_castle_bq")) return false;
    pos.unmake_move();
    pos.unmake_move();
    if (!verify_pos("c960_unmake")) return false;

    // Null move + unmake equivalence
    pos.make_null_move();
    if (!verify_pos("null")) return false;
    pos.unmake_null_move();
    if (!verify_pos("null_unmake")) return false;

    return true;
}

} // namespace nekochess::nnue
