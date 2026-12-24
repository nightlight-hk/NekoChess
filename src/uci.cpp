#include "uci.h"
#include "board.h"
#include "book.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "search.h"
#include "syzygy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

namespace nekochess::uci {

namespace {

bool g_chess960 = false;

int evaluate_detached(Board pos) {
    if (nnue::is_loaded()) {
        nnue::State st;
        st.reset(pos, *nnue::current_network());
        pos.attach_nnue(&st);
        return eval::evaluate(pos);
    }
    return eval::evaluate(pos);
}

void join_search(std::thread& t, Searcher& searcher) {
    if (t.joinable()) {
        searcher.stop();
        t.join();
    }
}

void cmd_position(Board& pos, std::istringstream& iss) {
    std::string token;
    if (!(iss >> token)) return;

    std::string fen;
    if (token == "startpos") {
        fen = STARTPOS_FEN;
        iss >> token; // possibly "moves"
    } else if (token == "fen") {
        while (iss >> token && token != "moves") {
            if (!fen.empty()) fen += ' ';
            fen += token;
        }
    } else {
        return;
    }

    if (!pos.set_fen(fen, g_chess960)) {
        std::cerr << "info string Invalid FEN: " << fen << "\n" << std::flush;
        return;
    }

    if (token == "moves") {
        while (iss >> token) {
            Move m = pos.uci_to_move(token);
            if (m == MOVE_NONE) {
                std::cerr << "info string Illegal move in position command: " << token << "\n" << std::flush;
                break;
            }
            pos.make_move(m);
        }
    }
}

SearchLimits parse_go(std::istringstream& iss) {
    SearchLimits limits;
    std::string token;
    while (iss >> token) {
        if (token == "movetime")       iss >> limits.movetime;
        else if (token == "wtime")     iss >> limits.wtime;
        else if (token == "btime")     iss >> limits.btime;
        else if (token == "winc")      iss >> limits.winc;
        else if (token == "binc")      iss >> limits.binc;
        else if (token == "movestogo") iss >> limits.movestogo;
        else if (token == "depth")     iss >> limits.depth;
        else if (token == "nodes")     iss >> limits.nodes;
        else if (token == "mate")      iss >> limits.mate;
        else if (token == "infinite")  limits.infinite = true;
        else if (token == "ponder")    limits.ponder = true;
    }
    return limits;
}

void cmd_setoption(Searcher& searcher, Board& pos, std::istringstream& iss) {
    std::string token, name, value;
    if (!(iss >> token) || token != "name") return;
    while (iss >> token && token != "value") {
        if (!name.empty()) name += ' ';
        name += token;
    }
    if (token == "value") {
        std::getline(iss, value);
        if (!value.empty() && value[0] == ' ') value.erase(0, 1);
    }

    // Case-insensitive helper
    auto lower = [](std::string s) {
        for (char& c : s) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return s;
    };

    std::string lname = lower(name);
    if (lname == "hash") {
        try {
            int mb = std::stoi(value);
            searcher.set_hash_mb(static_cast<size_t>(std::max(1, mb)));
        } catch (...) {}
    } else if (lname == "threads") {
        try {
            int t = std::stoi(value);
            searcher.set_threads(t);
        } catch (...) {}
    } else if (lname == "uci_chess960") {
        g_chess960 = (lower(value) == "true");
        pos.set_chess960(g_chess960);
    } else if (lname == "ownbook") {
        searcher.set_own_book(lower(value) == "true");
    } else if (lname == "bookpath" || lname == "bookfile") {
        if (value.empty() || value == "<empty>") {
            searcher.clear_book();
        } else if (!searcher.load_book(value)) {
            std::cout << "info string Failed to load Polyglot book: " << value << "\n" << std::flush;
        } else {
            std::cout << "info string Loaded Polyglot book: " << value
                      << " (" << searcher.book().size() << " entries)\n" << std::flush;
        }
    } else if (lname == "ponder") {
        searcher.set_ponder(lower(value) == "true");
    } else if (lname == "syzygypath") {
        if (value.empty() || value == "<empty>") {
            syzygy::free();
            searcher.clear();
            std::cout << "info string Cleared Syzygy tablebases\n" << std::flush;
        } else if (syzygy::init(value)) {
            searcher.clear();
            std::cout << "info string Loaded Syzygy tablebases up to "
                      << syzygy::max_pieces() << " pieces from " << value << "\n" << std::flush;
        } else {
            searcher.clear();
            std::cout << "info string No Syzygy tablebases found at " << value << "\n" << std::flush;
        }
    } else if (lname == "syzygyprobedepth") {
        try {
            int d = std::stoi(value);
            searcher.set_syzygy_probe_depth(std::clamp(d, 1, 100));
        } catch (...) {}
    } else if (lname == "move overhead") {
        try {
            int ms = std::stoi(value);
            searcher.set_move_overhead(std::clamp(ms, 0, 5000));
        } catch (...) {}
    } else if (lname == "evalfile") {
        if (value.empty() || value == "<empty>") {
            nnue::unload();
            searcher.clear();
            std::cout << "info string Unloaded NNUE, using PeSTO eval\n" << std::flush;
        } else if (!nnue::load(value)) {
            std::cout << "info string Failed to load NNUE: " << value << "\n" << std::flush;
        } else {
            searcher.clear();
            std::cout << "info string Loaded NNUE: " << value << "\n" << std::flush;
        }
    }
}

} // namespace

void run_bench(int depth, int threads) {
    static const char* BENCH_FENS[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 1",
        "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/1BN1BP2/PPPQ2PP/R3K2R w KQ - 3 10",
        "r2qkb1r/pp2pppp/2n2n2/3p4/3P1Bb1/2N2N2/PPP1PPPP/R2QKB1R w KQkq - 4 6",
        "4rrk1/pp1n1pbp/2p3p1/3pP3/3P1P2/2PB1N2/PP3QPP/R3R1K1 w - - 0 16",
        "6k1/5pp1/p2p3p/1p1P4/2p1r3/P1P2P2/1P2R1PP/6K1 w - - 0 30",
    };

    Searcher searcher;
    searcher.set_hash_mb(64);
    searcher.set_threads(threads);
    Board pos;
    SearchLimits limits;
    limits.depth = depth;

    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const char* fen : BENCH_FENS) {
        searcher.clear();
        pos.set_fen(fen, false);
        SearchInfo info = searcher.search(pos, limits, false);
        total_nodes += info.nodes;
    }

    auto t1 = std::chrono::steady_clock::now();
    int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    uint64_t nps = (total_nodes * 1000ULL) / static_cast<uint64_t>(ms);

    std::cout << "Bench depth " << depth << " (" << threads << "T): "
              << total_nodes << " nodes "
              << ms << " ms "
              << nps << " nps\n" << std::flush;
}

int run_selftest() {
    int failures = 0;
    Board pos;

    // 0. Bitboard Fancy Magic / PEXT slider attack verification
    if (!bitboard::run_selftest()) {
        std::cerr << "FAIL: bitboard slider selftest\n";
        ++failures;
    } else {
        std::cout << "PASS: bitboard slider attacks (10k random occupancies)\n";
    }

    // 1. PeSTO eval symmetry test
    pos.set_fen(STARTPOS_FEN, false);
    int ew = eval::evaluate_pesto(pos);
    pos.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", false);
    int eb = eval::evaluate_pesto(pos);
    if (ew != eval::TEMPO_BONUS || eb != eval::TEMPO_BONUS) {
        std::cerr << "FAIL: PeSTO startpos symmetry ew=" << ew << " eb=" << eb << "\n";
        ++failures;
    } else {
        std::cout << "PASS: PeSTO startpos symmetry (eval=" << ew << ")\n";
    }

    // Mirrored asymmetric position
    pos.set_fen("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", false);
    int mw = eval::evaluate_pesto(pos);
    pos.set_fen("rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 4 4", false);
    int mb = eval::evaluate_pesto(pos);
    if (mw != mb) {
        std::cerr << "FAIL: PeSTO color mirror mw=" << mw << " mb=" << mb << "\n";
        ++failures;
    } else {
        std::cout << "PASS: PeSTO color mirror symmetry (eval=" << mw << ")\n";
    }

    // 2. Polyglot official hash test vectors
    pos.set_fen(STARTPOS_FEN, false);
    uint64_t h0 = book::polyglot_hash(pos);
    if (h0 != 0x463b96181691fc9cULL) {
        std::cerr << "FAIL: Polyglot startpos hash got=0x" << std::hex << h0
                  << " expected=0x463b96181691fc9c\n" << std::dec;
        ++failures;
    } else {
        std::cout << "PASS: Polyglot startpos hash (0x463b96181691fc9c)\n";
    }

    pos.make_move(pos.uci_to_move("e2e4"));
    uint64_t h1 = book::polyglot_hash(pos);
    if (h1 != 0x823c9b50fd114196ULL) {
        std::cerr << "FAIL: Polyglot 1.e4 hash got=0x" << std::hex << h1
                  << " expected=0x823c9b50fd114196\n" << std::dec;
        ++failures;
    } else {
        std::cout << "PASS: Polyglot 1.e4 hash (0x823c9b50fd114196)\n";
    }

    // 1.e4 d5 2.e5 f5 (EP e.g. e5xf6 IS possible -> EP key must be hashed!)
    pos.set_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", false);
    uint64_t h_ep = book::polyglot_hash(pos);
    if (h_ep != 0x22a48b5a8e47ff78ULL) {
        std::cerr << "FAIL: Polyglot 1.e4 d5 2.e5 f5 hash got=0x" << std::hex << h_ep
                  << " expected=0x22a48b5a8e47ff78\n" << std::dec;
        ++failures;
    } else {
        std::cout << "PASS: Polyglot EP hash (0x22a48b5a8e47ff78)\n";
    }

    // 3. NNUE overflow & incremental/Finny equivalence test
    if (!nnue::run_selftest()) {
        std::cerr << "FAIL: NNUE selftest\n";
        ++failures;
    } else {
        std::cout << "PASS: NNUE SCReLU AVX2 overflow & incremental/Finny selftest\n";
    }

    // 4. Incremental Zobrist & PeSTO consistency via Kiwipete perft(3)
    pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false);
    uint64_t kn = movegen::perft(pos, 3);
    if (kn != 97862ULL) {
        std::cerr << "FAIL: Kiwipete perft(3) got=" << kn << " expected=97862\n";
        ++failures;
    } else {
        std::cout << "PASS: Kiwipete perft(3) == 97862 (hash/eval consistency verified in debug)\n";
    }

    // 5. Differential check for short-circuit movegen::has_legal_move
    {
        const char* fens[] = {
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/1K6/8/8/8/8/2Q5/k7 b - - 1 1",           // stalemate
            "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",            // checkmate
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", // EP/pin
            "7k/8/8/8/8/8/8/rRK2R2 w BF - 0 1",          // Chess960 pinned rook
            "k7/8/8/8/8/8/8/4KR1R w F - 0 1",            // Chess960
        };
        bool hlm_ok = true;
        for (const char* f : fens) {
            Board t;
            t.set_fen(f, true);
            movegen::MoveList ml;
            movegen::generate_legal(t, ml);
            if (movegen::has_legal_move(t) != (ml.count > 0)) {
                std::cerr << "FAIL: has_legal_move mismatch on " << f << "\n";
                hlm_ok = false;
            }
        }
        if (!hlm_ok) ++failures;
        else std::cout << "PASS: movegen::has_legal_move differential check\n";
    }

    // 6. Differential fuzz check for movegen::is_legal & noisy/quiet partition
    if (!movegen::run_is_legal_selftest()) {
        std::cerr << "FAIL: movegen::is_legal fuzz selftest\n";
        ++failures;
    } else {
        std::cout << "PASS: movegen::is_legal & noisy/quiet partition (~50k fuzz moves)\n";
    }

    if (failures == 0) {
        std::cout << "ALL SELFTESTS PASSED\n";
    } else {
        std::cout << failures << " SELFTEST(S) FAILED\n";
    }
    return failures == 0 ? 0 : 1;
}

void loop() {
    Board pos; // Detached during game replay; worker owns and resets its own nnue::State
    Searcher searcher;
    std::thread search_thread;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "uci") {
            std::cout << "id name NekoChess\n"
                      << "id author NightCat\n"
                      << "option name Hash type spin default 128 min 1 max 4096\n"
                      << "option name Threads type spin default 1 min 1 max 256\n"
                      << "option name Move Overhead type spin default 20 min 0 max 5000\n"
                      << "option name Ponder type check default false\n"
                      << "option name SyzygyPath type string default <empty>\n"
                      << "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n"
                      << "option name UCI_Chess960 type check default false\n"
                      << "option name OwnBook type check default false\n"
                      << "option name BookPath type string default <empty>\n"
                      << "option name EvalFile type string default <empty>\n"
                      << "uciok\n" << std::flush;
        } else if (cmd == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (cmd == "ucinewgame") {
            join_search(search_thread, searcher);
            searcher.clear();
            pos.set_fen(STARTPOS_FEN, g_chess960);
        } else if (cmd == "setoption") {
            join_search(search_thread, searcher);
            cmd_setoption(searcher, pos, iss);
        } else if (cmd == "position") {
            join_search(search_thread, searcher);
            cmd_position(pos, iss);
        } else if (cmd == "go") {
            join_search(search_thread, searcher);
            std::string first_tok;
            std::streampos saved = iss.tellg();
            if (iss >> first_tok && first_tok == "perft") {
                int depth = 1;
                iss >> depth;
                auto t0 = std::chrono::steady_clock::now();
                uint64_t n = movegen::perft_divide(pos, depth);
                auto t1 = std::chrono::steady_clock::now();
                int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
                std::cout << "Time: " << ms << " ms (" << ((n * 1000ULL) / static_cast<uint64_t>(ms)) << " nps)\n" << std::flush;
            } else {
                iss.clear();
                iss.seekg(saved);
                SearchLimits limits = parse_go(iss);
                Board search_pos = pos;
                searcher.prepare_search(search_pos, limits);
                search_thread = std::thread([&searcher, search_pos, limits]() mutable {
                    searcher.search(search_pos, limits, true);
                });
            }
        } else if (cmd == "ponderhit") {
            searcher.ponderhit();
        } else if (cmd == "stop") {
            join_search(search_thread, searcher);
        } else if (cmd == "quit") {
            join_search(search_thread, searcher);
            break;
        } else if (cmd == "d") {
            join_search(search_thread, searcher);
            std::cout << pos.pretty()
                      << "Polyglot: 0x" << std::hex << book::polyglot_hash(pos) << std::dec << "\n"
                      << "Eval: " << evaluate_detached(pos) << " cp\n" << std::flush;
        } else if (cmd == "eval") {
            join_search(search_thread, searcher);
            std::cout << evaluate_detached(pos) << " cp\n" << std::flush;
        } else if (cmd == "perft") {
            join_search(search_thread, searcher);
            int depth = 1;
            iss >> depth;
            uint64_t n = movegen::perft(pos, depth);
            std::cout << n << "\n" << std::flush;
        } else if (cmd == "bench") {
            join_search(search_thread, searcher);
            int depth = 11;
            int threads = 1;
            iss >> depth >> threads;
            run_bench(depth, threads);
        } else if (cmd == "selftest") {
            join_search(search_thread, searcher);
            run_selftest();
        }
    }

    join_search(search_thread, searcher);
    syzygy::free();
}

} // namespace nekochess::uci
