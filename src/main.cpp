#include "bitboard.h"
#include "board.h"
#include "eval.h"
#include "movegen.h"
#include "search.h"
#include "uci.h"
#include "zobrist.h"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    nekochess::bitboard::init();
    nekochess::zobrist::init();
    nekochess::eval::init();
    nekochess::Searcher::init_tables();

    if (argc >= 2) {
        std::string arg = argv[1];
        if (arg == "--selftest") {
            return nekochess::uci::run_selftest();
        } else if (arg == "--bench") {
            int depth = (argc >= 3) ? std::atoi(argv[2]) : 11;
            int threads = (argc >= 4) ? std::atoi(argv[3]) : 1;
            nekochess::uci::run_bench(depth, threads);
            return 0;
        } else if (arg == "--perft" && argc >= 3) {
            int depth = std::atoi(argv[2]);
            std::string fen = (argc >= 4) ? argv[3] : nekochess::STARTPOS_FEN;
            bool c960 = (argc >= 5 && std::string(argv[4]) == "960");
            nekochess::Board pos;
            if (!pos.set_fen(fen, c960)) {
                std::cerr << "Invalid FEN\n";
                return 1;
            }
            nekochess::movegen::perft_divide(pos, depth);
            return 0;
        }
    }

    nekochess::uci::loop();
    return 0;
}
