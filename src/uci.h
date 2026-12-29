#pragma once

#include <mutex>

namespace nekochess::uci {

inline std::mutex output_mutex;

void loop(int initial_hash_mb = 128);
void run_bench(int depth = 11, int threads = 1);
int run_selftest();

} // namespace nekochess::uci
