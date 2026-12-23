#pragma once

namespace nekochess::uci {

void loop();
void run_bench(int depth = 11);
int run_selftest();

} // namespace nekochess::uci
