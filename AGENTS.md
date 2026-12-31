# AGENTS.md — NekoChess

Guidelines and invariants for AI agents working in `nightlight-hk/NekoChess`.

## Repository Status
- **Default branch:** `master` (public, **MIT License**).
- **Releases:** Do **not** publish GitHub releases or binaries on this repo unless the user explicitly asks.
- **Keep untracked:** `config.json`, `build/`, `temp/`, `files/`, and `ref_engines/` are local workspace/scratch directories (do not commit them).
- **Companion repos:**
  - `NekoTrain` (`../NekoTrain`, branch `main`, MIT) — NNUE training & `.neko` export pipeline.
  - `Nekogen` (`../Nekogen`, branch `main`, MIT) — cross-platform `.data` self-play/sparring generator.

## NNUE Architecture & `.neko` v1 Format
- **Current architecture:** `(768 × 10 → 2048) × 2 → 1 × 8` (`src/nnue.h`: `HIDDEN_SIZE = 2048`).
- **Quantization & scale:** `QA = 255`, `QB = 64`, `EVAL_SCALE = 400`, `FORMAT_VERSION = 1`.
- **Output weight clamp:** `|output_weights| <= 128` (enforced on load in `validate_weights()` for overflow-safe SCReLU `int16` multiplication).
- **Exact file sizes (40-byte header + raw `i16` weights):**
  - `HIDDEN_SIZE = 2048`: **`31,526,968` bytes**
  - `HIDDEN_SIZE = 1024` (legacy `v2.3` / `Phase2_Clean`): **`15,763,512` bytes**
- Do **not** break the `.neko` v1 binary layout without coordinating changes across `NekoTrain/scripts/export_neko.py` and `docs/NEKO_FORMAT.md`.

## Portability & SIMD Invariants
- Engine binaries **must run on all modern 64-bit CPUs** (x86-64 SSE2/AVX2 and ARM64 NEON), not just the host CPU.
- Default release build is **`ARCH=portable`** with runtime CPUID AVX2 dispatch (`-DNEKOCHESS_CPUID_DISPATCH` is auto-enabled for Zig builds).
- **Overflow guards:** Keep all `static_assert` lane-overflow checks intact in `Avx2Output`, `Sse2Output`, and `NeonOutput`.
  - `Avx2Output`: accumulates both perspectives in `sums[4]`, pairs `p01`/`p23` (`256 × 255² × 128 ≤ INT32_MAX` for `2048`), widens to `int64_t` in `finish()`.
  - `Sse2Output`: widens each `sums[j]` individually to `int64_t` before summing across `j` (combining in `int32` would overflow at `2048`).
  - `NeonOutput`: reduces each `int32x4_t` via `vaddlvq_s32` before summing into `int64_t`.
- **Memory safety:** `nnue::State` is ~305 KB at `HIDDEN_SIZE = 2048` — always heap-allocate it (`std::make_unique<State>()`, never on the stack).
- Keep `State::CACHE_SIZE = 16` and `EvalCache::SIZE = 1 << 17` unless A/B benchmarks beat them (`cs=8` and `ec=1<<18` both benchmarked slower on `2048`).
- Avoid software `_mm_prefetch` inside `Avx2Output::half()` unless re-measured on multiple CPUs (regressed `-7.9%` on Meteor Lake).

## Build & Verification Commands
Use `make` on Linux/macOS or `mingw32-make` on Windows (ensure MinGW-w64 `bin/` is in `PATH`). If Zig is installed (or stored under `temp/tools/zig/`), use it for the ARM64 NEON compile check.

```powershell
# Portable x86-64 release build (use `make` on Linux/macOS)
mingw32-make -j4 ARCH=portable

# Full selftest (bitboard, PeSTO, Polyglot, NNUE scalar==SSE2==AVX2 overflow & Finny walk, perft, movegen)
.\build\nekochess.exe --selftest

# ARM64 NEON compile check (zero warnings)
zig c++ -target aarch64-linux-gnu -mcpu=baseline -std=c++20 -Wall -Wextra -Wshadow -O2 -DNDEBUG -Isrc/fathom -DNEKOCHESS_CPUID_DISPATCH -c src/nnue.cpp -o temp/arm64_nnue_check.o
Remove-Item -ErrorAction SilentlyContinue temp/arm64_nnue_check.o
```

- Every change to `src/nnue.{h,cpp}` **must** pass `--selftest` and the ARM64 NEON compile check.
- Bit-exact optimizations **must** preserve exact node counts on fixed-depth benchmarks (e.g. `2,536,561` nodes on our 8-FEN `depth 13` suite with `v3_2048_p1_sb320.neko` and `Hash=64`).

## Local Workspace Layout (`temp/` & `files/`)
- `temp/binaries/nekochess_v23_1024.exe` — backed-up `1024` release binary for `Phase2_Clean` / `Phase1_sb320` benchmarks.
- `temp/checkpoints/` — saved `.neko` weights, `*_ckpt.tar.gz`, and `*_train.log` files.
- `temp/books/openings.pgn` — standard 30-opening book for `fastchess` (**do not** use `classic280.epd`, which is mate-in-15 puzzles).
- `temp/tools/fastchess_ext/fastchess-windows-x86-64/fastchess.exe` — match runner.
- `temp/matches/` — PGN outputs; `temp/reports/` — evaluation summaries.
- `files/` — reviews, contributor datasets, releases archive, and unrelated assets.

## Benchmarking Conventions
- On hybrid/small-L3 hosts, running `-concurrency 4` with `30 MB` `2048` nets thrashes shared L3 cache and pushes engines onto E-cores.
  - Use **`-concurrency 2`** for timed blitz matches (`5+0.05`, `1T`, `Hash=16`, `openings.pgn`).
  - Always pair timed matches with an **equal-nodes** match (`nodes=50000`) to separate eval strength from NPS/cache effects.
- Measure NPS improvements with **≥5 back-to-back runs** taking the median (watch out for turbo/thermal variance).

## Git & Shell Conventions
- Make **atomic commits** (one logical change per commit) and verify before pushing.
- Shell is **Windows PowerShell 5.1**: use `;` (never `&&`/`||`), check `$LASTEXITCODE`, and use `@'...'@ | python -` for multi-line inline Python.
- Never mix `gh.cmd` and `git` in the same shell command.
