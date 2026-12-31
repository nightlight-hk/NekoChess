# NekoChess

**NekoChess** is a fast, portable **C++20** UCI chess engine written from scratch with a quantized NNUE evaluation, adaptive time management across all time controls (hyperbullet to classical), Lazy SMP multithreading, Chess960/DFRC support, Polyglot opening books, and Syzygy endgame tablebases.

Licensed under the **MIT License**.

## Ecosystem
- **[NekoChess](https://github.com/nightlight-hk/NekoChess)** — C++20 UCI chess engine (this repository)
- **[Nekogen](https://github.com/nightlight-hk/Nekogen)** — Cross-platform multi-engine `bulletformat` data generator
- **[NekoTrain](https://github.com/nightlight-hk/NekoTrain)** — Open-source NNUE training pipeline for `.neko` networks

> **Note:** Prebuilt release binaries and trained `.neko` weights are not published here yet. Build from source below, and supply your own `.neko` network via `EvalFile` (or leave it empty to use the built-in PeSTO fallback evaluator).

---

## Features

### Evaluation
- **Quantized NNUE (`.neko` v1 format):** `(768×10 → 1024)×2 → 1×8` architecture
  - 10 horizontally mirrored king input buckets (side-to-move perspective)
  - 8 material-based output buckets with SCReLU activation (`QA = 255`, `QB = 64`, `EVAL_SCALE = 400`)
  - Finny table refresh caching and lazy accumulator propagation
  - Portable SIMD with runtime CPUID dispatch (x86-64 AVX2 / SSE2, ARM64 NEON)
- **Built-in PeSTO Fallback:** Tapered PeSTO evaluation is active automatically whenever `EvalFile` is `<empty>`.

### Search
- Principal Variation Search (PVS) with iterative deepening and aspiration windows
- **Lazy SMP** multithreading (`1–256` threads) with a lock-free transposition table
- Null-move pruning, Late Move Reductions (LMR), reverse futility pruning, futility pruning, SEE pruning, and late quiet-check SEE pruning
- Singular extensions and a dedicated mate solver (`src/mate.{h,cpp}`)
- Killers, countermoves, quiet history, capture history, sparse continuation history, and pawn/non-pawn correction history
- Quiescence search with check/capture handling

### Universal Time Management
- Smooth soft/hard clock allocation supporting sudden death, increment, `movestogo`, `movetime`, `nodes`, `soft_nodes`, `depth`, `mate`, `infinite`, and `ponder` / `ponderhit`
- Adjusts dynamically using best-move stability, root node-share distribution, score drops, and configurable `Move Overhead`

### Chess Variants, Books & Tablebases
- Standard Chess and **`UCI_Chess960`** (FRC / DFRC)
- **Polyglot** (`.bin`) opening book support
- **Syzygy** WDL/DTZ endgame tablebase probing via bundled [Fathom](src/fathom/LICENSE) (MIT)
- Portable 64-bit x86-64 and ARM64 builds (GCC, Clang, static MinGW-w64, Zig)

---

## Strength & Benchmarks

Measured natively on Windows (`g++ 16.1.0`, `ARCH=portable`, `fastchess`, `10+0.1`, 1 thread, `Hash=16`, `Phase2_Clean` `.neko` network, **142 games, 0 time losses**):

| Opponent | Games | W / D / L | Score | dElo (95% CI) | Anchor | Implied Elo |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| `NekoChess 6b2c342` (prev.) | 20 | 18 / 1 / 1 | 92.5% | +436 (−176/+362) | — | — |
| `Stockfish 19` (`UCI_Elo=3190`) | 40 | 26 / 10 / 4 | 77.5% | +215 (−92/+131) | 3,190 | 3,405 |
| `Patricia 5.1` | 42 | 11 / 24 / 7 | 54.8% | +33 (−69/+72) | ~3,500 | 3,533 |
| `Reckless 0.9.0` | 20 | 0 / 10 / 10 | 25.0% | −191 (−128/+93) | ~3,766 | 3,575 |
| `Stockfish 19` (Full) | 20 | 0 / 3 / 17 | 7.5% | −436 (−362/+142) | ~3,780 | 3,344 |

- **Combined CCRL Blitz 1CPU MLE Estimate:** **`~3,517 ± 84 Elo`** (`95% CI: 3,433–3,601`)
  - Conservative (`SF19 = 3,700`): `~3,501 ± 82 Elo`
  - Patricia + Reckless only: `~3,544 ± 92 Elo`

### `bench 12` Speed (Native Windows)

| Configuration | Portable (`x86-64`) | Native (`-march=native` + PEXT) |
| :--- | ---: | ---: |
| PeSTO (`1T`) | 3.37 MNPS | 3.43 MNPS |
| NNUE `Phase2_Clean` (`1T`) | 1.84 MNPS | 1.89 MNPS |
| NNUE `Phase2_Clean` (`4T`) | 5.46 MNPS | 5.68 MNPS |

---

## Building from Source

Requires a **C++20** compiler (`g++` or `clang++`), a **C11** compiler (for Fathom), and `make`.

```bash
# Portable 64-bit release build (default, works on all modern x86-64 / ARM64 CPUs)
make

# Host-tuned native build (enables -march=native / -mcpu=native and PEXT on x86-64)
make ARCH=native

# Debug build (-O1 -g -DDEBUG)
make debug

# Remove build artifacts
make clean
```

Outputs are written to `build/nekochess` (`build/nekochess.exe` on Windows, automatically statically linked under MinGW-w64) and `build/nekochess_debug`.

You can override `CXX`, `CC`, and `BUILD_DIR` for cross-compilation or side-by-side builds (Zig toolchains automatically enable `-DNEKOCHESS_CPUID_DISPATCH` and `-mcpu=baseline`):

```bash
make CXX="zig c++" CC="zig cc" BUILD_DIR=build-zig
```

---

## Usage

### Command-Line Flags

| Flag | Description |
| :--- | :--- |
| *(none)* | Start the interactive UCI loop (default) |
| `--selftest` | Run bitboard, PeSTO, Polyglot, and engine self-tests |
| `--bench [depth] [threads]` | Run the built-in benchmark (default depth `11`, `1` thread) |
| `--perft <depth> [fen] [960]` | Run perft divide from startpos or a FEN (pass `960` for Chess960) |
| `--hash-mb <1..4096>` | Start the UCI loop with an initial hash table size in MB |

### UCI Options

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | spin | `128` | `1`–`4096` | Transposition table size in MB (overridden by `--hash-mb`) |
| `Threads` | spin | `1` | `1`–`256` | Number of Lazy SMP search threads |
| `Move Overhead` | spin | `20` | `0`–`5000` | Safety buffer in milliseconds subtracted per move |
| `Ponder` | check | `false` | `true`/`false` | Enable pondering (`go ponder` / `ponderhit`) |
| `SyzygyPath` | string | `<empty>` | path | Semicolon/colon-separated Syzygy tablebase directories |
| `SyzygyProbeDepth` | spin | `1` | `1`–`100` | Minimum search depth to probe Syzygy tablebases |
| `UCI_Chess960` | check | `false` | `true`/`false` | Enable Chess960 / DFRC castling rules |
| `OwnBook` | check | `false` | `true`/`false` | Probe the loaded Polyglot opening book |
| `BookPath` | string | `<empty>` | path | Path to a Polyglot `.bin` book (alias: `BookFile`) |
| `EvalFile` | string | `<empty>` | path | Path to a `.neko` NNUE network (`<empty>` uses PeSTO) |

### Console Commands
Inside the UCI loop, the following utility commands are also accepted:
- `d` — print the board, Polyglot hash, and static evaluation
- `eval` — print the static evaluation in centipawns
- `perft <depth>` — run perft on the current position
- `bench [depth] [threads]` — run the benchmark suite
- `selftest` — run internal self-tests

---

## Source Layout

```text
src/
├── bitboard.{h,cpp}      # Fancy magic / PEXT bitboards and attack tables
├── board.{h,cpp}         # Position state, make/unmake, FEN, Chess960 castling
├── book.{h,cpp}          # Polyglot opening book reader & hashing
├── eval.{h,cpp}          # Evaluation dispatch and PeSTO fallback
├── fathom/               # Bundled Fathom Syzygy WDL/DTZ tablebase library (MIT)
├── main.cpp              # Entry point and CLI flag handling
├── mate.{h,cpp}          # Dedicated mate solver
├── movegen.{h,cpp}       # Legal move generation and perft
├── nnue.{h,cpp}          # Quantized SCReLU NNUE, Finny tables, SIMD dispatch
├── polyglot_keys.h       # Standard Polyglot Zobrist keys
├── search.{h,cpp}        # PVS, Lazy SMP, pruning, extensions, move ordering
├── syzygy.{h,cpp}        # Syzygy integration layer
├── time_manager.{h,cpp}  # Adaptive soft/hard time management
├── tt.{h,cpp}            # Lock-free transposition table
├── types.h               # Core chess types and constants
├── uci.{h,cpp}           # UCI protocol loop, bench, and selftest runner
└── zobrist.{h,cpp}       # Zobrist hashing keys
```

---

## License & Credits
- **NekoChess:** [MIT License](LICENSE)
- **Fathom** (Syzygy tablebase probing in `src/fathom/`): [MIT License](src/fathom/LICENSE)
- **CPU Contributors:** See [CPU_CONTRIBUTORS.txt](CPU_CONTRIBUTORS.txt) for everyone who donated CPU time to generate NekoChess self-play training data.
