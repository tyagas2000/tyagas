# tyagas 6.0 — Rust NNUE Chess Engine

[![CI](https://github.com/tyagas2000/tyagas/actions/workflows/ci.yml/badge.svg)](https://github.com/tyagas2000/tyagas/actions/workflows/ci.yml)

**tyagas** is a high-performance, UCI-compatible chess engine written from scratch in pure Rust (zero external chess libraries), targeting both desktop x86_64 (AVX2) and mobile Android ARM64 (NEON, 16 KB page-size aligned).

- **Companion Android App:** [ChessTrainer](https://github.com/tyagas2000/ChessTrainer) (offline multi-engine training, puzzles, and Game Review)
- **License:** **GNU General Public License v3.0 (GPL-3.0-only)** — see [LICENSE](LICENSE).

---

## Architecture Overview

- **Board Representation & Move Generation**
  - 64-bit Bitboards with precomputed Magic Bitboards for fast sliding-piece attack lookups.
  - Full Zobrist hashing (pieces, castling rights, en passant, side to move).
  - Complete legal move generation (castling, en passant, promotions, pins, double check), verified with standard Perft suites.
- **Evaluation (NNUE)**
  - Perspective-based `(768 → 256)×2 → 1` SCReLU architecture, `i16` quantized.
  - Trained on RTX 4060 (CUDA) using `bullet` (400 superbatches).
  - Default weights embedded via `include_bytes!` (`trainer/checkpoints/chessbot-256-400/quantised.bin`); custom weights can be loaded at runtime via UCI `EvalFile`.
  - Incremental accumulator updates on make/unmake with AVX2 SIMD (`x86_64`) and ARM64 NEON / scalar fallback (`aarch64`).
  - Optional `PlayStyle` overlay (`Balanced` has zero overhead).
- **Search**
  - Negamax + Alpha-Beta with Iterative Deepening and Aspiration Windows.
  - Lock-free shared Transposition Table (Exact/Alpha/Beta bounds, mate-score ply adjustment).
  - **Lazy SMP** multi-core search with persistent worker thread pool.
  - **SEE** (Static Exchange Evaluation with x-ray batteries, en passant, promotion, king recapture checks) for move ordering and pruning.
  - `improving` heuristic, **RFP** (Reverse Futility Pruning), **IIR** (Internal Iterative Reduction), **NMP** (Null Move Pruning), **LMR** (Late Move Reductions), **LMP** (Late Move Pruning), Check Extensions, Killer Moves, History Heuristic, and Quiescence Search.
  - Sudden-death / Bullet time management (`Move Overhead`, adaptive soft/hard limits, single-move instant exit, low-time protection, `~1024`-node clock polling).

---

## UCI Options

| Option | Type | Default | Range / Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `Hash` | spin | `64` | `1..4096` MB | Transposition table size |
| `Threads` | spin | `1` | `1..64` | Lazy SMP search threads |
| `Move Overhead` | spin | `25` | `0..1000` ms | Latency buffer deducted from remaining clock |
| `MultiPV` | spin | `1` | `1..10` | Number of principal variations (`1` has zero overhead) |
| `EvalFile` | string | embedded | file path | Optional external quantized NNUE weights |
| `UCI_LimitStrength` | check | `false` | `true`/`false` | Enable calibrated Elo limiting |
| `UCI_Elo` | spin | `2000` | `1000..3000` | Target playing strength (depth/node cap + softmax noise) |
| `PlayStyle` | combo | `Balanced` | `Balanced`, `Aggressive`, `Solid`, `Tactical` | Mild stylistic evaluation overlay |

---

## Benchmark / Strength Results (`fastchess` / `cutechess-cli`)

| Matchup | Games | Score (W-L-D) | Elo Difference | LOS |
| :--- | :--- | :--- | :--- | :--- |
| **tyagas 6.0** vs v5.1 Bullet (`10+0.1`, 1t, 32 MB) | 60 | `31-1-28` (`75.00%`) | **`+190.85 ± 57.53`** | `100.00%` |
| v4 NNUE vs Stockfish (`UCI_Elo=2900`) | 40 | `18-8-14` (`62.50%`) | **`+88.7`** | `97.5%` |
| v4 NNUE vs v3 Classical | 40 | `38-2-0` | **`+511.5`** | — |
| v3 Classical vs v2 Basic | 60 | `54-0-6` | **`+511.5`** | — |

Zero crashes, zero illegal moves, and zero time forfeits across all test suites.

---

## Build & Test

### Linux (`x86_64`)

```bash
cargo build --release
cargo test --release
./target/release/tyagas suite          # Standard 5-position Perft suite
./target/release/tyagas bench 10 4     # Depth-10, 4-thread NNUE benchmark
printf "uci\nquit\n" | ./target/release/tyagas
```

### Android ARM64 (`aarch64-linux-android`, 16 KB ELF aligned)

Required for Android 15+ 16 KB page-size compatibility (`PT_LOAD Align = 0x4000`):

```bash
export NDK_BIN="$HOME/Android/Sdk/ndk/27.2.12479018/toolchains/llvm/prebuilt/linux-x86_64/bin"
rustup target add aarch64-linux-android
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK_BIN/aarch64-linux-android26-clang" \
RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384" \
cargo build --release --target aarch64-linux-android
cp target/aarch64-linux-android/release/tyagas libtyagas.so
"$NDK_BIN/llvm-strip" libtyagas.so
readelf -lW libtyagas.so | grep LOAD
```

---

## NNUE Training (`trainer/`)

The `trainer/` crate uses `bullet_lib` 1.0.0 with CUDA (`trainer/run_train.sh`) to train the `(768 → 256)×2 → 1` SCReLU network on `.binpack` / `bulletformat` datasets with checkpoint resume support. See [trainer/README.md](trainer/README.md).
