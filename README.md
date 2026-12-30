# tyagas 7.0 — Rust NNUE Chess Engine

[![CI](https://github.com/tyagas2000/tyagas/actions/workflows/ci.yml/badge.svg)](https://github.com/tyagas2000/tyagas/actions/workflows/ci.yml)

**tyagas** is a high-performance, UCI-compatible chess engine written from scratch in pure Rust (zero external chess libraries), targeting both desktop x86_64 (AVX2) and mobile Android ARM64 (NEON, 16 KB page-size aligned).

- **Companion Android App:** [ChessTrainer](https://github.com/tyagas2000/ChessTrainer) (offline multi-engine training, puzzles, and Game Review)
- **License:** **GNU General Public License v3.0 (GPL-3.0-only)** — see [LICENSE](LICENSE).

---

## Architecture Overview

- **Board Representation & Move Generation**
  - 64-bit Bitboards with precomputed Magic Bitboards for fast sliding-piece attack lookups.
  - Full Zobrist hashing (pieces, castling rights, en passant, side to move) plus an incremental Zobrist `pawn_key` for pawn-structure lookups.
  - Complete legal move generation (castling, en passant, promotions, pins, double check), verified with standard Perft suites.
- **Evaluation (NNUE)**
  - Perspective-based `(768 → 512)×2 → 1` SCReLU architecture with **8 Material-Count Output Buckets** (`(piece_count - 2) / 4`, clamped to `0..7`), `i16` quantized (`QA = 255`, `QB = 64`, `SCALE = 400`, `803,904` bytes).
  - Trained on RTX 4060 (CUDA) using `bullet` (`160` superbatches / ~16B positions on `test80-2023-11-nov.binpack`).
  - Default weights embedded via `include_bytes!` (`trainer/checkpoints/tyagas-512-ob8/quantised.bin`); custom weights can be loaded at runtime via UCI `EvalFile` (~1.6 MB Linux `x86_64` / ~1.4 MB stripped Android ARM64 binary).
  - Zero-heap incremental accumulator updates on make/unmake with exact `i64` AVX2 SIMD (`x86_64`) and ARM64 NEON / scalar fallback (`aarch64`).
  - Optional `PlayStyle` overlay (`Balanced` has zero overhead).
- **Search**
  - Negamax + Alpha-Beta with Iterative Deepening and **Dynamic Aspiration Windows** (initial delta `14`, gradual widening `delta += delta / 2 + 5`).
  - Lock-free shared Transposition Table (Exact/Alpha/Beta bounds, mate-score ply adjustment).
  - **Lazy SMP** multi-core search with persistent worker thread pool.
  - **Continuation History** (1-ply Countermove + 2-ply Follow-up) integrated into both quiet move ordering and LMR.
  - **Pawn Correction History** (`[2][16384]` table keyed by incremental `pawn_key`) refining static NNUE evaluations in `Balanced` mode.
  - **Singular Extensions** (with non-PV double extensions, Multi-Cut, and negative extensions) and **ProbCut** (SEE-filtered tactical verification at non-PV nodes `depth >= 5`).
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
| **tyagas 7.0** vs tyagas 6.0 (`8+0.08`, 1t, 32 MB) | 200 | `75-12-113` (`65.75%`) | **`+113.29 ± 34.23`** | `100.00%` |
| **tyagas 7.0 NNUE (512×2 OB8)** vs v7 Search Baseline (256×2) | 200 | `50-28-122` (`55.50%`) | **`+38.37 ± 29.96`** | `99.44%` |
| **tyagas 7.0-dev Search** vs tyagas 6.0 (`8+0.08`, 1t, 32 MB) | 200 | `59-9-132` (`62.50%`) | **`+88.74 ± 24.95`** | `100.00%` |
| tyagas 6.0 vs v5.1 Bullet (`10+0.1`, 1t, 32 MB) | 60 | `31-1-28` (`75.00%`) | **`+190.85 ± 57.53`** | `100.00%` |
| v4 NNUE vs Stockfish (`UCI_Elo=2900`) | 40 | `18-8-14` (`62.50%`) | **`+88.7`** | `97.5%` |
| v4 NNUE vs v3 Classical | 40 | `38-2-0` | **`+511.5`** | — |
| v3 Classical vs v2 Basic | 60 | `54-0-6` | **`+511.5`** | — |

Single-thread depth-11 benchmark (`./target/release/tyagas bench 11 1`): **1895.0 KN/s** (`1,446,892` nodes, `763.53 ms`). Zero crashes, zero illegal moves, and zero time forfeits across all test suites.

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

The `trainer/` crate uses `bullet_lib` 1.0.0 with CUDA (`trainer/run_train.sh`) to train the `(768 → 512)×2 → 1` (8 output buckets) SCReLU network on `.binpack` / `bulletformat` datasets with checkpoint resume support. See [trainer/README.md](trainer/README.md).
