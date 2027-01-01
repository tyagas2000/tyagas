# tyagas 8.0 — Rust NNUE Chess Engine

[![CI](https://github.com/tyagas2000/tyagas/actions/workflows/ci.yml/badge.svg)](https://github.com/tyagas2000/tyagas/actions/workflows/ci.yml)

**tyagas** is a high-performance, UCI-compatible chess engine written from scratch in pure Rust (zero external chess libraries), targeting both desktop x86_64 (AVX2) and mobile Android ARM64 (NEON, 16 KB page-size aligned).

- **Companion Android App:** [ChessTrainer](https://github.com/tyagas2000/ChessTrainer) (offline multi-engine training, puzzles, and Game Review)
- **License:** **GNU General Public License v3.0 (GPL-3.0-only)** — see [LICENSE](LICENSE).

---

## Architecture Overview

- **Board Representation & Move Generation**
  - 64-bit Bitboards with precomputed Magic Bitboards for fast sliding-piece attack lookups.
  - Full Zobrist hashing (pieces, castling rights, en passant, side to move) plus incremental Zobrist `pawn_key`, `non_pawn_key[2]`, and `minor_key` for correction history lookups.
  - Complete legal move generation (castling, en passant, promotions, pins, double check), verified with standard Perft suites.
- **Evaluation (NNUE)**
  - Perspective-based **`(768×8hm → 512)×2 → 1`** SCReLU architecture with **8 Horizontally Mirrored King Buckets** (`sq ^ 7` mirroring when the king is on files `e..=h`) and **8 Material-Count Output Buckets** (`(piece_count - 2) / 4`, clamped to `0..7`), `i16` quantized (`QA = 255`, `QB = 64`, `SCALE = 400`, `6,308,928` bytes).
  - Trained on RTX 4060 (CUDA) using `bullet` with a shared `l0f` input factoriser merged at export (`240` superbatches on `test80-2023-11-nov.binpack`, final loss `0.041605`).
  - Default weights embedded via `include_bytes!` (`trainer/checkpoints/tyagas-v8-kb8-test80/quantised.bin`); legacy 1-bucket (`803,904` B) and 8-bucket (`6,308,928` B) weights can also be loaded at runtime via UCI `EvalFile` (~7.0 MB Linux `x86_64` / Windows `x86_64` / stripped Android ARM64 binary).
  - Zero-heap incremental accumulator updates backed by a **Finny Table** (`[perspective][mirror][bucket]`) for delta refreshes on king bucket/mirror transitions, with cold-path separation keeping the hot loop tight.
  - Aligned 4× unrolled **x86_64 AVX2** (`_mm256_mullo_epi16` + `_mm256_madd_epi16`, runtime-detected) and **ARM64 NEON** (`vmulq_s16` + `vmlal_s16`) SIMD kernels, verified bit-exact (0 cp diff) against the exact `i64` scalar fallback across all 8 output buckets.
  - Optional `PlayStyle` overlay (`Balanced` has zero overhead).
- **Search**
  - Negamax + Alpha-Beta with Iterative Deepening and **Dynamic Aspiration Windows** (initial delta `14`, gradual widening `delta += delta / 2 + 5`).
  - Lock-free shared Transposition Table (Exact/Alpha/Beta bounds, mate-score ply adjustment).
  - **Lazy SMP** multi-core search with persistent worker thread pool.
  - **Continuation History** (**1-ply + 2-ply + 4-ply**) integrated into both quiet move ordering and LMR.
  - **Capture History** (`[12][64][6]`) integrated into scaled MVV-LVA move ordering, beta-cutoff bonuses/maluses, and capture SEE pruning thresholds.
  - **Multi-Component Correction History** (Pawn + White Non-Pawn + Black Non-Pawn + Minor correction tables, normalized weighted blend clamped to `±80 cp` with gravity updates) in `Balanced` mode.
  - **Singular Extensions** (with non-PV double extensions, Multi-Cut, and negative extensions) and **ProbCut** (SEE-filtered tactical verification at non-PV nodes `depth >= 5`).
  - **SEE** (Static Exchange Evaluation with x-ray batteries, en passant, promotion, king recapture checks) for move ordering and pruning.
  - `improving` heuristic, **RFP** (Reverse Futility Pruning), **IIR** (Internal Iterative Reduction), **NMP** (Null Move Pruning), **LMR** (Late Move Reductions), **LMP** (Late Move Pruning), **History Pruning**, Check Extensions, Killer Moves, History Heuristic, and Quiescence Search.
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
| **tyagas 8.0** vs tyagas 7.0 (`8+0.08`, 1t, 32 MB) | 200 | `61-26-113` (`58.75%`) | **`+61.43 ± 33.57`** | `99.99%` |
| **tyagas 8.0 NNUE (KB8 `test80`)** vs v8 Search Baseline | 200 | `45-36-119` (`52.25%`) | **`+15.65 ± 33.91`** | `81.81%` |
| **tyagas 8.0-dev Search** vs v8 SIMD Baseline | 200 | `22-16-162` (`51.50%`) | **`+10.43 ± 20.37`** | `84.26%` |
| **tyagas 8.0-dev SIMD** vs tyagas 7.0 (`8+0.08`, 1t, 32 MB) | 200 | `41-26-133` (`53.75%`) | **`+26.11 ± 27.61`** | `96.88%` |
| **tyagas 7.0** vs tyagas 6.0 (`8+0.08`, 1t, 32 MB) | 200 | `75-12-113` (`65.75%`) | **`+113.29 ± 34.23`** | `100.00%` |
| **tyagas 7.0 NNUE (512×2 OB8)** vs v7 Search Baseline (256×2) | 200 | `50-28-122` (`55.50%`) | **`+38.37 ± 29.96`** | `99.44%` |
| **tyagas 7.0-dev Search** vs tyagas 6.0 (`8+0.08`, 1t, 32 MB) | 200 | `59-9-132` (`62.50%`) | **`+88.74 ± 24.95`** | `100.00%` |
| tyagas 6.0 vs v5.1 Bullet (`10+0.1`, 1t, 32 MB) | 60 | `31-1-28` (`75.00%`) | **`+190.85 ± 57.53`** | `100.00%` |
| v4 NNUE vs Stockfish (`UCI_Elo=2900`) | 40 | `18-8-14` (`62.50%`) | **`+88.7`** | `97.5%` |
| v4 NNUE vs v3 Classical | 40 | `38-2-0` | **`+511.5`** | — |
| v3 Classical vs v2 Basic | 60 | `54-0-6` | **`+511.5`** | — |

Single-thread depth-11 benchmark (`./target/release/tyagas bench 11 1`): **1941.2 KN/s** (`1,333,710` nodes, `687.05 ms`, **+11.2% NPS** vs `tyagas 7.0`'s `1745.4 KN/s` on the same run). Zero crashes, zero illegal moves, and zero time forfeits across all test suites.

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

## NNUE Training (`trainer/`) & Built-in Self-Play Datagen

The engine includes a lock-free multi-threaded `bulletformat` self-play generator (`datagen`, balanced `|eval| <= 300 cp` opening filter + live swap-buffer mixing) and an out-of-core 2-pass global shuffler (`shuffle`):

```bash
./target/release/tyagas datagen --threads 12 --nodes 3000 --positions 100000000 --out trainer/data/selfplay
./target/release/tyagas shuffle --in trainer/data/selfplay --out trainer/data/selfplay_shuffled --buckets 64
```

The `trainer/` crate uses `bullet_lib` 1.0.0 with CUDA (`trainer/run_train.sh`) to train the `(768×8hm → 512)×2 → 1` (8 mirrored king buckets + 8 output buckets + `l0f` input factoriser) SCReLU network on `.binpack` / `bulletformat` datasets with checkpoint resume support. See [trainer/README.md](trainer/README.md).
