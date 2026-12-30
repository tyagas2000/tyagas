use std::env;
use std::process;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use tyagas::attacks;
use tyagas::nnue;
use tyagas::perft;
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::search::{SearchLimits, SearchPool, MAX_THREADS, MIN_THREADS};
use tyagas::tt::{TranspositionTable, DEFAULT_HASH_MB};
use tyagas::uci;

const BENCH_POSITIONS: [(&str, &str); 5] = [
    ("Startpos", STARTPOS_FEN),
    (
        "Kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ),
    (
        "Middlegame",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ),
    (
        "Position 4",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    ),
    (
        "Position 5",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ),
];

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  tyagas [uci]                    Start the UCI protocol loop (default)");
    eprintln!("  tyagas bench [depth] [threads]  Run fixed-depth multi-core NNUE benchmark");
    eprintln!("  tyagas suite                    Run the standard 5-position Perft suite");
    eprintln!("  tyagas perft <depth> [fen]      Run Perft on startpos or a custom FEN");
    eprintln!("  tyagas divide <depth> [fen]     Run Perft divide on startpos or a custom FEN");
}

fn parse_depth_and_fen(args: &[String]) -> (u32, String) {
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }
    let depth = args[0].parse::<u32>().unwrap_or_else(|_| {
        eprintln!("Invalid depth: '{}'", args[0]);
        process::exit(1);
    });
    let fen = if args.len() >= 2 {
        args[1..].join(" ")
    } else {
        STARTPOS_FEN.to_string()
    };
    (depth, fen)
}

fn run_bench(depth: u32, threads: usize) {
    attacks::init();
    let net = nnue::embedded();
    let tt = Arc::new(TranspositionTable::new(DEFAULT_HASH_MB));
    let stop = Arc::new(AtomicBool::new(false));
    let threads = threads.clamp(MIN_THREADS, MAX_THREADS);
    let pool = SearchPool::new(threads);

    println!(
        "Benchmark | Depth: {depth} | Threads: {threads} | Hash: {DEFAULT_HASH_MB} MB | Eval: Embedded NNUE"
    );
    println!(
        "{:<12} {:>6} {:>12} {:>10} {:>11} {:>8}",
        "Position", "Score", "Nodes", "Time (ms)", "KN/s", "Best"
    );
    println!("{}", "-".repeat(64));

    let mut total_nodes = 0u64;
    let total_start = Instant::now();

    for (name, fen) in BENCH_POSITIONS {
        tt.clear();
        let pos = Position::from_fen(fen).expect("valid bench FEN");
        let h = pos.hash;
        let limits = SearchLimits {
            max_depth: depth,
            depth_explicit: true,
            threads,
            ..Default::default()
        };
        let t0 = Instant::now();
        let res = pool.search_blocking(
            &pos,
            &[h],
            Arc::clone(&tt),
            Some(Arc::clone(&net)),
            limits,
            Arc::clone(&stop),
            false,
        );
        let secs = t0.elapsed().as_secs_f64();
        let knps = if secs > 0.0 {
            (res.nodes as f64) / secs / 1_000.0
        } else {
            0.0
        };
        let best = res
            .best_move
            .map(|m| m.to_uci())
            .unwrap_or_else(|| "0000".to_string());

        println!(
            "{:<12} {:>6} {:>12} {:>10.2} {:>11.1} {:>8}",
            name,
            res.score,
            res.nodes,
            secs * 1000.0,
            knps,
            best
        );
        total_nodes += res.nodes;
    }

    let total_secs = total_start.elapsed().as_secs_f64();
    let avg_knps = if total_secs > 0.0 {
        (total_nodes as f64) / total_secs / 1_000.0
    } else {
        0.0
    };
    println!("{}", "-".repeat(64));
    println!(
        "Total nodes: {} | Total time: {:.2} ms | Average speed: {:.1} KN/s",
        total_nodes,
        total_secs * 1000.0,
        avg_knps
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();

    match args.first().map(String::as_str) {
        None | Some("uci") => {
            uci::uci_loop();
        }
        Some("bench") => {
            let depth = args
                .get(1)
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(10)
                .max(1);
            let threads = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            run_bench(depth, threads);
        }
        Some("suite") => {
            if !perft::run_perft_suite() {
                process::exit(1);
            }
        }
        Some("perft") => {
            let (depth, fen) = parse_depth_and_fen(&args[1..]);
            attacks::init();
            let mut pos = Position::from_fen(&fen).unwrap_or_else(|e| {
                eprintln!("FEN error: {e}");
                process::exit(1);
            });
            let start = Instant::now();
            let nodes = perft::perft(&mut pos, depth);
            let secs = start.elapsed().as_secs_f64();
            let mnps = if secs > 0.0 {
                (nodes as f64) / secs / 1_000_000.0
            } else {
                0.0
            };
            println!(
                "Depth: {} | Nodes: {} | Time: {:.2} ms | NPS: {:.2} MN/s",
                depth,
                nodes,
                secs * 1000.0,
                mnps
            );
        }
        Some("divide") => {
            let (depth, fen) = parse_depth_and_fen(&args[1..]);
            let mut pos = Position::from_fen(&fen).unwrap_or_else(|e| {
                eprintln!("FEN error: {e}");
                process::exit(1);
            });
            perft::perft_divide(&mut pos, depth);
        }
        Some(other) => {
            eprintln!("Unknown command: '{other}'");
            print_usage();
            process::exit(1);
        }
    }
}
