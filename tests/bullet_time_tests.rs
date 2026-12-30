use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use tyagas::attacks;
use tyagas::movegen::parse_uci_move;
use tyagas::nnue;
use tyagas::position::Position;
use tyagas::search::{compute_time_budget, SearchLimits, SearchPool};
use tyagas::tt::TranspositionTable;
use tyagas::types::Color;

#[test]
fn sudden_death_time_budget_pacing_and_low_time() {
    // 1+0 opening (60_000 ms, inc = 0, fullmove = 1) should be conservative (< 1000 ms soft).
    let opening_limits = SearchLimits {
        wtime_ms: Some(60_000),
        btime_ms: Some(60_000),
        winc_ms: 0,
        binc_ms: 0,
        move_overhead_ms: 25,
        ..Default::default()
    };
    let opening = compute_time_budget(&opening_limits, Color::White, 1);
    assert!(opening.is_clock_game);
    assert!(!opening.is_sudden_death_low);
    assert!(opening.soft_ms.unwrap() <= 800, "opening soft too high: {:?}", opening.soft_ms);
    assert!(opening.hard_ms.unwrap() >= opening.soft_ms.unwrap());

    // Middlegame (move 25) gets a slightly larger fraction than move 1.
    let mid = compute_time_budget(&opening_limits, Color::White, 25);
    assert!(mid.soft_ms.unwrap() >= opening.soft_ms.unwrap());

    // Low-time ultra-fast mode (< 2000 ms).
    let low_limits = SearchLimits {
        wtime_ms: Some(1_500),
        winc_ms: 0,
        move_overhead_ms: 25,
        ..Default::default()
    };
    let low = compute_time_budget(&low_limits, Color::White, 40);
    assert!(low.is_sudden_death_low);
    assert!(low.soft_ms.unwrap() <= 35, "low soft too high: {:?}", low.soft_ms);
    assert!(low.hard_ms.unwrap() <= 75, "low hard too high: {:?}", low.hard_ms);

    // Critical time (< 300 ms).
    let crit_limits = SearchLimits {
        wtime_ms: Some(200),
        winc_ms: 0,
        move_overhead_ms: 25,
        ..Default::default()
    };
    let crit = compute_time_budget(&crit_limits, Color::White, 55);
    assert!(crit.is_sudden_death_low);
    assert_eq!(crit.soft_ms, Some(1));
    assert!(crit.hard_ms.unwrap() <= 8, "crit hard too high: {:?}", crit.hard_ms);

    // Below move overhead clamps safely to 1 ms instead of underflowing or stalling.
    let tiny_limits = SearchLimits {
        wtime_ms: Some(10),
        winc_ms: 0,
        move_overhead_ms: 25,
        ..Default::default()
    };
    let tiny = compute_time_budget(&tiny_limits, Color::White, 60);
    assert_eq!(tiny.soft_ms, Some(1));
    assert_eq!(tiny.hard_ms, Some(1));
    assert!(tiny.is_sudden_death_low);

    // movetime deducts Move Overhead cleanly.
    let mt_limits = SearchLimits {
        move_time_ms: Some(500),
        move_overhead_ms: 50,
        ..Default::default()
    };
    let mt = compute_time_budget(&mt_limits, Color::White, 10);
    assert_eq!(mt.hard_ms, Some(450));
    assert_eq!(mt.soft_ms, Some(450));
}

#[test]
fn single_legal_move_exits_immediately() {
    attacks::init();
    // Black king on a8 is in check from queen on a7? No, pawn on a7 blocks.
    // White king on h1, Black rook on h8, Black king on f1: only legal move is g1? No.
    // Simplest forced single legal move: White Kh1, Pa2 (blocked by pa3), Black Kg3, Rh2 -> only Kg1?
    // Verify: "7k/8/8/8/8/6k1/5p1P/7K w - - 0 1" -> White king on h1, black pawn f2, black king g3:
    // h1 can't go to g2 (kg3), g1 (kg3/f2), h2 (own pawn) -> stalemate.
    // Better: "k7/8/8/8/8/8/6PP/6RK b - - 0 1" -> Black king on a8 can go b8/b7/a7.
    // Guaranteed single legal move: "k7/R7/2K5/8/8/8/8/8 b - - 0 1" -> Black king on a8, check by Ra7,
    // controlled by Kc6 -> ONLY legal move is Kb8 (wait a7 is defended by nothing? Kc6 defends b7 only! So Kxa7 or Kb8).
    // Put White Kc7: "k7/R7/2K5" -> wait: "k7/1R6/2K5/8/8/8/8/8 b - - 0 1" -> only Ka7!
    // Check: a8 in check? No. b8 covered by Rb7 & Kc6, b7 covered by Kc6 -> Wait a7 is covered by Rb7!
    // Put White pawn on a6, Black king on a8, White queen on b6 -> "k7/8/PQ6/8/8/8/8/4K3 b - - 0 1" (stalemate).
    // Cleanest guaranteed single legal move: White Kh1, Black Kh3, Black rook on b1 -> "8/8/8/8/8/7k/8/1r5K w - - 0 1" (no).
    // Cleanest: White has 1 pawn + trapped king: "4k3/8/8/8/8/p7/P7/1b1K4 w - - 0 1" — nope.
    // In check with single capture/escape: "4k3/8/8/8/8/6n1/5PPP/6KR w - - 0 1" — wait.
    // Classic: "k7/2K5/1R6/8/8/8/8/8 b - - 0 1" -> Ka7 is illegal (Rb6), Kb8 is illegal (Kc7) — stalemate.
    // Just add a rook on d8? No, pawn on h5!
    // "k7/2K5/8/8/8/8/8/1R6 b - - 0 1": Black Ka8, White Kc7, White Rb1.
    // b8 & b7 controlled by Kc7 and Rb1. a7 is the ONLY legal move!
    let pos = Position::from_fen("k7/2K5/8/8/8/8/8/1R6 b - - 0 1").unwrap();
    let net = nnue::embedded();
    let tt = Arc::new(TranspositionTable::new(16));
    let pool = SearchPool::new(1);
    let limits = SearchLimits {
        btime_ms: Some(60_000),
        binc_ms: 0,
        move_overhead_ms: 25,
        ..Default::default()
    };
    let h = pos.hash;
    let start = Instant::now();
    let res = pool.search_blocking(
        &pos,
        &[h],
        tt,
        Some(net),
        limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    let elapsed_ms = start.elapsed().as_millis();
    assert_eq!(res.best_move.map(|m| m.to_uci()), Some("a8a7".to_string()));
    assert_eq!(res.depth, 1);
    assert!(elapsed_ms < 50, "forced move took too long: {elapsed_ms} ms");
}

#[test]
fn persistent_search_pool_reuse_stop_and_resize() {
    attacks::init();
    let net = nnue::embedded();
    let tt = Arc::new(TranspositionTable::new(16));
    let mut pool = SearchPool::new(2);
    let pos = Position::startpos();
    let h = pos.hash;

    // Repeated searches reuse the same pool cleanly.
    for _ in 0..3 {
        let limits = SearchLimits {
            max_depth: 7,
            depth_explicit: true,
            ..Default::default()
        };
        let res = pool.search_blocking(
            &pos,
            &[h],
            Arc::clone(&tt),
            Some(Arc::clone(&net)),
            limits,
            Arc::new(AtomicBool::new(false)),
            false,
        );
        assert_eq!(res.depth, 7);
        assert!(res.best_move.is_some());
    }

    // Async infinite search + stop_and_wait finishes promptly.
    let stop = Arc::new(AtomicBool::new(false));
    let inf_limits = SearchLimits {
        infinite: true,
        ..Default::default()
    };
    pool.start_async(
        &pos,
        &[h],
        Arc::clone(&tt),
        Some(Arc::clone(&net)),
        inf_limits,
        Arc::clone(&stop),
    );
    thread::sleep(Duration::from_millis(80));
    let t0 = Instant::now();
    pool.stop_and_wait();
    assert!(t0.elapsed() < Duration::from_millis(200));

    // Resize pool from 2 -> 4 threads and search again.
    pool.resize(4);
    assert_eq!(pool.num_threads(), 4);
    let limits4 = SearchLimits {
        max_depth: 7,
        depth_explicit: true,
        ..Default::default()
    };
    let res4 = pool.search_blocking(
        &pos,
        &[h],
        Arc::clone(&tt),
        Some(Arc::clone(&net)),
        limits4,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res4.depth, 7);
    assert!(res4.best_move.is_some());
}

#[test]
fn uci_move_overhead_and_rapid_low_time_bullet_moves() {
    let bin = env!("CARGO_BIN_EXE_tyagas");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn tyagas");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut read_until = |needle: &str| -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).expect("read stdout");
            assert!(n > 0, "unexpected EOF waiting for '{needle}'");
            let trimmed = line.trim().to_string();
            let done = trimmed.starts_with(needle);
            lines.push(trimmed);
            if done {
                return lines;
            }
        }
    };

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    let uci_out = read_until("uciok");
    assert!(uci_out
        .iter()
        .any(|l| l == "option name Move Overhead type spin default 25 min 0 max 1000"));

    writeln!(stdin, "setoption name Threads value 4").unwrap();
    writeln!(stdin, "setoption name Move Overhead value 25").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until("readyok");

    // Simulate 10 rapid consecutive low-time sudden-death moves (500ms remaining, inc=0).
    let mut pos = Position::startpos();
    let mut moves_played: Vec<String> = Vec::new();

    for _ in 0..10 {
        if moves_played.is_empty() {
            writeln!(stdin, "position startpos").unwrap();
        } else {
            writeln!(stdin, "position startpos moves {}", moves_played.join(" ")).unwrap();
        }
        writeln!(stdin, "go wtime 500 btime 500 winc 0 binc 0").unwrap();
        stdin.flush().unwrap();

        let t0 = Instant::now();
        let out = read_until("bestmove ");
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(200),
            "low-time bullet move took too long: {elapsed:?}"
        );

        let best_line = out.last().unwrap();
        let best_uci = best_line.strip_prefix("bestmove ").unwrap().trim();
        let parsed = parse_uci_move(&pos, best_uci)
            .unwrap_or_else(|| panic!("engine returned illegal move '{best_uci}'"));
        pos.make_move(parsed);
        moves_played.push(best_uci.to_string());
    }

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().expect("wait exit");
    assert!(status.success());
}
