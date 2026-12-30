use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use tyagas::attacks;
use tyagas::eval;
use tyagas::movegen::{generate_legal_moves, generate_noisy_moves, parse_uci_move};
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::search::{self, SearchLimits, MATE_THRESHOLD, MATE_VALUE};
use tyagas::tt::TranspositionTable;
use tyagas::types::MoveList;

#[test]
fn eval_startpos_is_zero() {
    let pos = Position::startpos();
    assert_eq!(eval::evaluate(&pos), 0);
}

#[test]
fn eval_mirror_symmetry() {
    let cases = [
        (
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3",
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 b - - 0 10",
        ),
    ];

    for (w_fen, b_fen) in cases {
        let w_pos = Position::from_fen(w_fen).unwrap();
        let b_pos = Position::from_fen(b_fen).unwrap();
        assert_eq!(
            eval::evaluate(&w_pos),
            eval::evaluate(&b_pos),
            "mirror symmetry mismatch: {w_fen} vs {b_fen}"
        );
    }
}

#[test]
fn eval_material_and_tapered_king_placement() {
    let white_up_queen = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let black_up_queen = Position::from_fen("3qk3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert!(eval::evaluate(&white_up_queen) > 800);
    assert!(eval::evaluate(&black_up_queen) < -800);

    // Middlegame: castled king on g1 is better than exposed king on e4
    let mg_castled =
        Position::from_fen("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8")
            .unwrap();
    let mg_center =
        Position::from_fen("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1PK2/2NP1N2/PPP2PPP/R1BQ3R w - - 0 8")
            .unwrap();
    assert!(eval::evaluate(&mg_castled) > eval::evaluate(&mg_center));

    // Endgame: centralized king on e4 is better than tucked king on g1
    let eg_castled = Position::from_fen("4k3/8/8/8/8/8/8/6K1 w - - 0 1").unwrap();
    let eg_center = Position::from_fen("4k3/8/8/8/4K3/8/8/8 w - - 0 1").unwrap();
    assert!(eval::evaluate(&eg_center) > eval::evaluate(&eg_castled));
}

#[test]
fn eval_insufficient_material_cases() {
    assert!(eval::is_insufficient_material(
        &Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap()
    ));
    assert!(eval::is_insufficient_material(
        &Position::from_fen("4k3/8/8/8/8/8/8/4KN2 w - - 0 1").unwrap()
    ));
    assert!(eval::is_insufficient_material(
        &Position::from_fen("4k3/8/8/8/8/8/8/4KB2 w - - 0 1").unwrap()
    ));
    // Opposite bishops on same square color (a1 = 0, h8 = 14 -> both dark squares)
    assert!(eval::is_insufficient_material(
        &Position::from_fen("4k2b/8/8/8/8/8/8/B3K3 w - - 0 1").unwrap()
    ));
    // Bishops on opposite colors (a1 = dark, g8 = light) -> not trivially insufficient
    assert!(!eval::is_insufficient_material(
        &Position::from_fen("4k1b1/8/8/8/8/8/8/B3K3 w - - 0 1").unwrap()
    ));
    // Extra pawn -> not insufficient
    assert!(!eval::is_insufficient_material(
        &Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap()
    ));
}

#[test]
fn noisy_moves_exact_subset_of_legal_moves() {
    attacks::init();
    let fens = [
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];

    for fen in fens {
        let pos = Position::from_fen(fen).unwrap();
        let mut all = MoveList::new();
        let mut noisy = MoveList::new();
        generate_legal_moves(&pos, &mut all);
        generate_noisy_moves(&pos, &mut noisy);

        let expected: Vec<_> = all
            .as_slice()
            .iter()
            .copied()
            .filter(|m| m.is_capture() || m.is_promotion())
            .collect();
        let got = noisy.as_slice();

        assert_eq!(
            got.len(),
            expected.len(),
            "noisy move count mismatch for {fen}: got {}, expected {}",
            got.len(),
            expected.len()
        );
        for m in &expected {
            assert!(
                got.contains(m),
                "missing noisy move {} for {fen}",
                m.to_uci()
            );
        }
    }
}

#[test]
fn search_finds_mate_in_1() {
    attacks::init();
    let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let limits = SearchLimits {
        max_depth: 3,
        depth_explicit: true,
        ..Default::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let tt = TranspositionTable::new(16);
    let h = pos.hash;
    let res = search::search(&mut pos, &[h], &tt, None, &limits, stop, false);
    assert_eq!(res.best_move.map(|m| m.to_uci()), Some("e1e8".to_string()));
    assert_eq!(res.score, MATE_VALUE - 1);
}

#[test]
fn search_finds_unique_mate_in_2() {
    attacks::init();
    // 1. Kc7 Ka7 2. Ra1#
    let mut pos = Position::from_fen("k7/8/2K5/8/8/8/8/1R6 w - - 0 1").unwrap();
    let limits = SearchLimits {
        max_depth: 4,
        depth_explicit: true,
        ..Default::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let tt = TranspositionTable::new(16);
    let h = pos.hash;
    let res = search::search(&mut pos, &[h], &tt, None, &limits, stop, false);
    assert_eq!(res.best_move.map(|m| m.to_uci()), Some("c6c7".to_string()));
    assert!(res.score > MATE_THRESHOLD);
    assert_eq!(res.score, MATE_VALUE - 3);
}

#[test]
fn search_quiescence_avoids_poisoned_pawn() {
    attacks::init();
    // Queen on d1 can capture pawn on d5, which is defended by pawn on e6.
    let mut pos = Position::from_fen("4k3/8/4p3/3p4/8/8/8/3Q3K w - - 0 1").unwrap();
    let limits = SearchLimits {
        max_depth: 1,
        depth_explicit: true,
        ..Default::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let tt = TranspositionTable::new(16);
    let h = pos.hash;
    let res = search::search(&mut pos, &[h], &tt, None, &limits, stop, false);
    assert_ne!(res.best_move.map(|m| m.to_uci()), Some("d1d5".to_string()));
}

#[test]
fn search_detects_repetition_draw() {
    attacks::init();
    // White is down a rook against Black, so normal evaluation is strongly negative.
    // Build a real legal history where playing `g2f3` reaches a position already visited
    // 4 plies earlier (even ply distance, within halfmove_clock).
    let mut only_pos = Position::from_fen("k7/p7/P7/8/8/8/6K1/r7 w - - 4 1").unwrap();
    let w1 = parse_uci_move(&only_pos, "g2f3").unwrap();

    let mut target_pos = only_pos.clone();
    target_pos.make_move(w1);
    let target_hash = target_pos.hash;

    // Replay real legal moves: target_pos -> a1b1 -> f3g2 -> b1a1 (which equals only_pos!)
    let mut history = vec![target_hash];
    let mut sim = target_pos.clone();
    for uci in ["a1b1", "f3g2", "b1a1"] {
        let m = parse_uci_move(&sim, uci).unwrap();
        sim.make_move(m);
        history.push(sim.hash);
    }
    assert_eq!(sim.hash, only_pos.hash);

    let limits = SearchLimits {
        max_depth: 1,
        depth_explicit: true,
        ..Default::default()
    };

    let only_hash = only_pos.hash;
    let tt_no_rep = TranspositionTable::new(16);
    let res_no_rep = search::search(
        &mut only_pos,
        &[only_hash],
        &tt_no_rep,
        None,
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert!(res_no_rep.score < -300);

    let tt_rep = TranspositionTable::new(16);
    let res_with_rep = search::search(
        &mut only_pos,
        &history,
        &tt_rep,
        None,
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res_with_rep.score, 0);
    assert_eq!(res_with_rep.best_move, Some(w1));
}

#[test]
fn uci_end_to_end_protocol() {
    let bin = env!("CARGO_BIN_EXE_tyagas");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("failed to spawn tyagas binary");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut read_until = |needle: &str| -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).expect("read stdout");
            assert!(n > 0, "unexpected EOF while waiting for '{needle}'");
            let trimmed = line.trim().to_string();
            let matched = trimmed.starts_with(needle);
            lines.push(trimmed);
            if matched {
                return lines;
            }
        }
    };

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    let uci_out = read_until("uciok");
    assert!(uci_out.iter().any(|l| l.starts_with("id name ")));
    assert!(uci_out.iter().any(|l| l.starts_with("id author ")));

    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until("readyok");

    writeln!(stdin, "ucinewgame").unwrap();
    writeln!(stdin, "position startpos moves e2e4 e7e5").unwrap();
    writeln!(stdin, "go depth 3").unwrap();
    stdin.flush().unwrap();
    let start_out = read_until("bestmove ");
    assert!(start_out.iter().any(|l| l.starts_with("info depth 3 ")));
    assert!(start_out.last().unwrap().len() >= "bestmove a1a2".len());

    writeln!(stdin, "position fen 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    writeln!(stdin, "go depth 3").unwrap();
    stdin.flush().unwrap();
    let mate_out = read_until("bestmove ");
    assert!(mate_out.iter().any(|l| l.contains("score mate 1")));
    assert_eq!(mate_out.last().unwrap(), "bestmove e1e8");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go infinite").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(120));
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();
    let stop_out = read_until("bestmove ");
    assert!(stop_out.last().unwrap().starts_with("bestmove "));

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().expect("wait for tyagas exit");
    assert!(status.success());
}
