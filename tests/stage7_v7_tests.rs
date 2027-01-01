use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use tyagas::attacks;
use tyagas::eval::PlayStyle;
use tyagas::movegen::generate_legal_moves;
use tyagas::nnue;
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::search::{self, SearchLimits, MATE_VALUE};
use tyagas::tt::TranspositionTable;
use tyagas::types::MoveList;

fn verify_pawn_key_tree(pos: &mut Position, depth: u32) {
    assert_eq!(
        pos.pawn_key,
        pos.compute_pawn_key(),
        "pawn_key mismatch at FEN {}",
        pos.to_fen()
    );
    if depth == 0 {
        return;
    }
    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);
    for &m in moves.as_slice() {
        let undo = pos.make_move(m);
        pos.validate_state().expect("valid state after make_move");
        verify_pawn_key_tree(pos, depth - 1);
        pos.unmake_move(m, undo);
        pos.validate_state().expect("valid state after unmake_move");
    }
}

#[test]
fn incremental_pawn_key_matches_recomputed_across_all_move_types() {
    attacks::init();
    let cases = [
        (STARTPOS_FEN, 2),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            2,
        ),
        // En passant captures & pinned pawn
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
        // Promotions & castling
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            2,
        ),
        // En passant available immediately
        (
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
            2,
        ),
    ];

    for (fen, depth) in cases {
        let mut pos = Position::from_fen(fen).expect("valid FEN");
        verify_pawn_key_tree(&mut pos, depth);

        let before = pos.pawn_key;
        let null_undo = pos.make_null_move();
        assert_eq!(pos.pawn_key, before, "null move must preserve pawn_key");
        pos.unmake_null_move(null_undo);
        assert_eq!(pos.pawn_key, before);
    }
}

#[test]
fn v7_search_startpos_kiwipete_depth_10_and_mate_in_3() {
    attacks::init();
    let net = nnue::embedded();
    let tt = TranspositionTable::new(32);

    // Startpos depth 10
    let mut sp = Position::startpos();
    let sp_limits = SearchLimits {
        max_depth: 10,
        depth_explicit: true,
        ..Default::default()
    };
    let h = sp.hash;
    let res = search::search(
        &mut sp,
        &[h],
        &tt,
        Some(&net),
        &sp_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.depth, 10);
    assert!(res.best_move.is_some());
    assert!(!res.pv.is_empty());
    assert!(res.score.abs() < 200, "unexpected startpos score {}", res.score);

    // Kiwipete depth 10 (tests singular extensions, probcut, cont history, pawn corr)
    tt.clear();
    let mut kp =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    let hkp = kp.hash;
    let rkp = search::search(
        &mut kp,
        &[hkp],
        &tt,
        Some(&net),
        &sp_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(rkp.depth, 10);
    assert!(rkp.best_move.is_some());
    assert!(!rkp.pv.is_empty());

    // Smothered mate in 3
    tt.clear();
    let mut mate_pos = Position::from_fen("5rk1/5Npp/8/3Q4/8/8/6PP/6K1 w - - 0 1").unwrap();
    let mate_limits = SearchLimits {
        max_depth: 8,
        depth_explicit: true,
        ..Default::default()
    };
    let hm = mate_pos.hash;
    let rm = search::search(
        &mut mate_pos,
        &[hm],
        &tt,
        Some(&net),
        &mate_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(rm.best_move.map(|m| m.to_uci()), Some("f7h6".to_string()));
    assert_eq!(rm.score, MATE_VALUE - 5);
}

#[test]
fn v7_preserves_multipv_limit_strength_playstyle_and_lazy_smp() {
    attacks::init();
    let net = nnue::embedded();
    let tt = TranspositionTable::new(32);

    // MultiPV = 3
    let mut pos = Position::startpos();
    let h = pos.hash;
    let mpv_limits = SearchLimits {
        max_depth: 7,
        depth_explicit: true,
        multi_pv: 3,
        ..Default::default()
    };
    let mpv_res = search::search(
        &mut pos,
        &[h],
        &tt,
        Some(&net),
        &mpv_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(mpv_res.multi_pvs.len(), 3);
    assert!(mpv_res.multi_pvs[0].score >= mpv_res.multi_pvs[1].score);
    assert!(mpv_res.multi_pvs[1].score >= mpv_res.multi_pvs[2].score);

    // UCI_LimitStrength 1200 vs 2600
    tt.clear();
    let low_limits = SearchLimits {
        max_depth: 20,
        limit_strength: true,
        uci_elo: 1200,
        ..Default::default()
    };
    let low_res = search::search(
        &mut pos,
        &[h],
        &tt,
        Some(&net),
        &low_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert!(low_res.best_move.is_some());

    tt.clear();
    let high_limits = SearchLimits {
        max_depth: 20,
        limit_strength: true,
        uci_elo: 2600,
        ..Default::default()
    };
    let high_res = search::search(
        &mut pos,
        &[h],
        &tt,
        Some(&net),
        &high_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert!(high_res.best_move.is_some());
    assert!(
        high_res.nodes > low_res.nodes,
        "expected Elo 2600 ({}) to search more nodes than Elo 1200 ({})",
        high_res.nodes,
        low_res.nodes
    );

    // All 4 PlayStyles
    for style in [
        PlayStyle::Balanced,
        PlayStyle::Aggressive,
        PlayStyle::Solid,
        PlayStyle::Tactical,
    ] {
        tt.clear();
        let limits = SearchLimits {
            max_depth: 7,
            depth_explicit: true,
            play_style: style,
            ..Default::default()
        };
        let r = search::search(
            &mut pos,
            &[h],
            &tt,
            Some(&net),
            &limits,
            Arc::new(AtomicBool::new(false)),
            false,
        );
        assert!(r.best_move.is_some(), "PlayStyle {style:?} failed");
    }

    // Lazy SMP 4 threads + external stop
    tt.clear();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_trigger = Arc::clone(&stop);
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        stop_trigger.store(true, Ordering::SeqCst);
    });
    let smp_limits = SearchLimits {
        infinite: true,
        threads: 4,
        ..Default::default()
    };
    let smp_res = search::search(&mut pos, &[h], &tt, Some(&net), &smp_limits, stop, false);
    stopper.join().unwrap();
    assert!(smp_res.best_move.is_some());
    assert!(smp_res.nodes > 0);
}

#[test]
fn uci_reports_v7_dev_and_handles_go_depth() {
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
    assert!(uci_out.iter().any(|l| l == "id name tyagas 8.0"));

    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until("readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go depth 9").unwrap();
    stdin.flush().unwrap();
    let go_out = read_until("bestmove");
    assert!(go_out.last().unwrap().starts_with("bestmove "));

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
}
