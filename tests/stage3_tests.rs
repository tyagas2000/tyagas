use std::io::{BufRead, BufReader, Write};
use std::mem;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use tyagas::attacks;
use tyagas::position::Position;
use tyagas::search::{self, SearchLimits, MATE_VALUE};
use tyagas::tt::{score_from_tt, score_to_tt, Bound, TTEntry, TranspositionTable};
use tyagas::types::{Move, Square};

#[test]
fn magic_bitboard_init_is_fast() {
    let start = Instant::now();
    attacks::init();
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(ms < 50.0, "expected fast precomputed init (<50ms), got {ms:.2}ms");
}

#[test]
fn tt_entry_size_and_operations() {
    assert_eq!(mem::size_of::<TTEntry>(), 16);

    let mut tt = TranspositionTable::new(1);
    assert!(tt.len().is_power_of_two());
    assert_eq!(tt.hashfull(), 0);

    let key = 0xDEAD_BEEF_CAFE_BABEu64;
    let mv = Move::new(Square::E2, Square::E4, Move::DOUBLE_PAWN_PUSH);

    tt.new_search();
    tt.store(key, mv, 123, 5, Bound::Exact, 2);
    let entry = tt.probe(key).expect("entry should be found");
    assert_eq!(entry.best_move(), mv);
    assert_eq!(score_from_tt(entry.score, 2), 123);
    assert_eq!(entry.depth, 5);
    assert_eq!(entry.bound(), Bound::Exact);

    // Lower-depth bound on same age should not overwrite deeper Exact entry
    let mv2 = Move::new(Square::D2, Square::D4, Move::DOUBLE_PAWN_PUSH);
    tt.store(key, mv2, 50, 3, Bound::Lower, 2);
    let entry2 = tt.probe(key).expect("entry should remain");
    assert_eq!(entry2.best_move(), mv);
    assert_eq!(entry2.depth, 5);
    assert_eq!(entry2.bound(), Bound::Exact);

    // Clear resets table
    tt.clear();
    assert!(tt.probe(key).is_none());
    assert_eq!(tt.hashfull(), 0);

    // Resize changes capacity cleanly
    let old_len = tt.len();
    tt.resize(2);
    assert!(tt.len() >= old_len * 2);
    assert!(tt.len().is_power_of_two());
}

#[test]
fn tt_mate_score_ply_adjustment_round_trip() {
    for ply in 0..10 {
        let win_mate = MATE_VALUE - (ply as i32 + 5);
        let stored_win = score_to_tt(win_mate, ply);
        assert_eq!(score_from_tt(stored_win, ply), win_mate);
        // Retrieved at a shallower ply should report a shorter mate distance (higher score)
        assert_eq!(score_from_tt(stored_win, 0), win_mate + ply as i32);

        let lose_mate = -MATE_VALUE + (ply as i32 + 4);
        let stored_lose = score_to_tt(lose_mate, ply);
        assert_eq!(score_from_tt(stored_lose, ply), lose_mate);
        assert_eq!(score_from_tt(stored_lose, 0), lose_mate - ply as i32);

        // Normal centipawn scores stay unchanged across plies
        let cp = -142;
        assert_eq!(score_from_tt(score_to_tt(cp, ply), ply + 3), cp);
    }
}

#[test]
fn null_move_preserves_state_and_hash() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq d6 0 2",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ];

    for fen in fens {
        let mut pos = Position::from_fen(fen).unwrap();
        let orig_fen = pos.to_fen();
        let orig_hash = pos.hash;
        let orig_side = pos.side_to_move;
        let orig_ep = pos.ep_square;

        let undo = pos.make_null_move();
        assert_eq!(pos.side_to_move, orig_side.flip());
        assert_eq!(pos.ep_square, None);
        assert_ne!(pos.hash, orig_hash);
        pos.validate_state().expect("valid state after null move");

        pos.unmake_null_move(undo);
        assert_eq!(pos.side_to_move, orig_side);
        assert_eq!(pos.ep_square, orig_ep);
        assert_eq!(pos.hash, orig_hash);
        assert_eq!(pos.to_fen(), orig_fen);
        pos.validate_state().expect("valid state after unmake null");
    }
}

#[test]
fn search_finds_smothered_mate_in_3() {
    attacks::init();
    // 1. Nh6+ Kh8 2. Qg8+ Rxg8 3. Nf7#
    let mut pos = Position::from_fen("5rk1/5Npp/8/3Q4/8/8/6PP/6K1 w - - 0 1").unwrap();
    let tt = TranspositionTable::new(16);
    let limits = SearchLimits {
        max_depth: 6,
        depth_explicit: true,
        ..Default::default()
    };
    let h = pos.hash;
    let res = search::search(
        &mut pos,
        &[h],
        &tt,
        None,
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.best_move.map(|m| m.to_uci()), Some("f7h6".to_string()));
    assert_eq!(res.score, MATE_VALUE - 5);
}

#[test]
fn search_pawn_endgame_no_false_nmp() {
    attacks::init();
    // Classic winning king-and-pawn zugzwang position: White must NOT lose tempo falsely.
    // White Kc6, Pc5? Better: 8/8/1p6/kP6/8/K7/8/8 w - - 0 1 (draw) vs winning opposition:
    // 8/8/8/8/4k3/8/4P3/4K3 b - - 0 1 (Black to move, draw/winning check).
    // Simple exact check: White to move with opposition winning pawn endgame:
    // 4k3/8/4K3/4P3/8/8/8/8 w - - 0 1 -> winning (e5e6 is stalemate? Wait: Kf6 or Kd6 wins!).
    // 4k3/8/4K3/4P3/8/8/8/8 b - - 0 1 -> 1... Kf8 2. Kd7!
    let mut pos = Position::from_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1").unwrap();
    let tt = TranspositionTable::new(16);
    let limits = SearchLimits {
        max_depth: 8,
        depth_explicit: true,
        ..Default::default()
    };
    let h = pos.hash;
    let res = search::search(
        &mut pos,
        &[h],
        &tt,
        None,
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert!(res.best_move.is_some());
    assert!(res.score > 100, "expected strong advantage, got {}", res.score);
    assert_ne!(res.best_move.map(|m| m.to_uci()), Some("e5e6".to_string()));
}

#[test]
fn search_startpos_depth_8() {
    attacks::init();
    let mut pos = Position::startpos();
    let tt = TranspositionTable::new(32);
    let limits = SearchLimits {
        max_depth: 8,
        depth_explicit: true,
        ..Default::default()
    };
    let h = pos.hash;
    let res = search::search(
        &mut pos,
        &[h],
        &tt,
        None,
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.depth, 8);
    assert!(res.best_move.is_some());
    assert!(!res.pv.is_empty());
    assert!(res.score.abs() < 150, "unexpected startpos score {}", res.score);
}

#[test]
fn uci_hash_option_and_smothered_mate() {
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
    assert!(uci_out.iter().any(|l| l.starts_with("id name tyagas 7.0")));
    assert!(uci_out
        .iter()
        .any(|l| l == "option name Hash type spin default 64 min 1 max 4096"));

    writeln!(stdin, "setoption name Hash value 32").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until("readyok");

    writeln!(stdin, "position fen 5rk1/5Npp/8/3Q4/8/8/6PP/6K1 w - - 0 1").unwrap();
    writeln!(stdin, "go depth 6").unwrap();
    stdin.flush().unwrap();
    let mate_out = read_until("bestmove ");
    assert!(mate_out.iter().any(|l| l.contains("hashfull ")));
    assert!(mate_out.iter().any(|l| l.contains("score mate 3")));
    assert_eq!(mate_out.last().unwrap(), "bestmove f7h6");

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().expect("wait for tyagas exit");
    assert!(status.success());
}
