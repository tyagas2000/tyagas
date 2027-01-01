use std::io::{BufRead, BufReader, Write};
use std::mem;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use tyagas::attacks;
use tyagas::nnue;
use tyagas::position::Position;
use tyagas::search::{self, SearchLimits, MATE_VALUE};
use tyagas::tt::{AtomicTTEntry, Bound, TTEntry, TranspositionTable};
use tyagas::types::{Move, Square};

#[test]
fn embedded_nnue_loads_and_evaluates_sanely() {
    let net = nnue::embedded();
    let startpos = Position::startpos();
    let start_eval = net.evaluate_position(&startpos);
    assert!(
        start_eval.abs() < 150,
        "unexpected embedded NNUE startpos eval: {start_eval}"
    );

    let up_queen = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let down_queen = Position::from_fen("3qk3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert!(
        net.evaluate_position(&up_queen) > 300,
        "expected strong positive eval when up a queen, got {}",
        net.evaluate_position(&up_queen)
    );
    assert!(
        net.evaluate_position(&down_queen) < -300,
        "expected strong negative eval when down a queen, got {}",
        net.evaluate_position(&down_queen)
    );
}

#[test]
fn lockfree_tt_concurrent_stress() {
    assert_eq!(mem::size_of::<TTEntry>(), 16);
    assert_eq!(mem::size_of::<AtomicTTEntry>(), 16);

    let tt = Arc::new(TranspositionTable::new(4));
    tt.new_search();

    let mut handles = Vec::new();
    for tid in 0..6u64 {
        let tt_clone = Arc::clone(&tt);
        handles.push(thread::spawn(move || {
            let mut key = 0x1234_5678_9ABC_DEF0u64 ^ (tid.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mv = Move::new(Square::E2, Square::E4, Move::DOUBLE_PAWN_PUSH);
            for i in 0..50_000u32 {
                key = key
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bound = match i % 3 {
                    0 => Bound::Exact,
                    1 => Bound::Lower,
                    _ => Bound::Upper,
                };
                tt_clone.store(key, mv, (i % 200) as i32 - 100, (i % 12) + 1, bound, 1);
                if let Some(entry) = tt_clone.probe(key) {
                    assert_eq!(entry.key, key);
                    assert_ne!(entry.bound(), Bound::None);
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("TT stress thread panicked");
    }
    assert!(tt.hashfull() > 0);
}

#[test]
fn lazy_smp_finds_mates_and_searches_startpos() {
    attacks::init();
    let net = nnue::embedded();
    let tt = TranspositionTable::new(32);

    // Mate in 1 with 4 threads
    let mut m1_pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let m1_limits = SearchLimits {
        max_depth: 4,
        depth_explicit: true,
        threads: 4,
        ..Default::default()
    };
    let h1 = m1_pos.hash;
    let r1 = search::search(
        &mut m1_pos,
        &[h1],
        &tt,
        Some(&net),
        &m1_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(r1.best_move.map(|m| m.to_uci()), Some("e1e8".to_string()));
    assert_eq!(r1.score, MATE_VALUE - 1);

    // Smothered Mate in 3 with 4 threads
    tt.clear();
    let mut m3_pos = Position::from_fen("5rk1/5Npp/8/3Q4/8/8/6PP/6K1 w - - 0 1").unwrap();
    let m3_limits = SearchLimits {
        max_depth: 6,
        depth_explicit: true,
        threads: 4,
        ..Default::default()
    };
    let h3 = m3_pos.hash;
    let r3 = search::search(
        &mut m3_pos,
        &[h3],
        &tt,
        Some(&net),
        &m3_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(r3.best_move.map(|m| m.to_uci()), Some("f7h6".to_string()));
    assert_eq!(r3.score, MATE_VALUE - 5);

    // Startpos depth 8 with 4 threads
    tt.clear();
    let mut sp = Position::startpos();
    let sp_limits = SearchLimits {
        max_depth: 8,
        depth_explicit: true,
        threads: 4,
        ..Default::default()
    };
    let hsp = sp.hash;
    let rsp = search::search(
        &mut sp,
        &[hsp],
        &tt,
        Some(&net),
        &sp_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(rsp.depth, 8);
    assert!(rsp.best_move.is_some());
    assert!(rsp.nodes > 0);
}

#[test]
fn uci_threads_stop_and_embedded_nnue_default() {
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
    assert!(uci_out.iter().any(|l| l.starts_with("id name tyagas 8.0")));
    assert!(uci_out
        .iter()
        .any(|l| l == "option name Threads type spin default 1 min 1 max 64"));
    assert!(uci_out
        .iter()
        .any(|l| l == "option name EvalFile type string default <embedded>"));

    writeln!(stdin, "setoption name Threads value 4").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until("readyok");

    writeln!(stdin, "d").unwrap();
    stdin.flush().unwrap();
    let diag = read_until("Side:");
    assert!(diag
        .last()
        .unwrap()
        .contains("Eval: Embedded NNUE | Threads: 4"));

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go depth 7").unwrap();
    stdin.flush().unwrap();
    let d7_out = read_until("bestmove ");
    assert!(d7_out.iter().any(|l| l.starts_with("info depth 7 ")));

    writeln!(stdin, "go infinite").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(120));
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();
    let stop_out = read_until("bestmove ");
    assert!(stop_out.last().unwrap().starts_with("bestmove "));

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().expect("wait exit");
    assert!(status.success());
}
