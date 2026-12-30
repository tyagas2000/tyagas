use std::time::Instant;

use crate::attacks;
use crate::movegen::generate_legal_moves;
use crate::position::{Position, STARTPOS_FEN};
use crate::types::MoveList;

pub struct PerftCase {
    pub name: &'static str,
    pub fen: &'static str,
    pub depth: u32,
    pub expected: u64,
}

pub const STANDARD_CASES: [PerftCase; 5] = [
    PerftCase {
        name: "Startpos",
        fen: STARTPOS_FEN,
        depth: 6,
        expected: 119_060_324,
    },
    PerftCase {
        name: "Kiwipete",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        depth: 5,
        expected: 193_690_690,
    },
    PerftCase {
        name: "Position 3",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        depth: 6,
        expected: 11_030_083,
    },
    PerftCase {
        name: "Position 4",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        depth: 5,
        expected: 15_833_292,
    },
    PerftCase {
        name: "Position 5",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        depth: 5,
        expected: 89_941_194,
    },
];

/// Fast perft using bulk counting at depth 1.
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }

    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);

    if depth == 1 {
        return moves.len() as u64;
    }

    let mut nodes = 0u64;
    for &m in moves.as_slice() {
        let undo = pos.make_move(m);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(m, undo);
    }
    nodes
}

/// Checked perft that verifies board state, occupancy, mailbox, and incremental Zobrist hash
/// at every node and verifies exact restoration after every `unmake_move`.
pub fn perft_checked(pos: &mut Position, depth: u32) -> u64 {
    pos.validate_state().expect("position invariant violated");

    if depth == 0 {
        return 1;
    }

    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);

    let snapshot = pos.clone();
    let mut nodes = 0u64;

    for &m in moves.as_slice() {
        let undo = pos.make_move(m);
        nodes += perft_checked(pos, depth - 1);
        pos.unmake_move(m, undo);

        debug_assert_eq!(pos.hash, snapshot.hash, "hash not restored after {m}");
        assert_eq!(pos.hash, snapshot.hash, "hash not restored after {m}");
        assert_eq!(
            pos.all_occupancy, snapshot.all_occupancy,
            "occupancy not restored after {m}"
        );
        assert_eq!(pos.mailbox, snapshot.mailbox, "mailbox not restored after {m}");
        assert_eq!(
            pos.castling, snapshot.castling,
            "castling not restored after {m}"
        );
        assert_eq!(
            pos.ep_square, snapshot.ep_square,
            "ep_square not restored after {m}"
        );
        assert_eq!(
            pos.side_to_move, snapshot.side_to_move,
            "side_to_move not restored after {m}"
        );
        assert_eq!(
            pos.halfmove_clock, snapshot.halfmove_clock,
            "halfmove_clock not restored after {m}"
        );
        assert_eq!(
            pos.fullmove_number, snapshot.fullmove_number,
            "fullmove_number not restored after {m}"
        );
    }
    nodes
}

/// Prints per-move node counts for debugging or inspection.
pub fn perft_divide(pos: &mut Position, depth: u32) -> u64 {
    attacks::init();
    let start = Instant::now();

    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);

    let mut total = 0u64;
    for &m in moves.as_slice() {
        let count = if depth <= 1 {
            1
        } else {
            let undo = pos.make_move(m);
            let sub = perft(pos, depth - 1);
            pos.unmake_move(m, undo);
            sub
        };
        println!("{}: {}", m.to_uci(), count);
        total += count;
    }

    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let nps = if secs > 0.0 {
        (total as f64) / secs
    } else {
        0.0
    };
    println!(
        "\nNodes searched: {} | Time: {:.2} ms | NPS: {:.2} MN/s",
        total,
        secs * 1000.0,
        nps / 1_000_000.0
    );
    total
}

/// Runs all 5 standard Perft verification cases and prints a summary table.
pub fn run_perft_suite() -> bool {
    let init_start = Instant::now();
    attacks::init();
    let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
    println!("Magic Bitboard initialization completed in {:.2} ms\n", init_ms);

    println!(
        "{:<12} {:>5} {:>14} {:>14} {:>7} {:>10} {:>11}",
        "Position", "Depth", "Expected", "Actual", "Status", "Time (ms)", "MN/s"
    );
    println!("{}", "-".repeat(79));

    let mut total_nodes = 0u64;
    let suite_start = Instant::now();
    let mut all_passed = true;

    for case in &STANDARD_CASES {
        let mut pos = Position::from_fen(case.fen).expect("valid standard perft FEN");
        let t0 = Instant::now();
        let actual = perft(&mut pos, case.depth);
        let secs = t0.elapsed().as_secs_f64();
        let m_nps = if secs > 0.0 {
            (actual as f64) / secs / 1_000_000.0
        } else {
            0.0
        };

        let passed = actual == case.expected;
        if !passed {
            all_passed = false;
        }
        let status = if passed { "PASS" } else { "FAIL" };

        println!(
            "{:<12} {:>5} {:>14} {:>14} {:>7} {:>10.2} {:>11.2}",
            case.name,
            case.depth,
            case.expected,
            actual,
            status,
            secs * 1000.0,
            m_nps
        );

        total_nodes += actual;
    }

    let total_secs = suite_start.elapsed().as_secs_f64();
    let avg_mnps = if total_secs > 0.0 {
        (total_nodes as f64) / total_secs / 1_000_000.0
    } else {
        0.0
    };
    println!("{}", "-".repeat(79));
    println!(
        "Total nodes: {} | Total time: {:.2} ms | Average speed: {:.2} MN/s | Result: {}",
        total_nodes,
        total_secs * 1000.0,
        avg_mnps,
        if all_passed { "ALL PASS" } else { "FAILED" }
    );

    all_passed
}
