use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use tyagas::attacks;
use tyagas::movegen::generate_legal_moves;
use tyagas::nnue::{
    feature_index, output_bucket, Accumulator, AccumulatorPair, AccumulatorStack, Network,
    HIDDEN_SIZE, INPUT_SIZE, OUTPUT_BUCKETS, PADDED_NETWORK_BYTES, QA, RAW_NETWORK_BYTES,
};
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::search::{self, SearchLimits, MATE_VALUE};
use tyagas::tt::TranspositionTable;
use tyagas::types::{Color, MoveList, PieceType, Square};

fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn synthetic_network(seed: u64, weight_range: i32) -> Box<Network> {
    let mut s = seed;
    let mut net = Network::zeroed();
    let span = (weight_range * 2 + 1) as u64;

    for feat in 0..INPUT_SIZE {
        for h in 0..HIDDEN_SIZE {
            let v = (next_rand(&mut s) % span) as i32 - weight_range;
            net.feature_weights[feat].vals[h] = v as i16;
        }
    }
    for h in 0..HIDDEN_SIZE {
        let v = (next_rand(&mut s) % 121) as i32 - 60;
        net.feature_bias.vals[h] = v as i16;
    }
    for b in 0..OUTPUT_BUCKETS {
        for h in 0..(2 * HIDDEN_SIZE) {
            let v = (next_rand(&mut s) % 257) as i32 - 128;
            net.output_weights[b][h] = v as i16;
        }
        net.output_bias[b] = (17 + b as i16) * (if b % 2 == 0 { 1 } else { -1 });
    }
    net
}

#[test]
fn network_sizes_and_serialization_round_trip() {
    assert_eq!(RAW_NETWORK_BYTES, 803_856);
    assert_eq!(PADDED_NETWORK_BYTES, 803_904);

    assert_eq!(output_bucket(2), 0);
    assert_eq!(output_bucket(5), 0);
    assert_eq!(output_bucket(6), 1);
    assert_eq!(output_bucket(17), 3);
    assert_eq!(output_bucket(30), 7);
    assert_eq!(output_bucket(32), 7);

    let net = synthetic_network(0x1234_5678, 80);
    let raw = net.to_bytes();
    assert_eq!(raw.len(), RAW_NETWORK_BYTES);

    let loaded_raw = Network::from_bytes(&raw).expect("raw bytes should load");
    assert_eq!(loaded_raw.to_bytes(), raw);

    let mut padded = raw.clone();
    padded.resize(PADDED_NETWORK_BYTES, 0);
    let loaded_padded = Network::from_bytes(&padded).expect("padded bytes should load");
    assert_eq!(loaded_padded.to_bytes(), raw);

    assert!(Network::from_bytes(&raw[..100]).is_err());
    assert!(Network::from_bytes(&[0u8; RAW_NETWORK_BYTES + 2]).is_err());
}

#[test]
fn feature_index_symmetry_and_mirror_eval() {
    // White pawn on e2 from White's perspective == Black pawn on e7 from Black's perspective.
    assert_eq!(
        feature_index(Color::White, Color::White, PieceType::Pawn, Square::E2),
        feature_index(Color::Black, Color::Black, PieceType::Pawn, Square::E7)
    );
    // Enemy knight on f6 from White's perspective == enemy knight on f3 from Black's perspective.
    assert_eq!(
        feature_index(Color::White, Color::Black, PieceType::Knight, Square::F6),
        feature_index(Color::Black, Color::White, PieceType::Knight, Square::F3)
    );

    let net = synthetic_network(0xABCD_0001, 60);
    let w_pos =
        Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
            .unwrap();
    let b_pos =
        Position::from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3")
            .unwrap();

    assert_eq!(net.evaluate_position(&w_pos), net.evaluate_position(&b_pos));
}

#[test]
fn avx2_matches_scalar_for_eval_and_fused_kernels() {
    let net = synthetic_network(0xCAFE_BABE, 200);
    let mut s = 0x55AA_1234_9999u64;

    let mut prev = Accumulator::default();
    for v in &mut prev.vals {
        *v = (next_rand(&mut s) % 800) as i16 - 250;
    }

    let mut dst_scalar = Accumulator::default();
    Accumulator::sub1_add1_scalar(&prev, &mut dst_scalar, 12, 345, &net);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            let mut dst_avx2 = Accumulator::default();
            Accumulator::sub1_add1_avx2(&prev, &mut dst_avx2, 12, 345, &net);
            assert_eq!(dst_scalar, dst_avx2);

            let mut d21_s = Accumulator::default();
            let mut d21_a = Accumulator::default();
            Accumulator::sub2_add1_scalar(&prev, &mut d21_s, 17, 412, 700, &net);
            Accumulator::sub2_add1_avx2(&prev, &mut d21_a, 17, 412, 700, &net);
            assert_eq!(d21_s, d21_a);

            let mut d22_s = Accumulator::default();
            let mut d22_a = Accumulator::default();
            Accumulator::sub2_add2_scalar(&prev, &mut d22_s, 4, 60, 399, 767, &net);
            Accumulator::sub2_add2_avx2(&prev, &mut d22_a, 4, 60, 399, 767, &net);
            assert_eq!(d22_s, d22_a);
        }
    }

    // Include extreme i16 weights to verify zero overflow in AVX2 i64 accumulation.
    let mut extreme_net = synthetic_network(0xFACE_0002, 50);
    for b in 0..OUTPUT_BUCKETS {
        for h in 0..(2 * HIDDEN_SIZE) {
            extreme_net.output_weights[b][h] = if h % 2 == 0 { i16::MAX } else { i16::MIN };
        }
    }
    let mut extreme_acc = AccumulatorPair::default();
    for i in 0..HIDDEN_SIZE {
        extreme_acc.white.vals[i] = if i % 3 == 0 { QA } else { -50 };
        extreme_acc.black.vals[i] = if i % 2 == 0 { QA + 100 } else { 127 };
    }

    let test_pair = AccumulatorPair {
        white: prev,
        black: dst_scalar,
    };
    for side in [Color::White, Color::Black] {
        for bucket in 0..OUTPUT_BUCKETS {
            let s_eval = net.evaluate_scalar(&test_pair, side, bucket);
            let d_eval = net.evaluate(&test_pair, side, bucket);
            assert_eq!(s_eval, d_eval);

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                assert_eq!(
                    extreme_net.evaluate_scalar(&extreme_acc, side, bucket),
                    extreme_net.evaluate_avx2(&extreme_acc, side, bucket)
                );
            }
        }
    }
}

fn verify_incremental_tree(
    pos: &mut Position,
    acc: &mut AccumulatorStack,
    net: &Network,
    depth: u32,
) {
    let expected = AccumulatorPair::from_position(pos, net);
    assert_eq!(
        *acc.current(),
        expected,
        "incremental accumulator diverged at FEN: {}",
        pos.to_fen()
    );
    assert_eq!(
        net.evaluate(
            acc.current(),
            pos.side_to_move,
            output_bucket(pos.all_occupancy.count())
        ),
        net.evaluate_position(pos)
    );

    if depth == 0 {
        return;
    }

    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);
    for &m in moves.as_slice() {
        acc.push_move(pos, m, net);
        let undo = pos.make_move(m);
        verify_incremental_tree(pos, acc, net, depth - 1);
        pos.unmake_move(m, undo);
        acc.pop();
    }
}

#[test]
fn incremental_accumulator_matches_full_refresh_across_all_move_types() {
    attacks::init();
    let net = synthetic_network(0x7788_99AA, 90);
    let cases = [
        (STARTPOS_FEN, 2),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            2,
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            2,
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            2,
        ),
    ];

    for (fen, depth) in cases {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut acc = AccumulatorStack::new(&pos, &net, 16);
        verify_incremental_tree(&mut pos, &mut acc, &net, depth);
    }
}

#[test]
fn nnue_search_and_uci_evalfile_flow() {
    attacks::init();
    let net = synthetic_network(0xBEEF_4242, 40);

    // Search with NNUE enabled finds mate in 1 cleanly.
    let mut mate_pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let tt = TranspositionTable::new(16);
    let limits = SearchLimits {
        max_depth: 3,
        depth_explicit: true,
        ..Default::default()
    };
    let h = mate_pos.hash;
    let res = search::search(
        &mut mate_pos,
        &[h],
        &tt,
        Some(&net),
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.best_move.map(|m| m.to_uci()), Some("e1e8".to_string()));
    assert_eq!(res.score, MATE_VALUE - 1);

    // Write temporary NNUE file and verify UCI EvalFile load, error handling, and fallback.
    let tmp_path = env::temp_dir().join(format!("chessbot_test_nnue_{}.bin", std::process::id()));
    fs::write(&tmp_path, net.to_bytes()).expect("write temp nnue file");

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
    assert!(uci_out.iter().any(|l| l.starts_with("id name tyagas 7.0")));
    assert!(uci_out
        .iter()
        .any(|l| l == "option name EvalFile type string default <embedded>"));

    // Load valid NNUE file
    writeln!(stdin, "setoption name EvalFile value {}", tmp_path.display()).unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    let load_out = read_until("readyok");
    assert!(load_out
        .iter()
        .any(|l| l.starts_with("info string Loaded NNUE network")));

    // Search with NNUE active
    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go depth 5").unwrap();
    stdin.flush().unwrap();
    let nnue_search = read_until("bestmove ");
    assert!(nnue_search.iter().any(|l| l.starts_with("info depth 5 ")));

    // Missing file reports error cleanly without crashing
    writeln!(
        stdin,
        "setoption name EvalFile value /nonexistent/path/missing.bin"
    )
    .unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    let err_out = read_until("readyok");
    assert!(err_out
        .iter()
        .any(|l| l.starts_with("info string Failed to load NNUE")));

    // Clear EvalFile to fall back to classical PeSTO
    writeln!(stdin, "setoption name EvalFile value none").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    let clear_out = read_until("readyok");
    assert!(clear_out
        .iter()
        .any(|l| l.contains("classical PeSTO evaluation")));

    writeln!(stdin, "go depth 5").unwrap();
    stdin.flush().unwrap();
    let pesto_search = read_until("bestmove ");
    assert!(pesto_search.iter().any(|l| l.starts_with("info depth 5 ")));

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().expect("wait exit");
    assert!(status.success());

    let _ = fs::remove_file(&tmp_path);
}
