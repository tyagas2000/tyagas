use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use tyagas::attacks;
use tyagas::movegen::generate_legal_moves;
use tyagas::nnue::{
    feature_index_bucketed, king_bucket_and_mirror, Accumulator, AccumulatorPair,
    AccumulatorStack, Network, HIDDEN_SIZE, INPUT_SIZE, KB_PADDED_NETWORK_BYTES,
    KB_RAW_NETWORK_BYTES, KING_BUCKETS, KING_BUCKET_LAYOUT, OUTPUT_BUCKETS, PADDED_NETWORK_BYTES,
    RAW_NETWORK_BYTES,
};
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::search::{self, SearchLimits};
use tyagas::tt::TranspositionTable;
use tyagas::types::{Color, MoveList, PieceType, Square};

fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn synthetic_kb8_network(seed: u64, out_weight_range: i32) -> Box<Network> {
    let mut s = seed;
    let mut net = Network::zeroed_with_king_buckets(KING_BUCKETS);
    let out_span = (out_weight_range * 2 + 1) as u64;

    for feat in 0..(KING_BUCKETS * INPUT_SIZE) {
        for h in 0..HIDDEN_SIZE {
            let v = (next_rand(&mut s) % 241) as i32 - 120;
            net.feature_weights[feat].vals[h] = v as i16;
        }
    }
    for h in 0..HIDDEN_SIZE {
        let v = (next_rand(&mut s) % 121) as i32 - 60;
        net.feature_bias.vals[h] = v as i16;
    }
    for b in 0..OUTPUT_BUCKETS {
        for h in 0..(2 * HIDDEN_SIZE) {
            let v = (next_rand(&mut s) % out_span) as i32 - out_weight_range;
            net.output_weights[b][h] = v as i16;
        }
        net.output_bias[b] = (19 + b as i16) * (if b % 2 == 0 { 1 } else { -1 });
    }
    net.refresh_fast_flags();
    net
}

fn verify_tree_finny_vs_scalar(
    pos: &mut Position,
    acc_stack: &mut AccumulatorStack,
    net: &Network,
    depth: u32,
) {
    let expected = AccumulatorPair::from_position_scalar(pos, net);
    assert_eq!(
        acc_stack.current(),
        &expected,
        "accumulator/Finny mismatch at FEN {}",
        pos.to_fen()
    );
    if depth == 0 {
        return;
    }
    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);
    for &m in moves.as_slice() {
        acc_stack.push_move(pos, m, net);
        let undo = pos.make_move(m);
        verify_tree_finny_vs_scalar(pos, acc_stack, net, depth - 1);
        pos.unmake_move(m, undo);
        acc_stack.pop();
    }
}

#[test]
fn kb8_layout_and_mirroring_matches_bullet() {
    let mut seen = [false; KING_BUCKETS];
    for &b in &KING_BUCKET_LAYOUT {
        assert!(b < KING_BUCKETS, "bucket {b} out of range");
        seen[b] = true;
    }
    assert!(seen.iter().all(|&v| v), "all 8 buckets must be used: {seen:?}");

    // Rank 1 horizontal mirroring (White perspective)
    assert_eq!(king_bucket_and_mirror(Color::White, Square::A1), (0, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::H1), (0, 7));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::B1), (1, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::G1), (1, 7));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::C1), (2, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::F1), (2, 7));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::D1), (3, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::E1), (3, 7));

    // Rank 2 pairs
    assert_eq!(king_bucket_and_mirror(Color::White, Square::A2), (4, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::B2), (4, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::G2), (4, 7));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::H2), (4, 7));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::C2), (5, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::E2), (5, 7));

    // Ranks 3-4 -> bucket 6, Ranks 5-8 -> bucket 7
    assert_eq!(king_bucket_and_mirror(Color::White, Square::D4), (6, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::F3), (6, 7));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::A5), (7, 0));
    assert_eq!(king_bucket_and_mirror(Color::White, Square::H8), (7, 7));

    // Black perspective vertical + horizontal flip
    assert_eq!(king_bucket_and_mirror(Color::Black, Square::E8), (3, 7));
    assert_eq!(king_bucket_and_mirror(Color::Black, Square::G8), (1, 7));
    assert_eq!(king_bucket_and_mirror(Color::Black, Square::C8), (2, 0));
    assert_eq!(king_bucket_and_mirror(Color::Black, Square::D7), (5, 0));

    // Mirror invariance check on feature indices: White king on g1 vs b1 with mirrored knight.
    let (b_g1, m_g1) = king_bucket_and_mirror(Color::White, Square::G1);
    let (b_b1, m_b1) = king_bucket_and_mirror(Color::White, Square::B1);
    assert_eq!(b_g1, b_b1);
    assert_eq!(
        feature_index_bucketed(Color::White, Color::White, PieceType::Knight, Square::F3, b_g1, m_g1),
        feature_index_bucketed(Color::White, Color::White, PieceType::Knight, Square::C3, b_b1, m_b1),
    );
}

#[test]
fn kb8_serialization_round_trip_and_auto_detect() {
    assert_eq!(KB_RAW_NETWORK_BYTES, 6_308_880);
    assert_eq!(KB_PADDED_NETWORK_BYTES, 6_308_928);
    assert_eq!(RAW_NETWORK_BYTES, 803_856);
    assert_eq!(PADDED_NETWORK_BYTES, 803_904);

    let net = synthetic_kb8_network(0x8888_1234, 100);
    let raw = net.to_bytes();
    assert_eq!(raw.len(), KB_RAW_NETWORK_BYTES);

    let loaded_raw = Network::from_bytes(&raw).expect("raw kb8 network loads");
    assert_eq!(loaded_raw.king_buckets, KING_BUCKETS);
    assert_eq!(loaded_raw.to_bytes(), raw);

    let mut padded = raw.clone();
    padded.resize(KB_PADDED_NETWORK_BYTES, 0);
    let loaded_padded = Network::from_bytes(&padded).expect("padded kb8 network loads");
    assert_eq!(loaded_padded.king_buckets, KING_BUCKETS);
    assert_eq!(loaded_padded.to_bytes(), raw);
    assert!(loaded_padded.bucket_fits_i16.iter().all(|&f| f));

    // Legacy 1-bucket auto-detection still works seamlessly.
    let v7 = Network::zeroed();
    let v7_loaded = Network::from_bytes(&v7.to_bytes()).expect("v7 network loads");
    assert_eq!(v7_loaded.king_buckets, 1);
}

#[test]
fn kb8_horizontal_mirror_eval_symmetry() {
    attacks::init();
    let net = synthetic_kb8_network(0x4242_CAFE, 90);

    // Horizontally mirrored pair (every piece file -> 7 - file)
    let pos_kingside =
        Position::from_fen("5rk1/5ppp/4p3/3q4/8/5N2/5PPP/5RK1 w - - 0 1").unwrap();
    let pos_queenside =
        Position::from_fen("1kr5/ppp5/3p4/4q3/8/2N5/PPP5/1KR5 w - - 0 1").unwrap();

    assert_eq!(
        net.evaluate_position(&pos_kingside),
        net.evaluate_position(&pos_queenside),
        "horizontally mirrored positions must evaluate identically"
    );
}

#[test]
fn kb8_finny_incremental_matches_full_refresh_across_all_move_types() {
    attacks::init();
    let net = synthetic_kb8_network(0xF1F2_F3F4, 110);

    let fens = [
        // Startpos
        (STARTPOS_FEN, 2),
        // Kiwipete (includes castling across bucket/mirror boundaries)
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            2,
        ),
        // Position 3 (en passant)
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 2),
        // Position 4 (promotions & castling)
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            2,
        ),
        // Bare kings + rooks for castling both ways (White & Black)
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 2),
        // King near mirror axis e1/d1/e2/d2/e4/d4
        ("4k3/4p3/8/8/4P3/8/8/4K3 w - - 0 1", 2),
    ];

    for &(fen, depth) in &fens {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut acc_stack = AccumulatorStack::new(&pos, &net, 32);
        verify_tree_finny_vs_scalar(&mut pos, &mut acc_stack, &net, depth);
    }

    // Reuse the SAME AccumulatorStack across a different FEN and verify Finny cache updates cleanly.
    let mut reuse_pos = Position::startpos();
    let mut reused_stack = AccumulatorStack::new(&reuse_pos, &net, 32);
    reuse_pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1").unwrap();
    reused_stack.reset(&reuse_pos, &net);
    verify_tree_finny_vs_scalar(&mut reuse_pos, &mut reused_stack, &net, 2);

    // Swap to a second network pointer to verify automatic Finny invalidation.
    let net2 = synthetic_kb8_network(0x9988_7766, 80);
    reused_stack.reset(&reuse_pos, &net2);
    verify_tree_finny_vs_scalar(&mut reuse_pos, &mut reused_stack, &net2, 2);
}

#[test]
fn kb8_simd_matches_scalar_bit_exact_and_search_runs() {
    attacks::init();
    let net = synthetic_kb8_network(0x1357_2468, 120);

    // Verify apply_diff SIMD vs scalar on bucketed indices across multiple king buckets.
    let pos = Position::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    )
    .unwrap();
    let acc_s = AccumulatorPair::from_position_scalar(&pos, &net);
    let acc_d = AccumulatorPair::from_position(&pos, &net);
    assert_eq!(acc_s, acc_d);

    let subs = [5usize, 800, 3 * INPUT_SIZE + 17, 7 * INPUT_SIZE + 511];
    let adds = [22usize, 1 * INPUT_SIZE + 100, 5 * INPUT_SIZE + 300, 6 * INPUT_SIZE + 767];
    let mut diff_s: Accumulator = acc_s.white;
    let mut diff_d: Accumulator = acc_s.white;
    diff_s.apply_diff_scalar(&subs, &adds, &net);
    diff_d.apply_diff(&subs, &adds, &net);
    assert_eq!(diff_s, diff_d, "apply_diff SIMD mismatch");

    for b in 0..OUTPUT_BUCKETS {
        for side in [Color::White, Color::Black] {
            assert_eq!(
                net.evaluate_scalar(&acc_d, side, b),
                net.evaluate(&acc_d, side, b)
            );
        }
    }

    // Run a depth-7 search using the 8-king-bucket network.
    let tt = TranspositionTable::new(16);
    let mut sp = Position::startpos();
    let h = sp.hash;
    let limits = SearchLimits {
        max_depth: 7,
        depth_explicit: true,
        ..Default::default()
    };
    let res = search::search(
        &mut sp,
        &[h],
        &tt,
        Some(&net),
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.depth, 7);
    assert!(res.best_move.is_some());
    assert!(!res.pv.is_empty());
}
