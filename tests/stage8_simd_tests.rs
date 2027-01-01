use std::mem;

use tyagas::nnue::{
    self, output_bucket, Accumulator, AccumulatorPair, Network, HIDDEN_SIZE, OUTPUT_BUCKETS, QA,
};
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::types::Color;

/// Positions carefully chosen to span EVERY output bucket (0..=7).
const BUCKET_POSITIONS: &[(&str, usize)] = &[
    // Bucket 0 (2..=5 pieces)
    ("4k3/8/8/8/8/8/8/4K2Q w - - 0 1", 0),       // 3 pieces
    ("4k3/5p2/8/8/8/8/4P3/4K2R b - - 0 1", 0),   // 5 pieces
    // Bucket 1 (6..=9 pieces)
    ("4k3/5pp1/8/8/3R4/8/5PP1/3r2K1 w - - 0 1", 1), // 8 pieces
    // Bucket 2 (10..=13 pieces)
    ("2r1k3/pp3p2/8/8/3P4/2N5/PP3P2/2R3K1 w - - 0 1", 2), // 12 pieces
    // Bucket 3 (14..=17 pieces)
    ("2r1r1k1/pp3p1p/8/3p4/3P4/2N1P3/PP3P2/2R3K1 b - - 0 1", 3), // 16 pieces
    // Bucket 4 (18..=21 pieces)
    ("2r2rk1/pp2bppp/4p3/3p4/3P4/2N1P3/PP4P1/2R2RK1 w - - 0 1", 4), // 20 pieces
    // Bucket 5 (22..=25 pieces)
    ("2r2rk1/pp2bppp/4p3/3p4/3P4/2N1P3/PP3PPP/2R2RK1 b - - 0 1", 5), // 22 pieces
    ("r4rk1/pp2qppp/2n1b3/3p4/3P4/2N1BN2/PP2QPPP/R4RK1 w - - 0 1", 5), // 25 pieces
    // Bucket 6 (26..=29 pieces — Position 5)
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 6), // 28 pieces
    // Bucket 7 (30..=32 pieces — Position 4, Kiwipete, Startpos)
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 7), // 31 pieces
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 7), // 32 pieces
    (STARTPOS_FEN, 7), // 32 pieces
];

#[test]
fn simd_alignment_and_embedded_fast_flags() {
    assert!(mem::align_of::<Accumulator>() >= 64);
    assert!(mem::align_of::<Network>() >= 64);

    let net = nnue::embedded();
    assert_eq!(net.bucket_fits_i16.len(), OUTPUT_BUCKETS);
    assert!(
        net.bucket_fits_i16.iter().all(|&fits| fits),
        "expected embedded 512x2 OB8 weights to fit i16 fast path: {:?}",
        net.bucket_fits_i16
    );

    let net_addr = (&*net as *const Network) as usize;
    assert_eq!(net_addr % 64, 0, "Network must be 64-byte aligned");
    assert_eq!(
        net.feature_bias.vals.as_ptr() as usize % 32,
        0,
        "feature_bias must be 32-byte aligned"
    );
    for b in 0..OUTPUT_BUCKETS {
        assert_eq!(
            net.output_weights[b].as_ptr() as usize % 32,
            0,
            "output_weights[{b}] must be 32-byte aligned"
        );
    }
}

#[test]
fn simd_matches_scalar_bit_exact_across_all_8_buckets() {
    let net = nnue::embedded();
    let mut covered = [false; OUTPUT_BUCKETS];

    for &(fen, expected_bucket) in BUCKET_POSITIONS {
        let pos = Position::from_fen(fen).expect("valid FEN");
        let bucket = output_bucket(pos.all_occupancy.count());
        assert_eq!(bucket, expected_bucket, "unexpected bucket for {fen}");
        covered[bucket] = true;

        let acc_scalar = AccumulatorPair::from_position_scalar(&pos, &net);
        let acc_simd = AccumulatorPair::from_position(&pos, &net);
        assert_eq!(acc_scalar, acc_simd, "accumulator refresh mismatch for {fen}");

        for side in [Color::White, Color::Black] {
            let s_eval = net.evaluate_scalar(&acc_scalar, side, bucket);
            let d_eval = net.evaluate(&acc_simd, side, bucket);
            assert_eq!(s_eval, d_eval, "eval mismatch for {fen} side={side:?}");

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                assert_eq!(s_eval, net.evaluate_avx2(&acc_simd, side, bucket));
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            assert_eq!(s_eval, net.evaluate_neon(&acc_simd, side, bucket));
        }

        // Also cross-test every bucket index on this position's accumulator.
        for b in 0..OUTPUT_BUCKETS {
            assert_eq!(
                net.evaluate_scalar(&acc_simd, pos.side_to_move, b),
                net.evaluate(&acc_simd, pos.side_to_move, b),
                "bucket {b} mismatch for {fen}"
            );
        }
    }

    assert!(
        covered.iter().all(|&c| c),
        "all 8 output buckets must be covered: {covered:?}"
    );
}

#[test]
fn accumulator_kernels_match_scalar_bit_exact() {
    let net = nnue::embedded();
    let pos = Position::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    )
    .unwrap();
    let base = AccumulatorPair::from_position_scalar(&pos, &net).white;

    let mut a_s = base;
    let mut a_d = base;
    a_s.add_feature_scalar(17, &net);
    a_d.add_feature(17, &net);
    assert_eq!(a_s, a_d);

    a_s.sub_feature_scalar(233, &net);
    a_d.sub_feature(233, &net);
    assert_eq!(a_s, a_d);

    let mut d11_s = Accumulator::default();
    let mut d11_d = Accumulator::default();
    Accumulator::sub1_add1_scalar(&base, &mut d11_s, 11, 519, &net);
    Accumulator::sub1_add1(&base, &mut d11_d, 11, 519, &net);
    assert_eq!(d11_s, d11_d);

    let mut d21_s = Accumulator::default();
    let mut d21_d = Accumulator::default();
    Accumulator::sub2_add1_scalar(&base, &mut d21_s, 19, 405, 701, &net);
    Accumulator::sub2_add1(&base, &mut d21_d, 19, 405, 701, &net);
    assert_eq!(d21_s, d21_d);

    let mut d22_s = Accumulator::default();
    let mut d22_d = Accumulator::default();
    Accumulator::sub2_add2_scalar(&base, &mut d22_s, 4, 60, 399, 767, &net);
    Accumulator::sub2_add2(&base, &mut d22_d, 4, 60, 399, 767, &net);
    assert_eq!(d22_s, d22_d);
}

#[test]
fn fast_path_flag_boundary_128_vs_129_is_bit_exact() {
    let mut net = Network::zeroed();
    let mut acc = AccumulatorPair::default();
    for i in 0..HIDDEN_SIZE {
        // Max positive activation on all lanes stresses overflow boundary hardest.
        acc.white.vals[i] = QA;
        acc.black.vals[i] = QA;
    }

    // Bucket 0: worst-case |w| == 128 -> MUST use fast i16 path and remain exact.
    for h in 0..(2 * HIDDEN_SIZE) {
        net.output_weights[0][h] = if h % 2 == 0 { 128 } else { 128 };
    }
    // Bucket 1: worst-case -128 -> MUST also use fast i16 path and remain exact.
    for h in 0..(2 * HIDDEN_SIZE) {
        net.output_weights[1][h] = -128;
    }
    // Bucket 2: 129 -> MUST disable fast path and use exact i64 wide path.
    for h in 0..(2 * HIDDEN_SIZE) {
        net.output_weights[2][h] = 129;
    }
    net.refresh_fast_flags();

    assert!(net.bucket_fits_i16[0]);
    assert!(net.bucket_fits_i16[1]);
    assert!(!net.bucket_fits_i16[2]);

    for b in 0..3 {
        let s = net.evaluate_scalar(&acc, Color::White, b);
        let d = net.evaluate(&acc, Color::White, b);
        assert_eq!(s, d, "boundary mismatch for bucket {b}");
    }
}
