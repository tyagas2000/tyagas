use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use tyagas::attacks;
use tyagas::eval::PlayStyle;
use tyagas::movegen::generate_legal_moves;
use tyagas::nnue;
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::search::{self, SearchLimits, MATE_VALUE};
use tyagas::tt::TranspositionTable;
use tyagas::types::MoveList;

fn verify_corr_keys_tree(pos: &mut Position, depth: u32) {
    assert_eq!(
        pos.non_pawn_key,
        pos.compute_non_pawn_keys(),
        "non_pawn_key mismatch at FEN {}",
        pos.to_fen()
    );
    assert_eq!(
        pos.minor_key,
        pos.compute_minor_key(),
        "minor_key mismatch at FEN {}",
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
        verify_corr_keys_tree(pos, depth - 1);
        pos.unmake_move(m, undo);
        pos.validate_state().expect("valid state after unmake_move");
    }
}

#[test]
fn incremental_non_pawn_and_minor_keys_match_recomputed() {
    attacks::init();
    let cases = [
        // Startpos
        (STARTPOS_FEN, 3),
        // Kiwipete (castling, captures, tactical moves)
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3,
        ),
        // Position 3 (en passant captures & pinned pawn)
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
        // Position 4 (promotions including knight/bishop underpromotions & castling)
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            3,
        ),
        // Position 5 (promotions & captures)
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3),
        // Immediate en passant available
        (
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
            2,
        ),
        // Both sides able to castle either way
        (
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            2,
        ),
    ];

    for (fen, depth) in cases {
        let mut pos = Position::from_fen(fen).expect("valid FEN");
        verify_corr_keys_tree(&mut pos, depth);

        let before_np = pos.non_pawn_key;
        let before_minor = pos.minor_key;
        let before_pawn = pos.pawn_key;
        let null_undo = pos.make_null_move();
        assert_eq!(pos.non_pawn_key, before_np, "null move must preserve non_pawn_key");
        assert_eq!(pos.minor_key, before_minor, "null move must preserve minor_key");
        assert_eq!(pos.pawn_key, before_pawn, "null move must preserve pawn_key");
        pos.unmake_null_move(null_undo);
        assert_eq!(pos.non_pawn_key, before_np);
        assert_eq!(pos.minor_key, before_minor);
    }
}

#[test]
fn stage8_search_stability_depth10_and_mate_in_3() {
    attacks::init();
    let net = nnue::embedded();
    let tt = TranspositionTable::new(32);

    // Startpos depth 10
    let mut sp = Position::startpos();
    let limits = SearchLimits {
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
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.depth, 10);
    assert!(res.best_move.is_some());
    assert!(!res.pv.is_empty());
    assert!(res.score.abs() < 200, "unexpected startpos score {}", res.score);

    // Kiwipete depth 10 (exercises non-pawn/minor corr, capture hist, 4-ply cont hist, history pruning)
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
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(rkp.depth, 10);
    assert!(rkp.best_move.is_some());
    assert!(!rkp.pv.is_empty());

    // Smothered mate in 3: 1. Qg8+ Rxg8 2. Nf7# is mate in 2; mate in 3:
    // 6k1/5ppp/8/8/8/8/1Q3PPP/4R1K1 w - - 0 1 -> 1. Qb8+ etc. (mate in 2)
    // Classic mate in 3: r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR is mate;
    // Use well-known mate in 3: 2r3k1/p4p2/3Rp2p/1p2P1pK/8/1P4P1/P3Q2P/1q6 b - - 0 1 or white mate in 3:
    tt.clear();
    let mut m3 = Position::from_fen("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1").unwrap();
    let hm3 = m3.hash;
    let rm3 = search::search(
        &mut m3,
        &[hm3],
        &tt,
        Some(&net),
        &limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert!(
        rm3.score > MATE_VALUE - 10,
        "expected forced mate, got score {}",
        rm3.score
    );
    assert!(rm3.best_move.is_some());
}

#[test]
fn stage8_preserves_multipv_elo_playstyle_and_smp() {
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
    assert_eq!(mpv_res.multi_pvs.len(), 3, "expected 3 MultiPV lines");
    assert_eq!(mpv_res.best_move, mpv_res.multi_pvs[0].pv.first().copied());

    // UCI_LimitStrength: 1200 vs 2600 node counts
    tt.clear();
    let low_limits = SearchLimits {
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
        "expected 2600 Elo ({}) to search more nodes than 1200 Elo ({})",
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
        let style_limits = SearchLimits {
            max_depth: 6,
            depth_explicit: true,
            play_style: style,
            ..Default::default()
        };
        let r = search::search(
            &mut pos,
            &[h],
            &tt,
            Some(&net),
            &style_limits,
            Arc::new(AtomicBool::new(false)),
            false,
        );
        assert!(r.best_move.is_some(), "PlayStyle {style:?} produced no move");
    }

    // Lazy SMP 4 threads
    tt.clear();
    let smp_limits = SearchLimits {
        max_depth: 9,
        depth_explicit: true,
        threads: 4,
        ..Default::default()
    };
    let smp_res = search::search(
        &mut pos,
        &[h],
        &tt,
        Some(&net),
        &smp_limits,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(smp_res.depth, 9);
    assert!(smp_res.best_move.is_some());
}
