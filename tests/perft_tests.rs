use tyagas::attacks::{self, bishop_attacks_slow, bishop_mask, rook_attacks_slow, rook_mask};
use tyagas::bitboard::Bitboard;
use tyagas::perft::{perft, perft_checked};
use tyagas::position::{Position, STARTPOS_FEN};
use tyagas::types::Square;

fn verify_depths(fen: &str, expected: &[u64]) {
    let mut pos = Position::from_fen(fen).expect("valid FEN");
    for (idx, &exp) in expected.iter().enumerate() {
        let depth = (idx + 1) as u32;
        let got = perft(&mut pos, depth);
        assert_eq!(got, exp, "FEN '{fen}' depth {depth}: expected {exp}, got {got}");
    }
}

#[test]
fn perft_startpos() {
    attacks::init();
    verify_depths(
        STARTPOS_FEN,
        &[20, 400, 8_902, 197_281, 4_865_609, 119_060_324],
    );
}

#[test]
fn perft_kiwipete() {
    attacks::init();
    verify_depths(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2_039, 97_862, 4_085_603, 193_690_690],
    );
}

#[test]
fn perft_position_3() {
    attacks::init();
    verify_depths(
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[14, 191, 2_812, 43_238, 674_624, 11_030_083],
    );
}

#[test]
fn perft_position_4() {
    attacks::init();
    verify_depths(
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[6, 264, 9_467, 422_333, 15_833_292],
    );
}

#[test]
fn perft_position_4_mirrored() {
    attacks::init();
    verify_depths(
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        &[6, 264, 9_467, 422_333, 15_833_292],
    );
}

#[test]
fn perft_position_5() {
    attacks::init();
    verify_depths(
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1_486, 62_379, 2_103_487, 89_941_194],
    );
}

#[test]
fn perft_position_6() {
    attacks::init();
    verify_depths(
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2_079, 89_890, 3_894_594],
    );
}

#[test]
fn perft_checked_invariants_and_zobrist() {
    attacks::init();
    let cases = [
        (STARTPOS_FEN, 4, 197_281),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3,
            97_862,
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43_238),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            4,
            422_333,
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            3,
            62_379,
        ),
    ];

    for (fen, depth, expected) in cases {
        let mut pos = Position::from_fen(fen).expect("valid FEN");
        let got = perft_checked(&mut pos, depth);
        assert_eq!(got, expected, "checked perft mismatch for {fen}");
    }
}

#[test]
fn fen_round_trip() {
    let fens = [
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq d6 0 2",
    ];

    for fen in fens {
        let pos = Position::from_fen(fen).expect("valid FEN");
        assert_eq!(pos.to_fen(), fen);
    }
}

#[test]
fn magic_bitboards_match_slow_reference() {
    let tables = attacks::tables();
    let sample_occs = [
        Bitboard::EMPTY,
        Bitboard::FULL,
        Bitboard(0x00FF_0000_0000_FF00),
        Bitboard(0x55AA_55AA_55AA_55AA),
        Bitboard(0x8142_2418_1824_4281),
    ];

    for sq_idx in 0..64u8 {
        let sq = Square(sq_idx);
        // Check all relevant subsets for bishops (max 512) and sampled subsets for rooks
        let b_mask = bishop_mask(sq).0;
        let mut sub = 0u64;
        loop {
            let occ = Bitboard(sub);
            assert_eq!(
                tables.bishop_attacks(sq, occ),
                bishop_attacks_slow(sq, occ),
                "bishop magic mismatch at {sq} occ={sub:#x}"
            );
            sub = sub.wrapping_sub(b_mask) & b_mask;
            if sub == 0 {
                break;
            }
        }

        let r_mask = rook_mask(sq).0;
        let mut step = 0usize;
        let mut sub = 0u64;
        loop {
            if step % 16 == 0 {
                let occ = Bitboard(sub);
                assert_eq!(
                    tables.rook_attacks(sq, occ),
                    rook_attacks_slow(sq, occ),
                    "rook magic mismatch at {sq} occ={sub:#x}"
                );
            }
            step += 1;
            sub = sub.wrapping_sub(r_mask) & r_mask;
            if sub == 0 {
                break;
            }
        }

        for occ in sample_occs {
            assert_eq!(
                tables.queen_attacks(sq, occ),
                rook_attacks_slow(sq, occ) | bishop_attacks_slow(sq, occ),
                "queen attack mismatch at {sq} occ={:#x}",
                occ.0
            );
        }
    }
}
