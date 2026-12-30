use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use tyagas::attacks;
use tyagas::eval::{self, PlayStyle};
use tyagas::movegen::parse_uci_move;
use tyagas::nnue;
use tyagas::position::Position;
use tyagas::search::{search, strength_profile, SearchLimits};
use tyagas::see::{see, SEE_VALUES};
use tyagas::tt::TranspositionTable;
use tyagas::types::Color;

fn uci_session(commands: &[&str]) -> Vec<String> {
    let bin = env!("CARGO_BIN_EXE_tyagas");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn tyagas binary");

    let mut stdin = child.stdin.take().expect("stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout"));
    let mut lines = Vec::new();

    for cmd in commands {
        writeln!(stdin, "{cmd}").expect("write cmd");
        stdin.flush().expect("flush stdin");
        let wait_prefix = match *cmd {
            "uci" => Some("uciok"),
            "isready" => Some("readyok"),
            c if c.starts_with("go ") => Some("bestmove "),
            _ => None,
        };
        if let Some(prefix) = wait_prefix {
            let mut buf = String::new();
            loop {
                buf.clear();
                let n = reader.read_line(&mut buf).expect("read line");
                if n == 0 {
                    break;
                }
                let trimmed = buf.trim().to_string();
                let done = trimmed.starts_with(prefix);
                lines.push(trimmed);
                if done {
                    break;
                }
            }
        }
    }
    drop(stdin);
    let mut buf = String::new();
    while reader.read_line(&mut buf).expect("read line") > 0 {
        lines.push(buf.trim().to_string());
        buf.clear();
    }
    let status = child.wait().expect("wait child");
    assert!(status.success(), "tyagas exited with {status}");
    lines
}

#[test]
fn see_captures_equal_winning_losing() {
    attacks::init();
    // White pawn takes undefended black knight -> +320
    let pos = Position::from_fen("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1").unwrap();
    let mv = parse_uci_move(&pos, "d4e5").unwrap();
    assert!(see(&pos, mv, 0));
    assert!(see(&pos, mv, SEE_VALUES[1]));
    assert!(!see(&pos, mv, SEE_VALUES[1] + 1));

    // White knight takes black pawn defended by pawn -> 100 - 320 = -220
    let pos2 = Position::from_fen("4k3/8/3p4/4p3/8/5N2/8/4K3 w - - 0 1").unwrap();
    let mv2 = parse_uci_move(&pos2, "f3e5").unwrap();
    assert!(!see(&pos2, mv2, 0));
    assert!(see(&pos2, mv2, -220));
    assert!(!see(&pos2, mv2, -219));

    // White knight takes black knight defended by pawn -> equal trade (0)
    let pos2_eq = Position::from_fen("4k3/8/3p4/4n3/8/5N2/8/4K3 w - - 0 1").unwrap();
    let mv2_eq = parse_uci_move(&pos2_eq, "f3e5").unwrap();
    assert!(see(&pos2_eq, mv2_eq, 0));
    assert!(!see(&pos2_eq, mv2_eq, 1));

    // White rook takes black rook defended by rook -> 0 (equal)
    let pos3 = Position::from_fen("3rk3/8/8/3r4/8/8/8/3RK3 w - - 0 1").unwrap();
    let mv3 = parse_uci_move(&pos3, "d1d5").unwrap();
    assert!(see(&pos3, mv3, 0));
    assert!(!see(&pos3, mv3, 1));
}

#[test]
fn see_xray_batteries_orthogonal_and_diagonal() {
    attacks::init();
    // Orthogonal x-ray: White Rook d2 backed by Queen d1 takes Black pawn d5 defended by Black rook d7.
    // Sequence: Rxd5 (gain P=100), Rxd5 (lose R=500 -> -400), Qxd5 (gain R=500 -> +100).
    let ortho = Position::from_fen("4k3/3r4/8/3p4/8/8/3R4/3QK3 w - - 0 1").unwrap();
    let mv_rxd5 = parse_uci_move(&ortho, "d2d5").unwrap();
    assert!(see(&ortho, mv_rxd5, 0));
    assert!(see(&ortho, mv_rxd5, 100));
    assert!(!see(&ortho, mv_rxd5, 101));

    // Diagonal x-ray: White Bishop d3 backed by Queen c2 takes Black knight f5 defended by pawn g6.
    // Sequence: Bxf5 (+320), gxf5 (-330 => -10), Qxf5 (+100 => +90).
    let diag = Position::from_fen("4k3/8/6p1/5n2/8/3B4/2Q5/4K3 w - - 0 1").unwrap();
    let mv_bxf5 = parse_uci_move(&diag, "d3f5").unwrap();
    assert!(see(&diag, mv_bxf5, 0));
    assert!(see(&diag, mv_bxf5, 90));
    assert!(!see(&diag, mv_bxf5, 91));
}

#[test]
fn see_en_passant_promotion_and_illegal_king_recapture() {
    attacks::init();
    // En passant capture winning a free pawn
    let ep_pos = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
    let mv_ep = parse_uci_move(&ep_pos, "e5d6").unwrap();
    assert!(see(&ep_pos, mv_ep, 0));
    assert!(see(&ep_pos, mv_ep, 100));

    // Promotion to queen
    let promo_pos = Position::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let mv_promo = parse_uci_move(&promo_pos, "a7a8q").unwrap();
    assert!(see(&promo_pos, mv_promo, 800));

    // King cannot recapture when target is still defended by White queen
    let k_pos = Position::from_fen("4k3/8/3q4/8/8/8/3Q4/3RK3 w - - 0 1").unwrap();
    let mv_qxd6 = parse_uci_move(&k_pos, "d2d6").unwrap();
    // d6 defended by Rook d1, wait — King e8 can't take on d6 anyway; use Kf7/d7:
    let _ = mv_qxd6;
    let k_def = Position::from_fen("8/4k3/3p4/8/8/8/3Q4/3RK3 w - - 0 1").unwrap();
    let mv_qxd6_2 = parse_uci_move(&k_def, "d2d6").unwrap();
    assert!(see(&k_def, mv_qxd6_2, 100));
}

#[test]
fn uci_announces_new_options_and_supports_multipv_3() {
    let out = uci_session(&[
        "uci",
        "setoption name MultiPV value 3",
        "isready",
        "position startpos",
        "go depth 6",
        "quit",
    ]);

    assert!(out.iter().any(|l| l.contains("option name UCI_LimitStrength type check default false")));
    assert!(out.iter().any(|l| l.contains("option name UCI_Elo type spin default 2000 min 1000 max 3000")));
    assert!(out.iter().any(|l| l.contains("option name PlayStyle type combo default Balanced")));

    let depth6_pvs: Vec<&String> = out
        .iter()
        .filter(|l| l.starts_with("info depth 6 ") && l.contains(" multipv "))
        .collect();
    assert_eq!(depth6_pvs.len(), 3, "expected 3 MultiPV lines at depth 6, got {depth6_pvs:?}");

    let first_moves: std::collections::HashSet<&str> = depth6_pvs
        .iter()
        .filter_map(|line| {
            let toks: Vec<&str> = line.split_whitespace().collect();
            let pv_idx = toks.iter().position(|&t| t == "pv")?;
            toks.get(pv_idx + 1).copied()
        })
        .collect();
    assert_eq!(first_moves.len(), 3, "expected 3 distinct root moves, got {first_moves:?}");
}

#[test]
fn go_infinite_stops_quickly() {
    let bin = env!("CARGO_BIN_EXE_tyagas");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    writeln!(stdin, "uci\nisready\nposition startpos\ngo infinite").unwrap();
    stdin.flush().unwrap();

    // Wait briefly until engine starts searching
    let mut buf = String::new();
    loop {
        buf.clear();
        if reader.read_line(&mut buf).unwrap() == 0 {
            break;
        }
        if buf.starts_with("info depth 4") {
            break;
        }
    }

    let t0 = Instant::now();
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();

    let mut got_best = false;
    loop {
        buf.clear();
        if reader.read_line(&mut buf).unwrap() == 0 {
            break;
        }
        if buf.starts_with("bestmove ") {
            got_best = true;
            break;
        }
    }
    let elapsed = t0.elapsed();
    writeln!(stdin, "quit").unwrap();
    let _ = child.wait();

    assert!(got_best, "expected bestmove after stop");
    assert!(elapsed.as_millis() < 150, "stop took {} ms", elapsed.as_millis());
}

#[test]
fn uci_limit_strength_calibration_and_2600_tactics() {
    attacks::init();
    let p_low = strength_profile(1200);
    let p_high = strength_profile(2600);
    assert!(p_low.node_cap < p_high.node_cap / 20);
    assert!(p_low.depth_cap < p_high.depth_cap);
    assert!(p_low.candidate_k >= 4);
    assert_eq!(p_high.candidate_k, 1);

    let tt = TranspositionTable::new(16);
    let net = nnue::embedded();
    let mut pos = Position::startpos();
    let pos_hash = pos.hash;

    let low_res = search(
        &mut pos,
        &[pos_hash],
        &tt,
        Some(net.as_ref()),
        &SearchLimits {
            limit_strength: true,
            uci_elo: 1200,
            move_time_ms: Some(2000),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        false,
    );
    let high_res = search(
        &mut pos,
        &[pos_hash],
        &tt,
        Some(net.as_ref()),
        &SearchLimits {
            limit_strength: true,
            uci_elo: 2600,
            max_depth: 10,
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert!(
        low_res.nodes < high_res.nodes,
        "expected 1200 nodes ({}) < 2600 nodes ({})",
        low_res.nodes,
        high_res.nodes
    );

    // 2600 Elo must never miss forced mate-in-1 (Qxg7# backed by Rook g1, open g-file)
    let mut mate_pos =
        Position::from_fen("6k1/5ppp/6Q1/8/8/8/5P1P/6RK w - - 0 1").unwrap();
    let mate_hash = mate_pos.hash;
    let mate_res = search(
        &mut mate_pos,
        &[mate_hash],
        &tt,
        Some(net.as_ref()),
        &SearchLimits {
            limit_strength: true,
            uci_elo: 2600,
            move_time_ms: Some(500),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(mate_res.best_move.unwrap().to_uci(), "g6g7");

    // 2600 Elo must capture a hanging free queen
    let mut queen_pos =
        Position::from_fen("4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1").unwrap();
    let queen_hash = queen_pos.hash;
    let q_res = search(
        &mut queen_pos,
        &[queen_hash],
        &tt,
        Some(net.as_ref()),
        &SearchLimits {
            limit_strength: true,
            uci_elo: 2600,
            move_time_ms: Some(500),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(q_res.best_move.unwrap().to_uci(), "d2d5");
}

#[test]
fn all_four_play_styles_work_and_balanced_has_zero_overlay() {
    attacks::init();
    let pos = Position::from_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 5").unwrap();
    assert_eq!(eval::style_adjustment(&pos, PlayStyle::Balanced, Color::White), 0);

    for style in [PlayStyle::Aggressive, PlayStyle::Solid, PlayStyle::Tactical] {
        let adj = eval::style_adjustment(&pos, style, Color::White);
        assert!(adj.abs() <= 60, "style {style:?} adjustment out of bounds: {adj}");
    }

    for style_name in ["Balanced", "Aggressive", "Solid", "Tactical"] {
        let out = uci_session(&[
            "uci",
            &format!("setoption name PlayStyle value {style_name}"),
            "isready",
            "position startpos moves e2e4 e7e5 g1f3 b8c6",
            "go depth 6",
            "quit",
        ]);
        assert!(
            out.iter().any(|l| l.starts_with("bestmove ")),
            "PlayStyle {style_name} did not produce bestmove: {out:?}"
        );
    }
}
