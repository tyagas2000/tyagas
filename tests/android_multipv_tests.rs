use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use tyagas::movegen::parse_uci_move;
use tyagas::nnue::{self, AccumulatorPair};
use tyagas::position::{Position, STARTPOS_FEN};

fn spawn_uci() -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
) {
    let bin = env!("CARGO_BIN_EXE_tyagas");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn tyagas");
    let stdin = child.stdin.take().unwrap();
    let reader = BufReader::new(child.stdout.take().unwrap());
    (child, stdin, reader)
}

fn read_until(reader: &mut BufReader<std::process::ChildStdout>, needle: &str) -> Vec<String> {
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
}

fn parse_info_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    tokens
        .iter()
        .position(|&t| t == key)
        .and_then(|i| tokens.get(i + 1).copied())
}

fn parse_info_pv_first(line: &str) -> Option<String> {
    parse_info_field(line, "pv").map(str::to_string)
}

fn parse_info_cp_score(line: &str) -> Option<i32> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let idx = tokens.iter().position(|&t| t == "score")?;
    if tokens.get(idx + 1) == Some(&"cp") {
        tokens.get(idx + 2).and_then(|s| s.parse::<i32>().ok())
    } else {
        None
    }
}

#[test]
fn uci_multipv_3_distinct_sorted_lines() {
    let (mut child, mut stdin, mut reader) = spawn_uci();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    let uci_out = read_until(&mut reader, "uciok");
    assert!(uci_out
        .iter()
        .any(|l| l == "option name MultiPV type spin default 1 min 1 max 10"));

    writeln!(stdin, "setoption name MultiPV value 3").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go depth 8").unwrap();
    stdin.flush().unwrap();
    let out = read_until(&mut reader, "bestmove ");

    let d8_lines: Vec<&String> = out
        .iter()
        .filter(|l| l.starts_with("info depth 8 "))
        .collect();
    assert_eq!(d8_lines.len(), 3, "expected 3 MultiPV lines at depth 8: {d8_lines:?}");

    let pos = Position::startpos();
    let mut seen_moves = HashSet::new();
    let mut scores = Vec::new();
    let mut pv1_move = String::new();

    for (idx, line) in d8_lines.iter().enumerate() {
        let expected_mpv = (idx + 1).to_string();
        assert_eq!(parse_info_field(line, "multipv"), Some(expected_mpv.as_str()));
        assert!(parse_info_field(line, "seldepth").is_some());
        let first_move = parse_info_pv_first(line).expect("pv move present");
        assert!(
            parse_uci_move(&pos, &first_move).is_some(),
            "illegal PV move '{first_move}'"
        );
        assert!(
            seen_moves.insert(first_move.clone()),
            "duplicate root move '{first_move}' in MultiPV"
        );
        scores.push(parse_info_cp_score(line).expect("cp score present"));
        if idx == 0 {
            pv1_move = first_move;
        }
    }

    assert!(
        scores[0] >= scores[1] && scores[1] >= scores[2],
        "MultiPV scores not sorted descending: {scores:?}"
    );
    let best_uci = out
        .last()
        .unwrap()
        .strip_prefix("bestmove ")
        .unwrap()
        .trim();
    assert_eq!(best_uci, pv1_move);

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    assert!(child.wait().unwrap().success());
}

#[test]
fn uci_multipv_capped_by_legal_moves() {
    let (mut child, mut stdin, mut reader) = spawn_uci();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "uciok");

    writeln!(stdin, "setoption name MultiPV value 3").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "readyok");

    // Only legal move for Black is a8a7.
    writeln!(stdin, "position fen k7/2K5/8/8/8/8/8/1R6 b - - 0 1").unwrap();
    writeln!(stdin, "go depth 3").unwrap();
    stdin.flush().unwrap();
    let out = read_until(&mut reader, "bestmove ");

    let d3_lines: Vec<&String> = out
        .iter()
        .filter(|l| l.starts_with("info depth 3 "))
        .collect();
    assert_eq!(d3_lines.len(), 1);
    assert_eq!(out.last().unwrap(), "bestmove a8a7");

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    assert!(child.wait().unwrap().success());
}

#[test]
fn uci_multipv_infinite_stop_fast_response() {
    let (mut child, mut stdin, mut reader) = spawn_uci();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "uciok");

    writeln!(stdin, "setoption name Threads value 2").unwrap();
    writeln!(stdin, "setoption name MultiPV value 3").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go infinite").unwrap();
    stdin.flush().unwrap();

    thread::sleep(Duration::from_millis(150));
    let t0 = Instant::now();
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();
    let out = read_until(&mut reader, "bestmove ");
    let stop_latency = t0.elapsed();

    assert!(
        stop_latency < Duration::from_millis(150),
        "stop took too long: {stop_latency:?}"
    );

    let last_mpv1 = out
        .iter()
        .rev()
        .find(|l| l.contains(" multipv 1 "))
        .expect("expected at least one completed multipv 1 line");
    let expected_best = parse_info_pv_first(last_mpv1).unwrap();
    let actual_best = out
        .last()
        .unwrap()
        .strip_prefix("bestmove ")
        .unwrap()
        .trim();
    assert_eq!(actual_best, expected_best);

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    assert!(child.wait().unwrap().success());
}

#[test]
fn uci_go_depth_stop_and_signed_mate_scores() {
    let (mut child, mut stdin, mut reader) = spawn_uci();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "uciok");

    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    read_until(&mut reader, "readyok");

    // Winning mate in 1: positive `score mate 1`.
    writeln!(stdin, "position fen 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    writeln!(stdin, "go depth 3").unwrap();
    stdin.flush().unwrap();
    let win_out = read_until(&mut reader, "bestmove ");
    assert!(win_out.iter().any(|l| l.contains("score mate 1")));
    assert_eq!(win_out.last().unwrap(), "bestmove e1e8");

    // Forced getting mated in 1: negative `score mate -1`.
    writeln!(stdin, "position fen 8/8/8/8/8/5kq1/P7/7K w - - 0 1").unwrap();
    writeln!(stdin, "go depth 4").unwrap();
    stdin.flush().unwrap();
    let lose_out = read_until(&mut reader, "bestmove ");
    assert!(
        lose_out.iter().any(|l| l.contains("score mate -1")),
        "expected 'score mate -1' in {lose_out:?}"
    );

    // `go depth 30` interrupted promptly by `stop`.
    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go depth 30").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(120));
    let t0 = Instant::now();
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();
    let stop_out = read_until(&mut reader, "bestmove ");
    assert!(t0.elapsed() < Duration::from_millis(150));
    assert!(stop_out.last().unwrap().starts_with("bestmove "));

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    assert!(child.wait().unwrap().success());
}

#[test]
fn embedded_nnue_scalar_matches_simd_bit_exact() {
    let net = nnue::embedded();
    let fens = [
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];

    for fen in fens {
        let pos = Position::from_fen(fen).unwrap();
        let acc = AccumulatorPair::from_position(&pos, &net);
        let bucket = nnue::output_bucket(pos.all_occupancy.count());
        let scalar = net.evaluate_scalar(&acc, pos.side_to_move, bucket);
        let simd = net.evaluate(&acc, pos.side_to_move, bucket);
        assert_eq!(scalar, simd, "scalar vs SIMD eval mismatch for {fen}");
    }
}
