use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::attacks;
use crate::eval::PlayStyle;
use crate::movegen::parse_uci_move;
use crate::nnue::{self, Network};
use crate::perft;
use crate::position::{Position, STARTPOS_FEN};
use crate::search::{
    SearchLimits, SearchPool, DEFAULT_MOVE_OVERHEAD_MS, DEFAULT_MULTI_PV, DEFAULT_THREADS,
    DEFAULT_UCI_ELO, MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV, MAX_THREADS, MAX_UCI_ELO,
    MIN_MOVE_OVERHEAD_MS, MIN_MULTI_PV, MIN_THREADS, MIN_UCI_ELO,
};
use crate::tt::{TranspositionTable, DEFAULT_HASH_MB, MAX_HASH_MB, MIN_HASH_MB};
use crate::types::{Color, Square};

fn parse_position(tokens: &[&str]) -> Option<(Position, Vec<u64>)> {
    if tokens.is_empty() {
        return None;
    }

    let (mut pos, moves_idx) = if tokens[0] == "startpos" {
        let p = Position::startpos();
        let idx = tokens.iter().position(|&t| t == "moves");
        (p, idx)
    } else if tokens[0] == "fen" {
        let moves_pos = tokens.iter().position(|&t| t == "moves");
        let fen_end = moves_pos.unwrap_or(tokens.len());
        if fen_end <= 1 {
            return None;
        }
        let fen = tokens[1..fen_end].join(" ");
        let p = Position::from_fen(&fen).ok()?;
        (p, moves_pos)
    } else {
        return None;
    };

    let mut history = Vec::with_capacity(64);
    history.push(pos.hash);

    if let Some(idx) = moves_idx {
        for &move_str in &tokens[(idx + 1)..] {
            if let Some(m) = parse_uci_move(&pos, move_str) {
                pos.make_move(m);
                history.push(pos.hash);
            } else {
                eprintln!("info string illegal move ignored: {move_str}");
                break;
            }
        }
    }

    Some((pos, history))
}

#[allow(clippy::too_many_arguments)]
fn parse_go_limits(
    tokens: &[&str],
    threads: usize,
    move_overhead_ms: u64,
    multi_pv: usize,
    limit_strength: bool,
    uci_elo: u32,
    play_style: PlayStyle,
) -> SearchLimits {
    let mut limits = SearchLimits {
        threads,
        move_overhead_ms,
        multi_pv,
        limit_strength,
        uci_elo,
        play_style,
        ..Default::default()
    };
    let mut i = 0;

    while i < tokens.len() {
        match tokens[i] {
            "depth" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    limits.max_depth = val.max(1);
                    limits.depth_explicit = true;
                    i += 2;
                    continue;
                }
            }
            "nodes" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.max_nodes = Some(val);
                    i += 2;
                    continue;
                }
            }
            "movetime" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.move_time_ms = Some(val);
                    i += 2;
                    continue;
                }
            }
            "wtime" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.wtime_ms = Some(val);
                    i += 2;
                    continue;
                }
            }
            "btime" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.btime_ms = Some(val);
                    i += 2;
                    continue;
                }
            }
            "winc" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.winc_ms = val;
                    i += 2;
                    continue;
                }
            }
            "binc" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.binc_ms = val;
                    i += 2;
                    continue;
                }
            }
            "movestogo" => {
                if let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    limits.moves_to_go = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "infinite" => {
                limits.infinite = true;
            }
            _ => {}
        }
        i += 1;
    }

    limits
}

#[allow(clippy::too_many_arguments)]
fn handle_setoption(
    tokens: &[&str],
    tt: &mut Arc<TranspositionTable>,
    threads: &mut usize,
    move_overhead_ms: &mut u64,
    multi_pv: &mut usize,
    limit_strength: &mut bool,
    uci_elo: &mut u32,
    play_style: &mut PlayStyle,
    pool: &mut SearchPool,
    nnue: &mut Option<Arc<Network>>,
    eval_label: &mut String,
) {
    let name_pos = tokens.iter().position(|t| t.eq_ignore_ascii_case("name"));
    let val_pos = tokens.iter().position(|t| t.eq_ignore_ascii_case("value"));
    let Some(n_idx) = name_pos else {
        return;
    };
    let name_end = val_pos.unwrap_or(tokens.len());
    if name_end <= n_idx + 1 {
        return;
    }
    let name = tokens[(n_idx + 1)..name_end].join(" ");
    let value = val_pos
        .map(|v_idx| tokens[(v_idx + 1)..].join(" "))
        .unwrap_or_default();

    if name.eq_ignore_ascii_case("hash") {
        if let Ok(mb) = value.parse::<usize>() {
            let clamped = mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
            if let Some(table) = Arc::get_mut(tt) {
                table.resize(clamped);
            }
        }
    } else if name.eq_ignore_ascii_case("threads") {
        if let Ok(t) = value.parse::<usize>() {
            let clamped = t.clamp(MIN_THREADS, MAX_THREADS);
            *threads = clamped;
            pool.resize(clamped);
        }
    } else if name.eq_ignore_ascii_case("move overhead") {
        if let Ok(ms) = value.parse::<u64>() {
            *move_overhead_ms = ms.clamp(MIN_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS);
        }
    } else if name.eq_ignore_ascii_case("multipv") {
        if let Ok(mpv) = value.parse::<usize>() {
            *multi_pv = mpv.clamp(MIN_MULTI_PV, MAX_MULTI_PV);
        }
    } else if name.eq_ignore_ascii_case("uci_limitstrength") {
        let lower = value.trim().to_ascii_lowercase();
        if lower == "true" || lower == "1" {
            *limit_strength = true;
        } else if lower == "false" || lower == "0" {
            *limit_strength = false;
        }
    } else if name.eq_ignore_ascii_case("uci_elo") {
        if let Ok(elo) = value.parse::<u32>() {
            *uci_elo = elo.clamp(MIN_UCI_ELO, MAX_UCI_ELO);
        }
    } else if name.eq_ignore_ascii_case("playstyle") {
        if let Some(style) = PlayStyle::from_str_ci(&value) {
            if *play_style != style {
                *play_style = style;
                tt.clear();
            }
        }
    } else if name.eq_ignore_ascii_case("evalfile") {
        let trimmed = value.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("<empty>")
            || trimmed.eq_ignore_ascii_case("<embedded>")
            || trimmed.eq_ignore_ascii_case("embedded")
            || trimmed.eq_ignore_ascii_case("default")
        {
            *nnue = Some(nnue::embedded());
            *eval_label = "Embedded NNUE".to_string();
            tt.clear();
            println!("info string Using embedded NNUE network");
            let _ = io::stdout().flush();
        } else if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("classical") {
            *nnue = None;
            *eval_label = "Classical PeSTO".to_string();
            tt.clear();
            println!("info string EvalFile cleared; using classical PeSTO evaluation");
            let _ = io::stdout().flush();
        } else {
            match Network::from_file(trimmed) {
                Ok(net) => {
                    *nnue = Some(Arc::from(net));
                    *eval_label = format!("External NNUE ({trimmed})");
                    tt.clear();
                    println!("info string Loaded NNUE network from {trimmed}");
                    let _ = io::stdout().flush();
                }
                Err(err) => {
                    println!("info string Failed to load NNUE from {trimmed}: {err}");
                    let _ = io::stdout().flush();
                }
            }
        }
    }
}

fn print_board(
    pos: &Position,
    eval_label: &str,
    threads: usize,
    move_overhead_ms: u64,
    multi_pv: usize,
    limit_strength: bool,
    uci_elo: u32,
    play_style: PlayStyle,
) {
    println!();
    for rank in (0..8u8).rev() {
        print!("  {} |", rank + 1);
        for file in 0..8u8 {
            let sq = Square::new(file, rank);
            let ch = pos.mailbox[sq.index()]
                .map(|p| p.to_char())
                .unwrap_or('.');
            print!(" {ch}");
        }
        println!();
    }
    println!("    +----------------");
    println!("      a b c d e f g h");
    println!();
    println!("FEN: {}", pos.to_fen());
    println!(
        "Side: {} | Hash: {:#018x} | Eval: {} | Threads: {} | Move Overhead: {}ms | MultiPV: {} | LimitStrength: {} ({}) | Style: {}",
        match pos.side_to_move {
            Color::White => "White",
            Color::Black => "Black",
        },
        pos.hash,
        eval_label,
        threads,
        move_overhead_ms,
        multi_pv,
        limit_strength,
        uci_elo,
        play_style.as_str()
    );
    let _ = io::stdout().flush();
}

/// Runs the standard UCI protocol loop over stdin/stdout with a persistent Lazy SMP pool.
pub fn uci_loop() {
    let stdin = io::stdin();
    let mut pos = Position::from_fen(STARTPOS_FEN).expect("valid startpos FEN");
    let mut history = vec![pos.hash];
    let mut tt = Arc::new(TranspositionTable::new(DEFAULT_HASH_MB));
    let mut threads = DEFAULT_THREADS;
    let mut move_overhead_ms = DEFAULT_MOVE_OVERHEAD_MS;
    let mut multi_pv = DEFAULT_MULTI_PV;
    let mut limit_strength = false;
    let mut uci_elo = DEFAULT_UCI_ELO;
    let mut play_style = PlayStyle::Balanced;
    let mut nnue: Option<Arc<Network>> = Some(nnue::embedded());
    let mut eval_label = "Embedded NNUE".to_string();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let mut pool = SearchPool::new(threads);

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        match tokens[0] {
            "uci" => {
                println!("id name tyagas 7.0");
                println!("id author tyagas");
                println!(
                    "option name Hash type spin default {DEFAULT_HASH_MB} min {MIN_HASH_MB} max {MAX_HASH_MB}"
                );
                println!(
                    "option name Threads type spin default {DEFAULT_THREADS} min {MIN_THREADS} max {MAX_THREADS}"
                );
                println!(
                    "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min {MIN_MOVE_OVERHEAD_MS} max {MAX_MOVE_OVERHEAD_MS}"
                );
                println!(
                    "option name MultiPV type spin default {DEFAULT_MULTI_PV} min {MIN_MULTI_PV} max {MAX_MULTI_PV}"
                );
                println!("option name UCI_LimitStrength type check default false");
                println!(
                    "option name UCI_Elo type spin default {DEFAULT_UCI_ELO} min {MIN_UCI_ELO} max {MAX_UCI_ELO}"
                );
                println!(
                    "option name PlayStyle type combo default Balanced var Balanced var Aggressive var Solid var Tactical"
                );
                println!("option name EvalFile type string default <embedded>");
                println!("uciok");
                let _ = io::stdout().flush();
            }
            "isready" => {
                attacks::init();
                let _ = nnue::embedded();
                println!("readyok");
                let _ = io::stdout().flush();
            }
            "setoption" => {
                pool.stop_and_wait();
                handle_setoption(
                    &tokens[1..],
                    &mut tt,
                    &mut threads,
                    &mut move_overhead_ms,
                    &mut multi_pv,
                    &mut limit_strength,
                    &mut uci_elo,
                    &mut play_style,
                    &mut pool,
                    &mut nnue,
                    &mut eval_label,
                );
            }
            "ucinewgame" => {
                pool.stop_and_wait();
                tt.clear();
                pos = Position::startpos();
                history.clear();
                history.push(pos.hash);
            }
            "position" => {
                pool.stop_and_wait();
                attacks::init();
                if let Some((new_pos, new_hist)) = parse_position(&tokens[1..]) {
                    pos = new_pos;
                    history = new_hist;
                } else {
                    println!("info string invalid position command");
                    let _ = io::stdout().flush();
                }
            }
            "go" => {
                pool.stop_and_wait();
                attacks::init();

                if tokens.get(1) == Some(&"perft") {
                    if let Some(depth) = tokens.get(2).and_then(|s| s.parse::<u32>().ok()) {
                        let mut p = pos.clone();
                        perft::perft_divide(&mut p, depth);
                        let _ = io::stdout().flush();
                    }
                    continue;
                }

                let limits = parse_go_limits(
                    &tokens[1..],
                    threads,
                    move_overhead_ms,
                    multi_pv,
                    limit_strength,
                    uci_elo,
                    play_style,
                );
                stop_flag.store(false, Ordering::SeqCst);

                pool.start_async(
                    &pos,
                    &history,
                    Arc::clone(&tt),
                    nnue.clone(),
                    limits,
                    Arc::clone(&stop_flag),
                );
            }
            "stop" => {
                pool.stop_and_wait();
            }
            "quit" => {
                pool.stop_and_wait();
                break;
            }
            "d" => {
                print_board(
                    &pos,
                    &eval_label,
                    threads,
                    move_overhead_ms,
                    multi_pv,
                    limit_strength,
                    uci_elo,
                    play_style,
                );
            }
            _ => {}
        }
    }

    pool.stop_and_wait();
}
