use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::attacks;
use crate::eval::{self, PlayStyle};
use crate::movegen::{generate_legal_moves, generate_noisy_moves};
use crate::nnue::{AccumulatorStack, Network};
use crate::position::Position;
use crate::see;
use crate::tt::{score_from_tt, Bound, TTEntry, TranspositionTable};
use crate::types::{Color, Move, MoveList, PieceType, MAX_MOVES};

pub const MAX_PLY: usize = 128;
pub const INFINITY: i32 = 30_000;
pub const MATE_VALUE: i32 = 29_000;
pub const MATE_THRESHOLD: i32 = 28_000;

pub const DEFAULT_THREADS: usize = 1;
pub const MIN_THREADS: usize = 1;
pub const MAX_THREADS: usize = 64;

pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 25;
pub const MIN_MOVE_OVERHEAD_MS: u64 = 0;
pub const MAX_MOVE_OVERHEAD_MS: u64 = 1000;

pub const DEFAULT_MULTI_PV: usize = 1;
pub const MIN_MULTI_PV: usize = 1;
pub const MAX_MULTI_PV: usize = 10;

pub const DEFAULT_UCI_ELO: u32 = 2000;
pub const MIN_UCI_ELO: u32 = 1000;
pub const MAX_UCI_ELO: u32 = 3000;

/// Calibrated strength limiting parameters for `UCI_LimitStrength` / `UCI_Elo`.
#[derive(Copy, Clone, Debug)]
pub struct StrengthProfile {
    pub node_cap: u64,
    pub depth_cap: u32,
    pub candidate_k: usize,
    pub temperature_cp: f64,
    pub max_blunder_gap_cp: i32,
}

/// Computes calibrated search limits and softmax sampling parameters for Elo in `1000..=3000`.
pub fn strength_profile(elo: u32) -> StrengthProfile {
    let clamped = elo.clamp(MIN_UCI_ELO, MAX_UCI_ELO);
    let t = (clamped - MIN_UCI_ELO) as f64 / (MAX_UCI_ELO - MIN_UCI_ELO) as f64;
    let node_cap = (400.0 * 9_000.0_f64.powf(t)).round().max(250.0) as u64;
    let depth_cap = (2.0 + 22.0 * t).round().max(2.0) as u32;
    let candidate_k = if clamped < 1400 {
        5
    } else if clamped < 1900 {
        4
    } else if clamped < 2300 {
        3
    } else if clamped < 2600 {
        2
    } else {
        1
    };
    let temperature_cp = if clamped >= 2600 {
        0.0
    } else if clamped >= 2400 {
        4.0 * (2600 - clamped) as f64 / 200.0
    } else if clamped >= 2200 {
        4.0 + 8.0 * (2400 - clamped) as f64 / 200.0
    } else if clamped >= 1500 {
        12.0 + 58.0 * (2200 - clamped) as f64 / 700.0
    } else {
        70.0 + 90.0 * (1500 - clamped) as f64 / 500.0
    };
    let max_blunder_gap_cp = if clamped >= 2600 {
        0
    } else if clamped >= 2400 {
        80
    } else {
        (650.0 - 530.0 * ((clamped - 1000) as f64 / 1400.0)).round() as i32
    };

    StrengthProfile {
        node_cap,
        depth_cap,
        candidate_k,
        temperature_cp,
        max_blunder_gap_cp,
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn select_softmax_candidate(
    candidates: &[PvLine],
    profile: StrengthProfile,
    elo: u32,
    seed: u64,
) -> Option<&PvLine> {
    let best = candidates.first()?;
    if candidates.len() <= 1 || profile.temperature_cp <= 0.0 {
        return Some(best);
    }
    // Never miss forced mates or obvious queen blunders at 2400+ Elo.
    if elo >= 2400 && (best.score >= MATE_THRESHOLD || best.score.abs() >= 700) {
        return Some(best);
    }

    let eligible: Vec<&PvLine> = candidates
        .iter()
        .filter(|line| {
            let gap = best.score - line.score;
            gap <= profile.max_blunder_gap_cp && line.score > -MATE_THRESHOLD
        })
        .collect();
    if eligible.len() <= 1 {
        return Some(best);
    }

    let temp = profile.temperature_cp.max(1.0);
    let mut weights = Vec::with_capacity(eligible.len());
    let mut total = 0.0f64;
    for line in &eligible {
        let gap = (best.score - line.score).max(0) as f64;
        let w = (-gap / temp).exp();
        weights.push(w);
        total += w;
    }
    if total <= 0.0 || !total.is_finite() {
        return Some(best);
    }

    let r = (splitmix64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
    let mut target = r * total;
    for (line, w) in eligible.iter().zip(weights.iter()) {
        target -= *w;
        if target <= 0.0 {
            return Some(*line);
        }
    }
    Some(best)
}

const TIME_CHECK_MASK: u64 = 1023;
const DEFAULT_MAX_DEPTH: u32 = 64;
const MAX_HISTORY: i32 = 16_384;
const MAX_CAP_HISTORY: i32 = 16_384;
const CONT_HIST_STRIDE: usize = 12 * 64;
const PAWN_CORR_SIZE: usize = 16_384;
const PAWN_CORR_MASK: usize = PAWN_CORR_SIZE - 1;
const PAWN_CORR_GRAIN: i32 = 256;
const PAWN_CORR_LIMIT: i32 = 16_384;
const ASPIRATION_MIN_DEPTH: u32 = 4;
const ASPIRATION_WINDOW: i32 = 14;
const ASPIRATION_MAX_DELTA: i32 = 500;

const MVV_LVA_VALUES: [i32; 6] = [1, 2, 3, 4, 5, 6];

static LMR_TABLE: OnceLock<[[u32; 64]; 64]> = OnceLock::new();

fn lmr_table() -> &'static [[u32; 64]; 64] {
    LMR_TABLE.get_or_init(|| {
        let mut table = [[0u32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let mut r = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.15) as u32;
                if d >= 3 && m >= 3 && r == 0 {
                    r = 1;
                }
                table[d][m] = r;
            }
        }
        table
    })
}

#[inline(always)]
fn piece_12(color: Color, pt: PieceType) -> usize {
    color.index() * 6 + pt.index()
}

#[inline(always)]
fn lmr_reduction(depth: u32, moves_searched: usize) -> u32 {
    let d = (depth as usize).min(63);
    let m = moves_searched.min(63);
    lmr_table()[d][m]
}

#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub max_depth: u32,
    pub depth_explicit: bool,
    pub soft_nodes: Option<u64>,
    pub max_nodes: Option<u64>,
    pub move_time_ms: Option<u64>,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: u64,
    pub binc_ms: u64,
    pub moves_to_go: Option<u32>,
    pub infinite: bool,
    pub threads: usize,
    pub move_overhead_ms: u64,
    pub multi_pv: usize,
    pub limit_strength: bool,
    pub uci_elo: u32,
    pub play_style: PlayStyle,
}

impl Default for SearchLimits {
    fn default() -> Self {
        SearchLimits {
            max_depth: DEFAULT_MAX_DEPTH,
            depth_explicit: false,
            soft_nodes: None,
            max_nodes: None,
            move_time_ms: None,
            wtime_ms: None,
            btime_ms: None,
            winc_ms: 0,
            binc_ms: 0,
            moves_to_go: None,
            infinite: false,
            threads: DEFAULT_THREADS,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            multi_pv: DEFAULT_MULTI_PV,
            limit_strength: false,
            uci_elo: DEFAULT_UCI_ELO,
            play_style: PlayStyle::Balanced,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PvLine {
    pub score: i32,
    pub seldepth: u32,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub pv: Vec<Move>,
    pub multi_pvs: Vec<PvLine>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TimeBudget {
    pub soft_ms: Option<u64>,
    pub hard_ms: Option<u64>,
    pub is_sudden_death_low: bool,
    pub is_clock_game: bool,
}

/// Computes adaptive soft and hard search time limits, honoring `move_overhead_ms`
/// and conservative sudden-death (`inc == 0`) pacing for 1+0 / 20+0 games.
pub fn compute_time_budget(
    limits: &SearchLimits,
    side: Color,
    fullmove_number: u16,
) -> TimeBudget {
    if limits.infinite {
        return TimeBudget {
            soft_ms: None,
            hard_ms: None,
            is_sudden_death_low: false,
            is_clock_game: false,
        };
    }

    let overhead = limits
        .move_overhead_ms
        .clamp(MIN_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS);

    if let Some(mt) = limits.move_time_ms {
        let deduct = overhead.min(mt / 2);
        let hard = mt.saturating_sub(deduct).max(1);
        return TimeBudget {
            soft_ms: Some(hard),
            hard_ms: Some(hard),
            is_sudden_death_low: false,
            is_clock_game: false,
        };
    }

    let (our_time, our_inc) = match side {
        Color::White => (limits.wtime_ms, limits.winc_ms),
        Color::Black => (limits.btime_ms, limits.binc_ms),
    };

    if let Some(t) = our_time {
        let usable = t.saturating_sub(overhead);
        if usable <= 5 {
            return TimeBudget {
                soft_ms: Some(1),
                hard_ms: Some(1),
                is_sudden_death_low: true,
                is_clock_game: true,
            };
        }

        let fm = fullmove_number.max(1) as u64;

        if our_inc == 0 {
            // Ultra-fast panic mode below 2 seconds remaining with no increment.
            if t < 2_000 {
                let (soft, hard) = if t < 300 {
                    (1, (usable / 25).clamp(1, 8))
                } else if t < 1_000 {
                    let s = (usable / 55).max(1);
                    let h = (usable / 20).clamp(s, 35).min(usable);
                    (s, h)
                } else {
                    let s = (usable / 48).max(1);
                    let h = (usable / 16).clamp(s, 75).min(usable);
                    (s, h)
                };
                return TimeBudget {
                    soft_ms: Some(soft),
                    hard_ms: Some(hard),
                    is_sudden_death_low: true,
                    is_clock_game: true,
                };
            }

            // Conservative sudden-death pacing: ~45-52 moves early, gradually tapering.
            let default_mtg = if fm <= 15 {
                52 - fm / 2
            } else if fm <= 40 {
                45 - ((fm - 15) * 9) / 25
            } else {
                32
            };
            let mtg = limits.moves_to_go.map(|m| m.max(1) as u64).unwrap_or(default_mtg);
            let base = usable / mtg;
            let soft = (base * 60 / 100).min(usable / 12).max(1);
            let hard = (base * 2).min(usable / 6).max(soft).min(usable);
            return TimeBudget {
                soft_ms: Some(soft),
                hard_ms: Some(hard),
                is_sudden_death_low: false,
                is_clock_game: true,
            };
        }

        // Increment time control.
        let default_mtg = if fm <= 15 {
            34
        } else if fm <= 40 {
            28
        } else {
            22
        };
        let mtg = limits.moves_to_go.map(|m| m.max(1) as u64).unwrap_or(default_mtg);
        let base = usable / mtg + (our_inc * 3) / 4;
        let (soft, hard) = if t < 2_000 && our_inc < 200 {
            let s = base.min(usable / 10 + our_inc / 2).max(1);
            let h = (base * 2).min(usable / 4 + our_inc / 2).max(s).min(usable);
            (s, h)
        } else {
            let s = (base * 65 / 100).min(usable / 3).max(1);
            let h = (base * 2).min(usable / 2).max(s).min(usable);
            (s, h)
        };
        return TimeBudget {
            soft_ms: Some(soft),
            hard_ms: Some(hard),
            is_sudden_death_low: false,
            is_clock_game: true,
        };
    }

    TimeBudget {
        soft_ms: None,
        hard_ms: None,
        is_sudden_death_low: false,
        is_clock_game: false,
    }
}

/// Reusable per-worker buffers kept alive across moves inside `SearchPool`.
struct WorkerScratch {
    pv_table: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    prev_pv: Vec<Move>,
    killers: [[Move; 2]; MAX_PLY],
    history_table: Box<[[[i32; 64]; 64]; 2]>,
    capture_history: Box<[[[i16; 6]; 64]; 12]>,
    cont_history: Box<[i16]>,
    moved_piece: [Option<(usize, usize)>; MAX_PLY],
    double_extensions: [u8; MAX_PLY],
    pawn_corr: Box<[[i16; PAWN_CORR_SIZE]; 2]>,
    non_pawn_corr: Box<[[[i16; PAWN_CORR_SIZE]; 2]; 2]>,
    minor_corr: Box<[[i16; PAWN_CORR_SIZE]; 2]>,
    history: Vec<u64>,
    static_eval: [i32; MAX_PLY],
    acc_stack: Option<AccumulatorStack>,
}

impl WorkerScratch {
    fn new() -> Self {
        WorkerScratch {
            pv_table: Box::new([[Move(0); MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            prev_pv: Vec::with_capacity(MAX_PLY),
            killers: [[Move(0); 2]; MAX_PLY],
            history_table: Box::new([[[0i32; 64]; 64]; 2]),
            capture_history: Box::new([[[0i16; 6]; 64]; 12]),
            cont_history: vec![0i16; CONT_HIST_STRIDE * CONT_HIST_STRIDE].into_boxed_slice(),
            moved_piece: [None; MAX_PLY],
            double_extensions: [0u8; MAX_PLY],
            pawn_corr: Box::new([[0i16; PAWN_CORR_SIZE]; 2]),
            non_pawn_corr: Box::new([[[0i16; PAWN_CORR_SIZE]; 2]; 2]),
            minor_corr: Box::new([[0i16; PAWN_CORR_SIZE]; 2]),
            history: Vec::with_capacity(256),
            static_eval: [INFINITY; MAX_PLY],
            acc_stack: None,
        }
    }

    fn clear_tables(&mut self, clear_corr: bool) {
        for side in self.history_table.iter_mut() {
            for from in side.iter_mut() {
                from.fill(0);
            }
        }
        for p in self.capture_history.iter_mut() {
            for to in p.iter_mut() {
                to.fill(0);
            }
        }
        self.cont_history.fill(0);
        if clear_corr {
            for side in self.pawn_corr.iter_mut() {
                side.fill(0);
            }
            for stm in self.non_pawn_corr.iter_mut() {
                for color in stm.iter_mut() {
                    color.fill(0);
                }
            }
            for side in self.minor_corr.iter_mut() {
                side.fill(0);
            }
        }
    }

    fn prepare_datagen(
        &mut self,
        pos: &Position,
        history: &[u64],
        nnue: Option<&Network>,
        new_game: bool,
    ) {
        self.pv_len.fill(0);
        self.prev_pv.clear();
        self.killers = [[Move(0); 2]; MAX_PLY];
        self.moved_piece = [None; MAX_PLY];
        self.double_extensions.fill(0);
        self.static_eval.fill(INFINITY);
        if new_game {
            self.clear_tables(true);
        }
        self.history.clear();
        self.history.extend_from_slice(history);
        if self.history.last().copied() != Some(pos.hash) {
            self.history.push(pos.hash);
        }
        match nnue {
            Some(net) => {
                if let Some(acc) = self.acc_stack.as_mut() {
                    acc.reset(pos, net);
                } else {
                    self.acc_stack = Some(AccumulatorStack::new(pos, net, MAX_PLY + 4));
                }
            }
            None => {
                self.acc_stack = None;
            }
        }
    }

    fn prepare(&mut self, pos: &Position, history: &[u64], nnue: Option<&Network>) {
        self.pv_len.fill(0);
        self.prev_pv.clear();
        self.killers = [[Move(0); 2]; MAX_PLY];
        self.moved_piece = [None; MAX_PLY];
        self.double_extensions.fill(0);
        self.static_eval.fill(INFINITY);
        self.clear_tables(history.len() <= 2);
        self.history.clear();
        self.history.extend_from_slice(history);
        if self.history.last().copied() != Some(pos.hash) {
            self.history.push(pos.hash);
        }
        match nnue {
            Some(net) => {
                if let Some(acc) = self.acc_stack.as_mut() {
                    acc.reset(pos, net);
                } else {
                    self.acc_stack = Some(AccumulatorStack::new(pos, net, MAX_PLY + 4));
                }
            }
            None => {
                self.acc_stack = None;
            }
        }
    }
}

struct Searcher<'a> {
    tt: &'a TranspositionTable,
    nnue: Option<&'a Network>,
    scratch: &'a mut WorkerScratch,
    thread_id: usize,
    is_main: bool,
    nodes: u64,
    unflushed_nodes: u64,
    shared_nodes: &'a AtomicU64,
    start_time: Instant,
    hard_limit_ms: Option<u64>,
    max_nodes: Option<u64>,
    stop_flag: &'a AtomicBool,
    search_stop: &'a AtomicBool,
    aborted: bool,
    allow_abort: bool,
    root_depth: u32,
    seldepth: usize,
    follow_pv: bool,
    excluded_root: [Move; MAX_MULTI_PV],
    excluded_root_len: usize,
    play_style: PlayStyle,
    root_color: Color,
}

impl<'a> Searcher<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tt: &'a TranspositionTable,
        nnue: Option<&'a Network>,
        scratch: &'a mut WorkerScratch,
        thread_id: usize,
        is_main: bool,
        shared_nodes: &'a AtomicU64,
        start_time: Instant,
        hard_limit_ms: Option<u64>,
        max_nodes: Option<u64>,
        stop_flag: &'a AtomicBool,
        search_stop: &'a AtomicBool,
        play_style: PlayStyle,
        root_color: Color,
    ) -> Searcher<'a> {
        Searcher {
            tt,
            nnue,
            scratch,
            thread_id,
            is_main,
            nodes: 0,
            unflushed_nodes: 0,
            shared_nodes,
            start_time,
            hard_limit_ms,
            max_nodes,
            stop_flag,
            search_stop,
            aborted: false,
            allow_abort: false,
            root_depth: 1,
            seldepth: 0,
            follow_pv: false,
            excluded_root: [Move(0); MAX_MULTI_PV],
            excluded_root_len: 0,
            play_style,
            root_color,
        }
    }

    #[inline(always)]
    fn is_root_excluded(&self, m: Move) -> bool {
        for i in 0..self.excluded_root_len {
            if self.excluded_root[i] == m {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn elapsed_ms(&self) -> u64 {
        self.start_time.elapsed().as_millis() as u64
    }

    #[inline(always)]
    fn flush_nodes(&mut self) {
        if self.unflushed_nodes > 0 {
            self.shared_nodes
                .fetch_add(self.unflushed_nodes, Ordering::Relaxed);
            self.unflushed_nodes = 0;
        }
    }

    #[inline(always)]
    fn total_nodes(&self) -> u64 {
        self.shared_nodes.load(Ordering::Relaxed) + self.unflushed_nodes
    }

    #[inline(always)]
    fn evaluate_raw(&self, pos: &Position) -> i32 {
        match (self.nnue, self.scratch.acc_stack.as_ref()) {
            (Some(net), Some(acc)) => {
                let bucket = crate::nnue::output_bucket(pos.all_occupancy.count());
                net.evaluate(acc.current(), pos.side_to_move, bucket)
            }
            _ => eval::evaluate(pos),
        }
    }

    #[inline(always)]
    fn evaluate(&self, pos: &Position) -> i32 {
        let raw = self.evaluate_raw(pos);
        let adjusted = if self.play_style == PlayStyle::Balanced {
            let us = pos.side_to_move.index();
            let pawn_c = self.scratch.pawn_corr[us][(pos.pawn_key as usize) & PAWN_CORR_MASK] as i32;
            let w_np_c = self.scratch.non_pawn_corr[us][0]
                [(pos.non_pawn_key[0] as usize) & PAWN_CORR_MASK] as i32;
            let b_np_c = self.scratch.non_pawn_corr[us][1]
                [(pos.non_pawn_key[1] as usize) & PAWN_CORR_MASK] as i32;
            let minor_c =
                self.scratch.minor_corr[us][(pos.minor_key as usize) & PAWN_CORR_MASK] as i32;
            let corr = ((pawn_c * 4 + (w_np_c + b_np_c) * 3 + minor_c * 2)
                / (12 * PAWN_CORR_GRAIN))
                .clamp(-80, 80);
            raw + corr
        } else {
            raw + eval::style_adjustment(pos, self.play_style, self.root_color)
        };
        adjusted.clamp(-MATE_THRESHOLD + 100, MATE_THRESHOLD - 100)
    }

    #[inline(always)]
    fn update_corr_entry(entry: &mut i16, bonus: i32) {
        let cur = *entry as i32;
        let updated =
            (cur + bonus - (cur * bonus.abs()) / PAWN_CORR_LIMIT).clamp(-PAWN_CORR_LIMIT, PAWN_CORR_LIMIT);
        *entry = updated as i16;
    }

    #[inline(always)]
    fn update_corr_history(&mut self, pos: &Position, depth: u32, diff: i32) {
        let weight = ((depth + 1) as i32).min(16);
        let bonus = (diff.clamp(-256, 256) * weight).clamp(-2048, 2048);
        let us = pos.side_to_move.index();
        Self::update_corr_entry(
            &mut self.scratch.pawn_corr[us][(pos.pawn_key as usize) & PAWN_CORR_MASK],
            bonus,
        );
        Self::update_corr_entry(
            &mut self.scratch.non_pawn_corr[us][0]
                [(pos.non_pawn_key[0] as usize) & PAWN_CORR_MASK],
            bonus,
        );
        Self::update_corr_entry(
            &mut self.scratch.non_pawn_corr[us][1]
                [(pos.non_pawn_key[1] as usize) & PAWN_CORR_MASK],
            bonus,
        );
        Self::update_corr_entry(
            &mut self.scratch.minor_corr[us][(pos.minor_key as usize) & PAWN_CORR_MASK],
            bonus,
        );
    }

    #[inline(always)]
    fn capture_victim_pt(pos: &Position, m: Move) -> PieceType {
        if m.is_en_passant() {
            PieceType::Pawn
        } else {
            pos.mailbox[m.to().index()]
                .map(|p| p.piece_type())
                .unwrap_or(PieceType::Pawn)
        }
    }

    #[inline(always)]
    fn update_capture_history(&mut self, p12: usize, to_sq: usize, victim_pt: usize, bonus: i32) {
        let entry = &mut self.scratch.capture_history[p12][to_sq][victim_pt];
        let cur = *entry as i32;
        let updated =
            (cur + bonus - (cur * bonus.abs()) / MAX_CAP_HISTORY).clamp(-MAX_CAP_HISTORY, MAX_CAP_HISTORY);
        *entry = updated as i16;
    }

    #[inline(always)]
    fn draw_score(&self, pos: &Position) -> i32 {
        if self.play_style == PlayStyle::Balanced {
            0
        } else {
            let c = eval::contempt_cp(self.play_style);
            if pos.side_to_move == self.root_color {
                -c
            } else {
                c
            }
        }
    }

    #[inline(always)]
    fn check_limits(&mut self) {
        self.flush_nodes();

        if self.stop_flag.load(Ordering::Relaxed) || self.search_stop.load(Ordering::Relaxed) {
            self.aborted = true;
            return;
        }
        if !self.is_main || !self.allow_abort {
            return;
        }
        if let Some(max_nodes) = self.max_nodes {
            if self.shared_nodes.load(Ordering::Relaxed) >= max_nodes {
                self.aborted = true;
                self.search_stop.store(true, Ordering::Relaxed);
                return;
            }
        }
        if let Some(hard_ms) = self.hard_limit_ms {
            if self.elapsed_ms() >= hard_ms {
                self.aborted = true;
                self.search_stop.store(true, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    fn is_draw(&self, pos: &Position) -> bool {
        if eval::is_insufficient_material(pos) {
            return true;
        }

        let len = self.scratch.history.len();
        if len < 3 {
            return false;
        }

        let max_back = (pos.halfmove_clock as usize).min(len - 1);
        let stop_idx = len - 1 - max_back;
        let mut idx = len - 3;
        loop {
            if self.scratch.history[idx] == pos.hash {
                return true;
            }
            if idx < stop_idx + 2 {
                break;
            }
            idx -= 2;
        }

        false
    }

    #[inline(always)]
    fn update_killer(&mut self, ply: usize, m: Move) {
        if ply < MAX_PLY && self.scratch.killers[ply][0] != m {
            self.scratch.killers[ply][1] = self.scratch.killers[ply][0];
            self.scratch.killers[ply][0] = m;
        }
    }

    #[inline(always)]
    fn update_history(&mut self, color: Color, m: Move, bonus: i32) {
        let entry =
            &mut self.scratch.history_table[color.index()][m.from().index()][m.to().index()];
        *entry += bonus - (*entry * bonus.abs()) / MAX_HISTORY;
    }

    #[inline(always)]
    fn cont_hist_score(&self, ply: usize, p12: usize, to_sq: usize) -> i32 {
        let cur_idx = p12 * 64 + to_sq;
        let mut score = 0i32;
        if ply >= 1 {
            if let Some((prev_p12, prev_to)) = self.scratch.moved_piece[ply - 1] {
                let prev_idx = prev_p12 * 64 + prev_to;
                score += self.scratch.cont_history[prev_idx * CONT_HIST_STRIDE + cur_idx] as i32;
            }
        }
        if ply >= 2 {
            if let Some((prev_p12, prev_to)) = self.scratch.moved_piece[ply - 2] {
                let prev_idx = prev_p12 * 64 + prev_to;
                score += self.scratch.cont_history[prev_idx * CONT_HIST_STRIDE + cur_idx] as i32;
            }
        }
        if ply >= 4 {
            if let Some((prev_p12, prev_to)) = self.scratch.moved_piece[ply - 4] {
                let prev_idx = prev_p12 * 64 + prev_to;
                score +=
                    self.scratch.cont_history[prev_idx * CONT_HIST_STRIDE + cur_idx] as i32 / 2;
            }
        }
        score
    }

    #[inline(always)]
    fn update_cont_hist(&mut self, ply: usize, p12: usize, to_sq: usize, bonus: i32) {
        let cur_idx = p12 * 64 + to_sq;
        if ply >= 1 {
            if let Some((prev_p12, prev_to)) = self.scratch.moved_piece[ply - 1] {
                let prev_idx = prev_p12 * 64 + prev_to;
                let entry = &mut self.scratch.cont_history[prev_idx * CONT_HIST_STRIDE + cur_idx];
                let cur = *entry as i32;
                let updated = cur + bonus - (cur * bonus.abs()) / MAX_HISTORY;
                *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
            }
        }
        if ply >= 2 {
            if let Some((prev_p12, prev_to)) = self.scratch.moved_piece[ply - 2] {
                let prev_idx = prev_p12 * 64 + prev_to;
                let entry = &mut self.scratch.cont_history[prev_idx * CONT_HIST_STRIDE + cur_idx];
                let cur = *entry as i32;
                let updated = cur + bonus - (cur * bonus.abs()) / MAX_HISTORY;
                *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
            }
        }
        if ply >= 4 {
            if let Some((prev_p12, prev_to)) = self.scratch.moved_piece[ply - 4] {
                let prev_idx = prev_p12 * 64 + prev_to;
                let entry = &mut self.scratch.cont_history[prev_idx * CONT_HIST_STRIDE + cur_idx];
                let cur = *entry as i32;
                let b4 = bonus / 2;
                let updated = cur + b4 - (cur * b4.abs()) / MAX_HISTORY;
                *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
            }
        }
    }

    #[inline(always)]
    fn score_moves(
        &mut self,
        pos: &Position,
        moves: &[Move],
        scores: &mut [i32; MAX_MOVES],
        ply: usize,
        tt_move: Option<Move>,
    ) {
        let pv_move = if self.follow_pv {
            self.scratch.prev_pv.get(ply).copied()
        } else {
            None
        };
        let killer0 = if ply < MAX_PLY {
            self.scratch.killers[ply][0]
        } else {
            Move(0)
        };
        let killer1 = if ply < MAX_PLY {
            self.scratch.killers[ply][1]
        } else {
            Move(0)
        };
        let us_idx = pos.side_to_move.index();

        let mut pv_found = false;
        for (i, &m) in moves.iter().enumerate() {
            if Some(m) == pv_move {
                pv_found = true;
            }

            if Some(m) == tt_move {
                scores[i] = 2_000_000;
                continue;
            }

            if Some(m) == pv_move {
                scores[i] = 1_500_000;
                continue;
            }

            if m.is_capture() || m.is_promotion() {
                let mut mvv_lva = 0i32;
                let mut cap_hist = 0i32;
                if m.is_capture() {
                    let victim_pt = Self::capture_victim_pt(pos, m);
                    let attacker_piece = pos.mailbox[m.from().index()];
                    let attacker_pt = attacker_piece
                        .map(|p| p.piece_type())
                        .unwrap_or(PieceType::Pawn);
                    mvv_lva += 100_000 + MVV_LVA_VALUES[victim_pt.index()] * 1024
                        - MVV_LVA_VALUES[attacker_pt.index()] * 64;
                    if let Some(ap) = attacker_piece {
                        let p12 = piece_12(ap.color(), ap.piece_type());
                        cap_hist = self.scratch.capture_history[p12][m.to().index()]
                            [victim_pt.index()] as i32;
                    }
                    mvv_lva += cap_hist / 32;
                }
                if let Some(promo_pt) = m.promotion_piece() {
                    mvv_lva += 80_000 + MVV_LVA_VALUES[promo_pt.index()] * 1024;
                }
                // Good/equal captures (SEE >= 0) above killers; losing captures below quiets.
                if m.is_promotion() || see::see(pos, m, 0) {
                    scores[i] = 1_000_000 + mvv_lva;
                } else {
                    scores[i] = -1_000_000 + mvv_lva;
                }
            } else if m == killer0 && killer0.0 != 0 {
                scores[i] = 900_000;
            } else if m == killer1 && killer1.0 != 0 {
                scores[i] = 800_000;
            } else {
                let mut h = self.scratch.history_table[us_idx][m.from().index()][m.to().index()];
                if let Some(piece) = pos.mailbox[m.from().index()] {
                    h += self.cont_hist_score(
                        ply,
                        piece_12(piece.color(), piece.piece_type()),
                        m.to().index(),
                    );
                }
                scores[i] = h;
            }
        }

        if !pv_found {
            self.follow_pv = false;
        }
    }

    #[inline(always)]
    fn pick_next_move(
        moves: &mut [Move],
        scores: &mut [i32; MAX_MOVES],
        start: usize,
    ) -> Move {
        let mut best_idx = start;
        let mut best_score = scores[start];
        for i in (start + 1)..moves.len() {
            if scores[i] > best_score {
                best_score = scores[i];
                best_idx = i;
            }
        }
        moves.swap(start, best_idx);
        scores.swap(start, best_idx);
        moves[start]
    }

    fn quiescence(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if (self.nodes & TIME_CHECK_MASK) == 0 {
            self.check_limits();
            if self.aborted {
                return 0;
            }
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluate(pos);
        }

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        // Transposition table probe in quiescence
        let mut tt_move = None;
        if let Some(entry) = self.tt.probe(pos.hash) {
            if entry.best_move != 0 {
                tt_move = Some(entry.best_move());
            }
            if !is_pv {
                let tt_score = score_from_tt(entry.score, ply);
                match entry.bound() {
                    Bound::Exact => return tt_score,
                    Bound::Lower if tt_score >= beta => return tt_score,
                    Bound::Upper if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }

        self.nodes += 1;
        self.unflushed_nodes += 1;

        let tables = attacks::tables();
        let in_check = pos.in_check(tables);
        let mut move_list = MoveList::new();
        let mut best_score;
        let mut best_move = Move(0);

        if in_check {
            generate_legal_moves(pos, &mut move_list);
            if move_list.is_empty() {
                let mate_score = -MATE_VALUE + ply as i32;
                self.tt
                    .store(pos.hash, Move(0), mate_score, 0, Bound::Exact, ply);
                return mate_score;
            }
            best_score = -INFINITY;
        } else {
            let stand_pat = self.evaluate(pos);
            if stand_pat >= beta {
                self.tt
                    .store(pos.hash, Move(0), stand_pat, 0, Bound::Lower, ply);
                return beta;
            }
            best_score = stand_pat;
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            generate_noisy_moves(pos, &mut move_list);
        }

        let len = move_list.len();
        if len == 0 {
            return best_score;
        }

        let mut moves = [Move(0); MAX_MOVES];
        moves[..len].copy_from_slice(move_list.as_slice());
        let mut scores = [0i32; MAX_MOVES];

        let saved_follow = self.follow_pv;
        self.follow_pv = false;
        self.score_moves(pos, &moves[..len], &mut scores, ply, tt_move);
        self.follow_pv = saved_follow;

        for i in 0..len {
            let m = Self::pick_next_move(&mut moves[..len], &mut scores, i);
            // Quiescence SEE pruning: skip losing captures when not in check (keep queen promos).
            if !in_check
                && m.promotion_piece() != Some(PieceType::Queen)
                && !see::see(pos, m, 0)
            {
                continue;
            }
            if let (Some(net), Some(acc)) = (self.nnue, self.scratch.acc_stack.as_mut()) {
                acc.push_move(pos, m, net);
            }
            let undo = pos.make_move(m);
            let score = -self.quiescence(pos, -beta, -alpha, ply + 1);
            pos.unmake_move(m, undo);
            if let Some(acc) = self.scratch.acc_stack.as_mut() {
                acc.pop();
            }

            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = m;
            }
            if score >= beta {
                self.tt.store(pos.hash, m, beta, 0, Bound::Lower, ply);
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }

        let bound = if alpha > orig_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt
            .store(pos.hash, best_move, best_score, 0, bound, ply);
        alpha
    }

    fn negamax(
        &mut self,
        pos: &mut Position,
        mut depth: u32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        allow_null: bool,
        excluded_move: Move,
    ) -> i32 {
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if (self.nodes & TIME_CHECK_MASK) == 0 {
            self.check_limits();
            if self.aborted {
                return 0;
            }
        }

        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;
        let in_singular = excluded_move.0 != 0;

        if ply >= MAX_PLY - 1 {
            return self.evaluate(pos);
        }

        if ply < MAX_PLY {
            self.scratch.double_extensions[ply] = if ply > 0 {
                self.scratch.double_extensions[ply - 1]
            } else {
                0
            };
        }

        if !is_root && self.is_draw(pos) {
            self.scratch.pv_len[ply] = ply;
            return self.draw_score(pos);
        }

        let tables = attacks::tables();
        let in_check = pos.in_check(tables);

        // Check extension
        if !in_singular && in_check && !is_root && (ply as u32) < (self.root_depth * 2).max(16) {
            depth += 1;
        }

        if depth == 0 {
            self.scratch.pv_len[ply] = ply;
            return self.quiescence(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        self.unflushed_nodes += 1;
        self.scratch.pv_len[ply] = ply;

        let orig_alpha = alpha;

        // Transposition table probe (skipped during singular verification search)
        let mut tt_entry: Option<TTEntry> = None;
        let mut tt_move = None;
        if !in_singular {
            if let Some(entry) = self.tt.probe(pos.hash) {
                tt_entry = Some(entry);
                if entry.best_move != 0 {
                    tt_move = Some(entry.best_move());
                }
                if !is_pv && (entry.depth as u32) >= depth {
                    let tt_score = score_from_tt(entry.score, ply);
                    match entry.bound() {
                        Bound::Exact => return tt_score,
                        Bound::Lower if tt_score >= beta => return tt_score,
                        Bound::Upper if tt_score <= alpha => return tt_score,
                        _ => {}
                    }
                }
            }
        }

        // Compute static eval once for Improving, RFP, NMP, ProbCut, and Pawn Corr History.
        let static_eval = if in_check {
            INFINITY
        } else {
            self.evaluate(pos)
        };
        if ply < MAX_PLY && !in_singular {
            self.scratch.static_eval[ply] = static_eval;
        }
        let improving = !in_check
            && ((ply >= 2
                && self.scratch.static_eval[ply - 2] != INFINITY
                && static_eval > self.scratch.static_eval[ply - 2])
                || (ply >= 4
                    && self.scratch.static_eval[ply - 4] != INFINITY
                    && static_eval > self.scratch.static_eval[ply - 4]));

        // Reverse Futility Pruning (RFP / Static Null Move Pruning)
        if !is_pv
            && !in_check
            && !in_singular
            && depth <= 7
            && beta.abs() < MATE_THRESHOLD
        {
            let margin = if improving {
                85 * depth as i32
            } else {
                65 * depth as i32
            };
            if static_eval - margin >= beta {
                return static_eval;
            }
        }

        // Internal Iterative Reduction (IIR)
        if depth >= 4 && tt_move.is_none() && !in_check && !in_singular {
            depth -= 1;
        }

        // Null Move Pruning (NMP)
        if !is_pv
            && !in_check
            && !in_singular
            && allow_null
            && depth >= 3
            && pos.has_non_pawn_material(pos.side_to_move)
            && static_eval >= beta
        {
            let r = 2 + depth / 3;
            let next_depth = depth.saturating_sub(1 + r);
            if ply < MAX_PLY {
                self.scratch.moved_piece[ply] = None;
            }
            let null_undo = pos.make_null_move();
            self.scratch.history.push(pos.hash);
            let score = -self.negamax(pos, next_depth, -beta, -beta + 1, ply + 1, false, Move(0));
            self.scratch.history.pop();
            pos.unmake_null_move(null_undo);

            if self.aborted {
                return 0;
            }
            if score >= beta {
                return if score >= MATE_THRESHOLD {
                    beta
                } else {
                    score
                };
            }
        }

        // ProbCut: at non-PV nodes depth >= 5, verify good captures at reduced depth against raised beta.
        if !is_pv
            && !in_check
            && !in_singular
            && depth >= 5
            && beta.abs() < MATE_THRESHOLD - 100
        {
            let pc_beta = (beta + 200 - if improving { 40 } else { 0 }).min(MATE_THRESHOLD - 1);
            let tt_ok = match tt_entry {
                None => true,
                Some(e) => {
                    (e.depth as u32) < depth - 3 || score_from_tt(e.score, ply) >= pc_beta
                }
            };
            if tt_ok && pc_beta > beta {
                let pc_depth = depth - 4;
                let see_thresh = (pc_beta - static_eval).max(1);
                let mut pc_moves = MoveList::new();
                generate_noisy_moves(pos, &mut pc_moves);
                let pc_len = pc_moves.len();
                if pc_len > 0 {
                    let mut p_arr = [Move(0); MAX_MOVES];
                    p_arr[..pc_len].copy_from_slice(pc_moves.as_slice());
                    let mut p_scores = [0i32; MAX_MOVES];
                    let saved_follow = self.follow_pv;
                    self.follow_pv = false;
                    self.score_moves(pos, &p_arr[..pc_len], &mut p_scores, ply, tt_move);
                    self.follow_pv = saved_follow;

                    for i in 0..pc_len {
                        let m = Self::pick_next_move(&mut p_arr[..pc_len], &mut p_scores, i);
                        if !see::see(pos, m, see_thresh) {
                            continue;
                        }
                        if let Some(piece) = pos.mailbox[m.from().index()] {
                            if ply < MAX_PLY {
                                self.scratch.moved_piece[ply] = Some((
                                    piece_12(piece.color(), piece.piece_type()),
                                    m.to().index(),
                                ));
                            }
                        }
                        if let (Some(net), Some(acc)) = (self.nnue, self.scratch.acc_stack.as_mut())
                        {
                            acc.push_move(pos, m, net);
                        }
                        let undo = pos.make_move(m);
                        self.scratch.history.push(pos.hash);

                        let mut pc_score =
                            -self.quiescence(pos, -pc_beta, -pc_beta + 1, ply + 1);
                        if !self.aborted && pc_score >= pc_beta && pc_depth > 0 {
                            pc_score = -self.negamax(
                                pos,
                                pc_depth,
                                -pc_beta,
                                -pc_beta + 1,
                                ply + 1,
                                true,
                                Move(0),
                            );
                        }

                        self.scratch.history.pop();
                        pos.unmake_move(m, undo);
                        if let Some(acc) = self.scratch.acc_stack.as_mut() {
                            acc.pop();
                        }

                        if self.aborted {
                            return 0;
                        }
                        if pc_score >= pc_beta {
                            self.tt
                                .store(pos.hash, m, pc_score, pc_depth + 1, Bound::Lower, ply);
                            return pc_score;
                        }
                    }
                }
            }
        }

        let mut move_list = MoveList::new();
        generate_legal_moves(pos, &mut move_list);

        let len = move_list.len();
        if len == 0 {
            return if in_check {
                -MATE_VALUE + ply as i32
            } else {
                0
            };
        }

        // Check 50-move rule after checkmate detection so mate on move 100 still scores as mate.
        if !is_root && pos.halfmove_clock >= 100 {
            return self.draw_score(pos);
        }

        let mut moves = [Move(0); MAX_MOVES];
        moves[..len].copy_from_slice(move_list.as_slice());
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(pos, &moves[..len], &mut scores, ply, tt_move);

        let killer0 = if ply < MAX_PLY {
            self.scratch.killers[ply][0]
        } else {
            Move(0)
        };
        let killer1 = if ply < MAX_PLY {
            self.scratch.killers[ply][1]
        } else {
            Move(0)
        };

        let has_root_exclusions = is_root && self.excluded_root_len > 0;
        let us = pos.side_to_move;
        let us_idx = us.index();
        let lmr_move_threshold = 3 + (self.thread_id & 1);
        let mut best_move = Move(0);
        let mut best_score = -INFINITY;
        let mut quiets_tried = [Move(0); MAX_MOVES];
        let mut quiets_tried_p12 = [0u8; MAX_MOVES];
        let mut quiets_count = 0usize;
        let mut captures_tried = [Move(0); MAX_MOVES];
        let mut captures_tried_p12 = [0u8; MAX_MOVES];
        let mut captures_tried_victim = [0u8; MAX_MOVES];
        let mut captures_count = 0usize;
        let mut searched_count = 0usize;

        for moves_searched in 0..len {
            let m = Self::pick_next_move(&mut moves[..len], &mut scores, moves_searched);
            if in_singular && m == excluded_move {
                continue;
            }
            if has_root_exclusions && self.is_root_excluded(m) {
                continue;
            }
            let is_quiet = !m.is_capture() && !m.is_promotion();
            let p12 = pos.mailbox[m.from().index()]
                .map(|p| piece_12(p.color(), p.piece_type()))
                .unwrap_or(0);
            let victim_pt = if m.is_capture() {
                Self::capture_victim_pt(pos, m).index()
            } else {
                0
            };

            // Singular Extensions (+ double extension on non-PV, Multi-Cut when s_beta >= beta)
            let mut extension = 0i32;
            if !is_root
                && !in_singular
                && depth >= 8
                && Some(m) == tt_move
                && (ply as u32) < (self.root_depth * 2).max(16)
            {
                if let Some(entry) = tt_entry {
                    let tt_score = score_from_tt(entry.score, ply);
                    let tt_bound = entry.bound();
                    if (tt_bound == Bound::Lower || tt_bound == Bound::Exact)
                        && (entry.depth as u32) + 3 >= depth
                        && tt_score.abs() < MATE_THRESHOLD - 100
                    {
                        let s_beta = (tt_score - (depth as i32) * 2).max(-MATE_THRESHOLD + 100);
                        let s_depth = (depth - 1) / 2;
                        let saved_follow = self.follow_pv;
                        let saved_eval = if ply < MAX_PLY {
                            self.scratch.static_eval[ply]
                        } else {
                            INFINITY
                        };
                        let saved_dext = if ply < MAX_PLY {
                            self.scratch.double_extensions[ply]
                        } else {
                            0
                        };
                        self.follow_pv = false;
                        let s_score =
                            self.negamax(pos, s_depth, s_beta - 1, s_beta, ply, false, m);
                        self.follow_pv = saved_follow;
                        if ply < MAX_PLY {
                            self.scratch.static_eval[ply] = saved_eval;
                            self.scratch.double_extensions[ply] = saved_dext;
                        }
                        if self.aborted {
                            return 0;
                        }
                        if s_score < s_beta {
                            extension = 1;
                            if !is_pv
                                && s_score < s_beta - 40
                                && ply < MAX_PLY
                                && self.scratch.double_extensions[ply] < 4
                            {
                                extension = 2;
                                self.scratch.double_extensions[ply] += 1;
                            }
                        } else if s_beta >= beta {
                            // Multi-Cut: another move beats beta at reduced depth.
                            return s_beta;
                        } else if tt_score >= beta {
                            // Negative extension: TT move is not singular in a likely cut node.
                            extension = -1;
                        }
                    }
                }
            }

            let undo = pos.make_move(m);
            let gives_check = pos.in_check(tables);

            // Pre-search pruning (LMP + History + SEE pruning) at low depths, never pruning checks or promotions.
            if !is_root
                && searched_count > 0
                && best_score > -MATE_THRESHOLD
                && !in_check
                && !gives_check
                && !m.is_promotion()
            {
                if !is_pv && is_quiet && depth <= 4 {
                    let lmp_limit = if improving {
                        3 + depth * depth
                    } else {
                        (3 + depth * depth) / 2 + 2
                    };
                    if searched_count >= lmp_limit as usize {
                        pos.unmake_move(m, undo);
                        continue;
                    }
                    if depth <= 3 && m != killer0 && m != killer1 && searched_count >= 5 {
                        let qhist = self.scratch.history_table[us_idx][m.from().index()]
                            [m.to().index()]
                            + self.cont_hist_score(ply, p12, m.to().index());
                        let hist_limit = if improving {
                            -7000 * depth as i32
                        } else {
                            -5000 * depth as i32
                        };
                        if qhist < hist_limit {
                            pos.unmake_move(m, undo);
                            continue;
                        }
                    }
                }
                if !is_pv && is_quiet && depth <= 5 {
                    let thresh = -20 * (depth as i32) * (depth as i32);
                    pos.unmake_move(m, undo);
                    if !see::see(pos, m, thresh) {
                        continue;
                    }
                    let _ = pos.make_move(m);
                } else if !is_quiet && depth <= 7 {
                    let cap_hist = if m.is_capture() {
                        self.scratch.capture_history[p12][m.to().index()][victim_pt] as i32
                    } else {
                        0
                    };
                    let thresh = (-90 * (depth as i32) - cap_hist / 256).min(0);
                    pos.unmake_move(m, undo);
                    if !see::see(pos, m, thresh) {
                        continue;
                    }
                    let _ = pos.make_move(m);
                }
            }

            if ply < MAX_PLY {
                self.scratch.moved_piece[ply] = Some((p12, m.to().index()));
            }
            if let (Some(net), Some(acc)) = (self.nnue, self.scratch.acc_stack.as_mut()) {
                // Accumulator expects `pos` before `m` is applied.
                pos.unmake_move(m, undo);
                acc.push_move(pos, m, net);
                let _ = pos.make_move(m);
            }
            self.scratch.history.push(pos.hash);

            let new_depth = ((depth as i32) - 1 + extension).max(0) as u32;
            let mut score;
            if searched_count == 0 {
                score = -self.negamax(pos, new_depth, -beta, -alpha, ply + 1, true, Move(0));
            } else {
                // Late Move Reductions (LMR) with main + continuation history adjustment
                let mut r = 0u32;
                if depth >= 3
                    && searched_count >= lmr_move_threshold
                    && !in_check
                    && !gives_check
                    && is_quiet
                {
                    r = lmr_reduction(depth, searched_count);
                    if is_pv {
                        r = r.saturating_sub(1);
                    } else if !improving {
                        r += 1;
                    }
                    if m == killer0 || m == killer1 {
                        r = r.saturating_sub(1);
                    }
                    let hist = self.scratch.history_table[us_idx][m.from().index()][m.to().index()]
                        + self.cont_hist_score(ply, p12, m.to().index());
                    let hist_adj = (hist / 14_000).clamp(-2, 2);
                    let r_adj = (r as i32 - hist_adj).max(0);
                    r = r_adj as u32;
                }

                let reduced_depth = new_depth.saturating_sub(r).max(1);
                if r > 0 && reduced_depth < new_depth {
                    score = -self.negamax(
                        pos,
                        reduced_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                        Move(0),
                    );
                    if !self.aborted && score > alpha {
                        score = -self.negamax(
                            pos,
                            new_depth,
                            -alpha - 1,
                            -alpha,
                            ply + 1,
                            true,
                            Move(0),
                        );
                    }
                } else {
                    score = -self.negamax(
                        pos,
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                        Move(0),
                    );
                }

                if !self.aborted && score > alpha && is_pv {
                    score = -self.negamax(pos, new_depth, -beta, -alpha, ply + 1, true, Move(0));
                }
            }

            searched_count += 1;

            self.scratch.history.pop();
            pos.unmake_move(m, undo);
            if let Some(acc) = self.scratch.acc_stack.as_mut() {
                acc.pop();
            }

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = m;
            }

            if score > alpha {
                alpha = score;
                self.scratch.pv_table[ply][ply] = m;
                let child_end = self.scratch.pv_len[ply + 1];
                for j in (ply + 1)..child_end {
                    self.scratch.pv_table[ply][j] = self.scratch.pv_table[ply + 1][j];
                }
                self.scratch.pv_len[ply] = child_end;

                if alpha >= beta {
                    let bonus = (300 * depth as i32 - 250).clamp(16, 2000);
                    if is_quiet {
                        self.update_killer(ply, m);
                        self.update_history(us, m, bonus);
                        self.update_cont_hist(ply, p12, m.to().index(), bonus);
                        for qi in 0..quiets_count {
                            let qm = quiets_tried[qi];
                            let qp12 = quiets_tried_p12[qi] as usize;
                            self.update_history(us, qm, -bonus);
                            self.update_cont_hist(ply, qp12, qm.to().index(), -bonus);
                        }
                    } else if m.is_capture() {
                        self.update_capture_history(p12, m.to().index(), victim_pt, bonus);
                    }
                    for ci in 0..captures_count {
                        let cm = captures_tried[ci];
                        let cp12 = captures_tried_p12[ci] as usize;
                        let cvictim = captures_tried_victim[ci] as usize;
                        self.update_capture_history(cp12, cm.to().index(), cvictim, -bonus);
                    }
                    break;
                }
            }

            if is_quiet {
                quiets_tried[quiets_count] = m;
                quiets_tried_p12[quiets_count] = p12 as u8;
                quiets_count += 1;
            } else if m.is_capture() {
                captures_tried[captures_count] = m;
                captures_tried_p12[captures_count] = p12 as u8;
                captures_tried_victim[captures_count] = victim_pt as u8;
                captures_count += 1;
            }
        }

        if !has_root_exclusions && !in_singular {
            let bound = if best_score >= beta {
                Bound::Lower
            } else if alpha > orig_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            self.tt
                .store(pos.hash, best_move, best_score, depth, bound, ply);

            if !in_check
                && self.play_style == PlayStyle::Balanced
                && (best_move.0 == 0 || (!best_move.is_capture() && !best_move.is_promotion()))
                && best_score.abs() < MATE_THRESHOLD - 100
                && static_eval != INFINITY
                && !(best_score >= beta && best_score <= static_eval)
                && !(best_score <= orig_alpha && best_score >= static_eval)
            {
                self.update_corr_history(pos, depth, best_score - static_eval);
            }
        }

        best_score
    }

    fn current_pv(&self) -> Vec<Move> {
        let len = self.scratch.pv_len[0];
        self.scratch.pv_table[0][..len].to_vec()
    }
}

fn format_uci_score(score: i32) -> String {
    if score >= MATE_THRESHOLD {
        let plies = MATE_VALUE - score;
        let moves = (plies + 1) / 2;
        format!("mate {moves}")
    } else if score <= -MATE_THRESHOLD {
        let plies = MATE_VALUE + score;
        let moves = (plies + 1) / 2;
        format!("mate -{moves}")
    } else {
        format!("cp {score}")
    }
}

#[allow(clippy::too_many_arguments)]
fn print_uci_info(
    depth: u32,
    seldepth: u32,
    multi_pv_idx: Option<usize>,
    score: i32,
    nodes: u64,
    hashfull: usize,
    elapsed_ms: u64,
    pv: &[Move],
) {
    let nps = if elapsed_ms > 0 {
        (nodes as u128 * 1000 / elapsed_ms as u128) as u64
    } else {
        nodes * 1000
    };
    let mut line = if let Some(mpv) = multi_pv_idx {
        format!(
            "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} time {}",
            depth,
            seldepth,
            mpv,
            format_uci_score(score),
            nodes,
            nps,
            hashfull,
            elapsed_ms
        )
    } else {
        format!(
            "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {}",
            depth,
            seldepth,
            format_uci_score(score),
            nodes,
            nps,
            hashfull,
            elapsed_ms
        )
    };
    if !pv.is_empty() {
        line.push_str(" pv");
        for m in pv {
            line.push(' ');
            line.push_str(&m.to_uci());
        }
    }
    println!("{line}");
    let _ = io::stdout().flush();
}

#[allow(clippy::too_many_arguments)]
fn run_main_thread(
    pos: &mut Position,
    history: &[u64],
    tt: &TranspositionTable,
    nnue: Option<&Network>,
    limits: &SearchLimits,
    budget: TimeBudget,
    fallback_move: Move,
    root_move_count: usize,
    max_depth: u32,
    shared_nodes: &AtomicU64,
    start_time: Instant,
    stop_flag: &AtomicBool,
    search_stop: &AtomicBool,
    print_info: bool,
    scratch: &mut WorkerScratch,
) -> SearchResult {
    run_main_thread_inner(
        pos,
        history,
        tt,
        nnue,
        limits,
        budget,
        fallback_move,
        root_move_count,
        max_depth,
        shared_nodes,
        start_time,
        stop_flag,
        search_stop,
        print_info,
        scratch,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_main_thread_inner(
    pos: &mut Position,
    history: &[u64],
    tt: &TranspositionTable,
    nnue: Option<&Network>,
    limits: &SearchLimits,
    budget: TimeBudget,
    fallback_move: Move,
    root_move_count: usize,
    max_depth: u32,
    shared_nodes: &AtomicU64,
    start_time: Instant,
    stop_flag: &AtomicBool,
    search_stop: &AtomicBool,
    print_info: bool,
    scratch: &mut WorkerScratch,
    prepare_full: bool,
) -> SearchResult {
    if prepare_full {
        scratch.prepare(pos, history, nnue);
    } else {
        scratch.prepare_datagen(pos, history, nnue, false);
    }

    let root_color = pos.side_to_move;
    let strength = if limits.limit_strength {
        Some(strength_profile(limits.uci_elo))
    } else {
        None
    };
    let effective_max_nodes = match (limits.max_nodes, strength) {
        (Some(a), Some(s)) => Some(a.min(s.node_cap)),
        (None, Some(s)) => Some(s.node_cap),
        (Some(a), None) => Some(a),
        (None, None) => None,
    };
    let effective_max_depth = match strength {
        Some(s) => max_depth.min(s.depth_cap).max(1),
        None => max_depth,
    };

    let mut searcher = Searcher::new(
        tt,
        nnue,
        scratch,
        0,
        true,
        shared_nodes,
        start_time,
        budget.hard_ms,
        effective_max_nodes,
        stop_flag,
        search_stop,
        limits.play_style,
        root_color,
    );

    let only_one_move = root_move_count == 1;
    let two_moves = root_move_count == 2;
    let is_strength_softmax =
        strength.is_some_and(|s| s.candidate_k > 1) && limits.multi_pv == 1 && root_move_count > 1;
    let target_multi_pv = if is_strength_softmax {
        strength.unwrap().candidate_k.min(root_move_count).min(MAX_MULTI_PV)
    } else {
        limits
            .multi_pv
            .clamp(MIN_MULTI_PV, MAX_MULTI_PV)
            .min(root_move_count)
    };
    let is_multi_pv = target_multi_pv > 1;
    let emit_multi_pv_info = print_info && limits.multi_pv > 1;

    let mut best_move = fallback_move;
    let mut best_score = 0i32;
    let mut best_depth = 0u32;
    let mut best_pv = vec![fallback_move];
    let mut best_multi_pvs: Vec<PvLine> = Vec::with_capacity(target_multi_pv);

    let mut prev_best_move = fallback_move;
    let mut prev_score = 0i32;
    let mut best_move_streak = 0u32;

    if !is_multi_pv {
        for depth in 1..=effective_max_depth {
            searcher.root_depth = depth;
            searcher.seldepth = 0;
            searcher.allow_abort = depth > 1;
            searcher.aborted = false;
            searcher.excluded_root_len = 0;

            let use_aspiration =
                depth >= ASPIRATION_MIN_DEPTH && best_score.abs() < MATE_THRESHOLD - 100;
            let mut delta = ASPIRATION_WINDOW;
            let mut aspiration_fail_low = false;
            let (mut alpha, mut beta) = if use_aspiration {
                (
                    (best_score - delta).max(-INFINITY),
                    (best_score + delta).min(INFINITY),
                )
            } else {
                (-INFINITY, INFINITY)
            };

            let score = loop {
                searcher.follow_pv = !searcher.scratch.prev_pv.is_empty();
                let s = searcher.negamax(pos, depth, alpha, beta, 0, true, Move(0));

                if searcher.aborted {
                    break s;
                }

                if !use_aspiration || (s > alpha && s < beta) {
                    break s;
                }

                if delta > ASPIRATION_MAX_DELTA {
                    alpha = -INFINITY;
                    beta = INFINITY;
                    delta = INFINITY;
                    continue;
                }

                if s <= alpha {
                    aspiration_fail_low = true;
                    let old_alpha = alpha;
                    alpha = (alpha - delta).max(-INFINITY);
                    beta = ((old_alpha + beta) / 2).max(alpha + 1);
                } else {
                    beta = (beta + delta).min(INFINITY);
                }
                delta += delta / 2 + 5;
            };

            if searcher.aborted && depth > 1 {
                break;
            }

            let pv = searcher.current_pv();
            if let Some(&pv0) = pv.first() {
                best_move = pv0;
                best_pv = pv.clone();
                searcher.scratch.prev_pv = pv;
            }
            best_score = score;
            best_depth = depth;
            let seldepth = searcher.seldepth as u32;

            if depth == 1 || best_move != prev_best_move {
                best_move_streak = 1;
            } else {
                best_move_streak += 1;
            }

            let elapsed = searcher.elapsed_ms();
            if print_info {
                let hf = searcher.tt.hashfull();
                let total = searcher.total_nodes();
                let mpv_idx = if limits.multi_pv > 1 {
                    Some(1)
                } else {
                    None
                };
                print_uci_info(
                    depth,
                    seldepth,
                    mpv_idx,
                    best_score,
                    total,
                    hf,
                    elapsed,
                    &best_pv,
                );
            }

            if searcher.aborted {
                break;
            }

            // Single legal move: return immediately after depth 1 (typically <1-2 ms).
            if only_one_move && !limits.infinite && !limits.depth_explicit {
                break;
            }

            if !limits.infinite && !limits.depth_explicit && best_score.abs() >= MATE_THRESHOLD {
                let plies_to_mate = (MATE_VALUE - best_score.abs()) as u32;
                if plies_to_mate <= depth {
                    break;
                }
            }

            if let Some(base_soft) = budget.soft_ms {
                let effective_soft = if budget.is_clock_game && depth >= 4 {
                    let mut scale = 1.0f64;

                    // Shorten soft limit when best move has stayed stable across depths.
                    if best_move_streak >= 8 && depth >= 10 {
                        scale *= 0.60;
                    } else if best_move_streak >= 6 && depth >= 8 {
                        scale *= 0.72;
                    } else if best_move_streak >= 4 && depth >= 6 {
                        scale *= 0.85;
                    }

                    // Very simple 2-move position that stayed stable.
                    if two_moves && best_move_streak >= 3 {
                        scale *= 0.35;
                    }

                    // Extend slightly on score drops / fail-lows (unless in <2s sudden death).
                    if !budget.is_sudden_death_low {
                        let drop = prev_score - best_score;
                        if drop >= 100 {
                            scale *= 1.50;
                        } else if drop >= 50 || aspiration_fail_low {
                            scale *= 1.30;
                        }
                        if depth >= 6 && best_move != prev_best_move {
                            scale *= 1.25;
                        }
                    } else {
                        scale = scale.min(1.0);
                    }

                    let scaled = ((base_soft as f64) * scale).round().max(1.0) as u64;
                    if let Some(hard) = budget.hard_ms {
                        scaled.min(hard)
                    } else {
                        scaled
                    }
                } else {
                    base_soft
                };

                if elapsed >= effective_soft {
                    break;
                }
            }

            prev_best_move = best_move;
            prev_score = best_score;

            if let Some(soft_nodes) = limits.soft_nodes {
                if searcher.total_nodes() >= soft_nodes {
                    break;
                }
            }
            if let Some(max_nodes) = searcher.max_nodes {
                if searcher.total_nodes() >= max_nodes {
                    break;
                }
            }
        }

        best_multi_pvs.push(PvLine {
            score: best_score,
            seldepth: searcher.seldepth as u32,
            pv: best_pv.clone(),
        });
    } else {
        // MultiPV mode: iteratively find top `target_multi_pv` distinct root moves at each depth.
        let mut root_moves = MoveList::new();
        generate_legal_moves(pos, &mut root_moves);

        for depth in 1..=effective_max_depth {
            searcher.root_depth = depth;
            searcher.allow_abort = depth > 1;
            searcher.aborted = false;
            searcher.excluded_root_len = 0;

            let mut depth_lines: Vec<PvLine> = Vec::with_capacity(target_multi_pv);
            let mut aspiration_fail_low = false;

            for pv_idx in 0..target_multi_pv {
                searcher.seldepth = 0;

                if let Some(prev_line) = best_multi_pvs.get(pv_idx) {
                    if let Some(&m0) = prev_line.pv.first() {
                        if !searcher.is_root_excluded(m0) {
                            searcher.scratch.prev_pv = prev_line.pv.clone();
                        } else {
                            searcher.scratch.prev_pv.clear();
                        }
                    } else {
                        searcher.scratch.prev_pv.clear();
                    }
                } else {
                    searcher.scratch.prev_pv.clear();
                }

                let use_aspiration = pv_idx == 0
                    && depth >= ASPIRATION_MIN_DEPTH
                    && best_score.abs() < MATE_THRESHOLD - 100;
                let mut delta = ASPIRATION_WINDOW;
                let (mut alpha, mut beta) = if use_aspiration {
                    (
                        (best_score - delta).max(-INFINITY),
                        (best_score + delta).min(INFINITY),
                    )
                } else {
                    (-INFINITY, INFINITY)
                };

                let score = loop {
                    searcher.follow_pv = !searcher.scratch.prev_pv.is_empty();
                    let s = searcher.negamax(pos, depth, alpha, beta, 0, true, Move(0));

                    if searcher.aborted {
                        break s;
                    }

                    if !use_aspiration || (s > alpha && s < beta) {
                        break s;
                    }

                    if delta > ASPIRATION_MAX_DELTA {
                        alpha = -INFINITY;
                        beta = INFINITY;
                        delta = INFINITY;
                        continue;
                    }

                    if s <= alpha {
                        aspiration_fail_low = true;
                        let old_alpha = alpha;
                        alpha = (alpha - delta).max(-INFINITY);
                        beta = ((old_alpha + beta) / 2).max(alpha + 1);
                    } else {
                        beta = (beta + delta).min(INFINITY);
                    }
                    delta += delta / 2 + 5;
                };

                if searcher.aborted {
                    break;
                }

                let mut pv = searcher.current_pv();
                if pv.is_empty() {
                    if let Some(&alt) = root_moves
                        .as_slice()
                        .iter()
                        .find(|&&m| !searcher.is_root_excluded(m))
                    {
                        pv.push(alt);
                    }
                }

                if let Some(&root_m) = pv.first() {
                    if searcher.excluded_root_len < MAX_MULTI_PV {
                        searcher.excluded_root[searcher.excluded_root_len] = root_m;
                        searcher.excluded_root_len += 1;
                    }
                }

                depth_lines.push(PvLine {
                    score,
                    seldepth: searcher.seldepth as u32,
                    pv,
                });
            }

            searcher.excluded_root_len = 0;

            if searcher.aborted && depth > 1 {
                break;
            }

            depth_lines.sort_by(|a, b| b.score.cmp(&a.score));

            if let Some(top) = depth_lines.first() {
                if let Some(&pv0) = top.pv.first() {
                    best_move = pv0;
                }
                best_score = top.score;
                best_pv = top.pv.clone();
            }
            best_depth = depth;
            best_multi_pvs = depth_lines;

            if depth == 1 || best_move != prev_best_move {
                best_move_streak = 1;
            } else {
                best_move_streak += 1;
            }

            let elapsed = searcher.elapsed_ms();
            if emit_multi_pv_info {
                let hf = searcher.tt.hashfull();
                let total = searcher.total_nodes();
                for (i, line) in best_multi_pvs.iter().enumerate() {
                    print_uci_info(
                        depth,
                        line.seldepth,
                        Some(i + 1),
                        line.score,
                        total,
                        hf,
                        elapsed,
                        &line.pv,
                    );
                }
            } else if print_info && !is_strength_softmax {
                if let Some(top) = best_multi_pvs.first() {
                    let hf = searcher.tt.hashfull();
                    let total = searcher.total_nodes();
                    print_uci_info(
                        depth,
                        top.seldepth,
                        None,
                        top.score,
                        total,
                        hf,
                        elapsed,
                        &top.pv,
                    );
                }
            }

            if searcher.aborted {
                break;
            }

            if let Some(base_soft) = budget.soft_ms {
                let effective_soft = if budget.is_clock_game && depth >= 4 {
                    let mut scale = 1.0f64;
                    if best_move_streak >= 8 && depth >= 10 {
                        scale *= 0.60;
                    } else if best_move_streak >= 6 && depth >= 8 {
                        scale *= 0.72;
                    } else if best_move_streak >= 4 && depth >= 6 {
                        scale *= 0.85;
                    }
                    if !budget.is_sudden_death_low {
                        let drop = prev_score - best_score;
                        if drop >= 100 {
                            scale *= 1.50;
                        } else if drop >= 50 || aspiration_fail_low {
                            scale *= 1.30;
                        }
                    } else {
                        scale = scale.min(1.0);
                    }
                    let scaled = ((base_soft as f64) * scale).round().max(1.0) as u64;
                    if let Some(hard) = budget.hard_ms {
                        scaled.min(hard)
                    } else {
                        scaled
                    }
                } else {
                    base_soft
                };
                if elapsed >= effective_soft {
                    break;
                }
            }

            prev_best_move = best_move;
            prev_score = best_score;

            if let Some(soft_nodes) = limits.soft_nodes {
                if searcher.total_nodes() >= soft_nodes {
                    break;
                }
            }
            if let Some(max_nodes) = searcher.max_nodes {
                if searcher.total_nodes() >= max_nodes {
                    break;
                }
            }
        }
    }

    search_stop.store(true, Ordering::SeqCst);
    searcher.flush_nodes();

    if is_strength_softmax {
        if let Some(s) = strength {
            let seed = pos.hash
                ^ (start_time.elapsed().as_nanos() as u64)
                ^ shared_nodes.load(Ordering::Relaxed).wrapping_mul(0x517C_C1B7_2722_0A95);
            if let Some(chosen) = select_softmax_candidate(&best_multi_pvs, s, limits.uci_elo, seed) {
                if let Some(&m0) = chosen.pv.first() {
                    best_move = m0;
                    best_score = chosen.score;
                    best_pv = chosen.pv.clone();
                }
                if print_info {
                    print_uci_info(
                        best_depth.max(1),
                        chosen.seldepth,
                        None,
                        chosen.score,
                        shared_nodes.load(Ordering::Relaxed),
                        searcher.tt.hashfull(),
                        searcher.elapsed_ms(),
                        &chosen.pv,
                    );
                }
            }
        }
    }

    SearchResult {
        best_move: Some(best_move),
        score: best_score,
        depth: best_depth,
        nodes: shared_nodes.load(Ordering::Relaxed),
        pv: best_pv,
        multi_pvs: best_multi_pvs,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_helper_thread(
    pos: &mut Position,
    history: &[u64],
    tt: &TranspositionTable,
    nnue: Option<&Network>,
    tid: usize,
    max_depth: u32,
    shared_nodes: &AtomicU64,
    start_time: Instant,
    stop_flag: &AtomicBool,
    search_stop: &AtomicBool,
    play_style: PlayStyle,
    scratch: &mut WorkerScratch,
) {
    scratch.prepare(pos, history, nnue);
    let root_color = pos.side_to_move;

    let mut helper = Searcher::new(
        tt,
        nnue,
        scratch,
        tid,
        false,
        shared_nodes,
        start_time,
        None,
        None,
        stop_flag,
        search_stop,
        play_style,
        root_color,
    );

    let mut helper_score = 0i32;
    let asp_base = ASPIRATION_WINDOW + ((tid % 4) as i32) * 8;

    for depth in 1..=max_depth {
        if depth >= 4 && ((depth as usize + tid) % 3 == 0) {
            continue;
        }
        if stop_flag.load(Ordering::Relaxed) || search_stop.load(Ordering::Relaxed) {
            break;
        }

        helper.root_depth = depth;
        helper.allow_abort = true;
        helper.aborted = false;

        let use_asp = depth >= ASPIRATION_MIN_DEPTH && helper_score.abs() < MATE_THRESHOLD - 100;
        let mut delta = asp_base;
        let (mut alpha, mut beta) = if use_asp {
            (
                (helper_score - delta).max(-INFINITY),
                (helper_score + delta).min(INFINITY),
            )
        } else {
            (-INFINITY, INFINITY)
        };

        let score = loop {
            helper.follow_pv = !helper.scratch.prev_pv.is_empty();
            let s = helper.negamax(pos, depth, alpha, beta, 0, true, Move(0));
            if helper.aborted || !use_asp || (s > alpha && s < beta) {
                break s;
            }
            if delta > ASPIRATION_MAX_DELTA {
                alpha = -INFINITY;
                beta = INFINITY;
                delta = INFINITY;
                continue;
            }
            if s <= alpha {
                let old_alpha = alpha;
                alpha = (alpha - delta).max(-INFINITY);
                beta = ((old_alpha + beta) / 2).max(alpha + 1);
            } else {
                beta = (beta + delta).min(INFINITY);
            }
            delta += delta / 2 + 5;
        };

        if helper.aborted {
            break;
        }
        let pv = helper.current_pv();
        if !pv.is_empty() {
            helper.scratch.prev_pv = pv;
        }
        helper_score = score;
    }

    helper.flush_nodes();
}

struct PoolJob {
    pos: Position,
    history: Vec<u64>,
    tt: Arc<TranspositionTable>,
    nnue: Option<Arc<Network>>,
    limits: SearchLimits,
    budget: TimeBudget,
    fallback_move: Move,
    root_move_count: usize,
    max_depth: u32,
    shared_nodes: AtomicU64,
    start_time: Instant,
    stop_flag: Arc<AtomicBool>,
    search_stop: AtomicBool,
    print_info: bool,
    print_bestmove: bool,
}

struct PoolState {
    generation: u64,
    shutdown: bool,
    active_workers: usize,
    job: Option<Arc<PoolJob>>,
    last_result: Option<SearchResult>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cvar: Condvar,
    done_cvar: Condvar,
}

/// Persistent Lazy SMP thread pool that reuses OS threads and per-thread search buffers
/// across moves to minimize latency in 1+0 bullet games.
pub struct SearchPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl SearchPool {
    pub fn new(threads: usize) -> Self {
        attacks::init();
        let _ = lmr_table();
        let num_threads = threads.clamp(MIN_THREADS, MAX_THREADS);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                active_workers: 0,
                job: None,
                last_result: None,
            }),
            work_cvar: Condvar::new(),
            done_cvar: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let shared_clone = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut scratch = WorkerScratch::new();
                let mut last_gen = 0u64;

                loop {
                    let (job, gen) = {
                        let mut guard = shared_clone.state.lock().unwrap();
                        while !guard.shutdown
                            && (guard.job.is_none() || guard.generation == last_gen)
                        {
                            guard = shared_clone.work_cvar.wait(guard).unwrap();
                        }
                        if guard.shutdown {
                            return;
                        }
                        (Arc::clone(guard.job.as_ref().unwrap()), guard.generation)
                    };
                    last_gen = gen;

                    let mut local_pos = job.pos.clone();
                    if tid == 0 {
                        let result = run_main_thread(
                            &mut local_pos,
                            &job.history,
                            &job.tt,
                            job.nnue.as_deref(),
                            &job.limits,
                            job.budget,
                            job.fallback_move,
                            job.root_move_count,
                            job.max_depth,
                            &job.shared_nodes,
                            job.start_time,
                            &job.stop_flag,
                            &job.search_stop,
                            job.print_info,
                            &mut scratch,
                        );
                        if job.print_bestmove {
                            let best = result
                                .best_move
                                .map(|m| m.to_uci())
                                .unwrap_or_else(|| "0000".to_string());
                            println!("bestmove {best}");
                            let _ = io::stdout().flush();
                        }
                        let mut guard = shared_clone.state.lock().unwrap();
                        guard.last_result = Some(result);
                        guard.active_workers -= 1;
                        if guard.active_workers == 0 {
                            guard.job = None;
                            shared_clone.done_cvar.notify_all();
                        }
                    } else {
                        run_helper_thread(
                            &mut local_pos,
                            &job.history,
                            &job.tt,
                            job.nnue.as_deref(),
                            tid,
                            job.max_depth,
                            &job.shared_nodes,
                            job.start_time,
                            &job.stop_flag,
                            &job.search_stop,
                            job.limits.play_style,
                            &mut scratch,
                        );
                        let mut guard = shared_clone.state.lock().unwrap();
                        guard.active_workers -= 1;
                        if guard.active_workers == 0 {
                            guard.job = None;
                            shared_clone.done_cvar.notify_all();
                        }
                    }
                }
            }));
        }

        SearchPool {
            shared,
            workers,
            num_threads,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Resizes the persistent thread pool (must be idle or will stop active search first).
    pub fn resize(&mut self, threads: usize) {
        let target = threads.clamp(MIN_THREADS, MAX_THREADS);
        if target == self.num_threads {
            return;
        }
        *self = SearchPool::new(target);
    }

    fn shutdown_workers(&mut self) {
        {
            let mut guard = self.shared.state.lock().unwrap();
            if let Some(job) = guard.job.as_ref() {
                job.stop_flag.store(true, Ordering::SeqCst);
                job.search_stop.store(true, Ordering::SeqCst);
            }
            guard.shutdown = true;
            self.shared.work_cvar.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }

    /// Signals any active search to stop and waits until every worker is idle and `job` is dropped.
    pub fn stop_and_wait(&self) {
        let mut guard = self.shared.state.lock().unwrap();
        if let Some(job) = guard.job.as_ref() {
            job.stop_flag.store(true, Ordering::SeqCst);
            job.search_stop.store(true, Ordering::SeqCst);
        }
        while guard.active_workers > 0 {
            guard = self.shared.done_cvar.wait(guard).unwrap();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        pos: &Position,
        history: &[u64],
        tt: Arc<TranspositionTable>,
        nnue: Option<Arc<Network>>,
        limits: SearchLimits,
        stop_flag: Arc<AtomicBool>,
        print_info: bool,
        print_bestmove: bool,
    ) -> Option<SearchResult> {
        self.stop_and_wait();
        attacks::init();
        let _ = lmr_table();
        tt.new_search();

        let mut root_moves = MoveList::new();
        generate_legal_moves(pos, &mut root_moves);
        if root_moves.is_empty() {
            let score = if pos.in_check(attacks::tables()) {
                -MATE_VALUE
            } else {
                0
            };
            if print_bestmove {
                println!("bestmove 0000");
                let _ = io::stdout().flush();
            }
            return Some(SearchResult {
                best_move: None,
                score,
                depth: 0,
                nodes: 0,
                pv: Vec::new(),
                multi_pvs: Vec::new(),
            });
        }

        let job = Arc::new(PoolJob {
            pos: pos.clone(),
            history: history.to_vec(),
            tt,
            nnue,
            budget: compute_time_budget(&limits, pos.side_to_move, pos.fullmove_number),
            max_depth: limits.max_depth.min((MAX_PLY - 1) as u32).max(1),
            limits,
            fallback_move: root_moves.as_slice()[0],
            root_move_count: root_moves.len(),
            shared_nodes: AtomicU64::new(0),
            start_time: Instant::now(),
            stop_flag,
            search_stop: AtomicBool::new(false),
            print_info,
            print_bestmove,
        });

        let active_workers = if job.limits.limit_strength {
            1
        } else {
            self.num_threads
        };
        let mut guard = self.shared.state.lock().unwrap();
        guard.generation += 1;
        guard.last_result = None;
        guard.active_workers = active_workers;
        guard.job = Some(job);
        self.shared.work_cvar.notify_all();
        None
    }

    /// Starts an asynchronous UCI search using the persistent workers.
    #[allow(clippy::too_many_arguments)]
    pub fn start_async(
        &self,
        pos: &Position,
        history: &[u64],
        tt: Arc<TranspositionTable>,
        nnue: Option<Arc<Network>>,
        limits: SearchLimits,
        stop_flag: Arc<AtomicBool>,
    ) {
        let _ = self.dispatch(pos, history, tt, nnue, limits, stop_flag, true, true);
    }

    /// Runs a blocking search on the persistent pool and returns the final result.
    #[allow(clippy::too_many_arguments)]
    pub fn search_blocking(
        &self,
        pos: &Position,
        history: &[u64],
        tt: Arc<TranspositionTable>,
        nnue: Option<Arc<Network>>,
        limits: SearchLimits,
        stop_flag: Arc<AtomicBool>,
        print_info: bool,
    ) -> SearchResult {
        if let Some(immediate) =
            self.dispatch(pos, history, tt, nnue, limits, stop_flag, print_info, false)
        {
            return immediate;
        }
        let mut guard = self.shared.state.lock().unwrap();
        while guard.active_workers > 0 {
            guard = self.shared.done_cvar.wait(guard).unwrap();
        }
        guard.last_result.take().unwrap_or(SearchResult {
            best_move: None,
            score: 0,
            depth: 0,
            nodes: 0,
            pv: Vec::new(),
            multi_pvs: Vec::new(),
        })
    }
}

impl Drop for SearchPool {
    fn drop(&mut self) {
        self.shutdown_workers();
    }
}

/// Runs iterative-deepening Lazy SMP search with PVS, Aspiration Windows, lock-free TT,
/// NMP, LMR, and Check Extensions.
/// Uses NNUE evaluation when `nnue` is `Some`, otherwise falls back to classical PeSTO.
pub fn search(
    pos: &mut Position,
    history: &[u64],
    tt: &TranspositionTable,
    nnue: Option<&Network>,
    limits: &SearchLimits,
    stop_flag: Arc<AtomicBool>,
    print_info: bool,
) -> SearchResult {
    attacks::init();
    let _ = lmr_table();
    tt.new_search();

    let mut root_moves = MoveList::new();
    generate_legal_moves(pos, &mut root_moves);
    if root_moves.is_empty() {
        let score = if pos.in_check(attacks::tables()) {
            -MATE_VALUE
        } else {
            0
        };
        return SearchResult {
            best_move: None,
            score,
            depth: 0,
            nodes: 0,
            pv: Vec::new(),
            multi_pvs: Vec::new(),
        };
    }

    let budget = compute_time_budget(limits, pos.side_to_move, pos.fullmove_number);
    let max_depth = limits.max_depth.min((MAX_PLY - 1) as u32).max(1);
    let num_threads = if limits.limit_strength {
        1
    } else {
        limits.threads.clamp(MIN_THREADS, MAX_THREADS)
    };
    let fallback_move = root_moves.as_slice()[0];
    let root_move_count = root_moves.len();

    let search_stop = AtomicBool::new(false);
    let shared_nodes = AtomicU64::new(0);
    let start_time = Instant::now();

    if num_threads == 1 {
        let mut scratch = WorkerScratch::new();
        return run_main_thread(
            pos,
            history,
            tt,
            nnue,
            limits,
            budget,
            fallback_move,
            root_move_count,
            max_depth,
            &shared_nodes,
            start_time,
            stop_flag.as_ref(),
            &search_stop,
            print_info,
            &mut scratch,
        );
    }

    let root_snapshot = pos.clone();
    thread::scope(|scope| {
        for tid in 1..num_threads {
            let mut helper_pos = root_snapshot.clone();
            let stop_ref = stop_flag.as_ref();
            let search_stop_ref = &search_stop;
            let shared_nodes_ref = &shared_nodes;
            scope.spawn(move || {
                let mut scratch = WorkerScratch::new();
                run_helper_thread(
                    &mut helper_pos,
                    history,
                    tt,
                    nnue,
                    tid,
                    max_depth,
                    shared_nodes_ref,
                    start_time,
                    stop_ref,
                    search_stop_ref,
                    limits.play_style,
                    &mut scratch,
                );
            });
        }

        let mut scratch = WorkerScratch::new();
        run_main_thread(
            pos,
            history,
            tt,
            nnue,
            limits,
            budget,
            fallback_move,
            root_move_count,
            max_depth,
            &shared_nodes,
            start_time,
            stop_flag.as_ref(),
            &search_stop,
            print_info,
            &mut scratch,
        )
    })
}

/// Reusable single-threaded searcher for high-throughput lock-free self-play data generation.
pub struct LocalDatagenSearcher {
    tt: TranspositionTable,
    scratch: WorkerScratch,
}

impl LocalDatagenSearcher {
    pub fn new(hash_mb: usize) -> Self {
        attacks::init();
        let _ = lmr_table();
        LocalDatagenSearcher {
            tt: TranspositionTable::new(hash_mb.max(1)),
            scratch: WorkerScratch::new(),
        }
    }

    /// Resets TT and history/correction tables between independent self-play games.
    pub fn clear_for_new_game(&mut self) {
        self.tt.clear();
        self.scratch.clear_tables(true);
    }

    /// Searches `pos` with a soft node limit (checked between depths) and hard node cap.
    /// Does not reallocate or memset large history tables on every move within a game.
    pub fn search_nodes(
        &mut self,
        pos: &mut Position,
        history: &[u64],
        nnue: &Network,
        soft_nodes: u64,
        hard_nodes: u64,
        stop_flag: &AtomicBool,
    ) -> SearchResult {
        self.tt.new_search();

        let mut root_moves = MoveList::new();
        generate_legal_moves(pos, &mut root_moves);
        if root_moves.is_empty() {
            let score = if pos.in_check(attacks::tables()) {
                -MATE_VALUE
            } else {
                0
            };
            return SearchResult {
                best_move: None,
                score,
                depth: 0,
                nodes: 0,
                pv: Vec::new(),
                multi_pvs: Vec::new(),
            };
        }

        let limits = SearchLimits {
            max_depth: (MAX_PLY - 1) as u32,
            depth_explicit: false,
            soft_nodes: Some(soft_nodes.max(1)),
            max_nodes: Some(hard_nodes.max(soft_nodes.max(1))),
            threads: 1,
            ..Default::default()
        };
        let budget = TimeBudget {
            soft_ms: None,
            hard_ms: None,
            is_sudden_death_low: false,
            is_clock_game: false,
        };
        let fallback_move = root_moves.as_slice()[0];
        let root_move_count = root_moves.len();
        let search_stop = AtomicBool::new(false);
        let shared_nodes = AtomicU64::new(0);
        let start_time = Instant::now();

        run_main_thread_inner(
            pos,
            history,
            &self.tt,
            Some(nnue),
            &limits,
            budget,
            fallback_move,
            root_move_count,
            limits.max_depth,
            &shared_nodes,
            start_time,
            stop_flag,
            &search_stop,
            false,
            &mut self.scratch,
            false,
        )
    }
}
