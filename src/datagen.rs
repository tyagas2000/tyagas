use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::mem;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::attacks;
use crate::eval;
use crate::movegen::generate_legal_moves;
use crate::nnue;
use crate::position::Position;
use crate::search::LocalDatagenSearcher;
use crate::types::{Color, MoveList, PieceType};

pub const DEFAULT_THREADS: usize = 12;
pub const DEFAULT_NODES: u64 = 3_000;
pub const DEFAULT_POSITIONS: u64 = 100_000_000;
pub const DEFAULT_HASH_MB: usize = 16;
pub const DEFAULT_SHARD_SIZE: u64 = 5_000_000;
pub const DEFAULT_SHUFFLE_BUCKETS: usize = 64;
pub const MAX_OPENING_EVAL_CP: i32 = 300;
const LIVE_MIX_BUFFER_CAP: usize = 65_536;

const OPENING_EVAL_SOFT_NODES: u64 = 1_000;
const OPENING_EVAL_HARD_NODES: u64 = 4_096;
const MAX_SAVED_SCORE_ABS: i32 = 3_000;
const WIN_ADJ_SCORE: i32 = 2_000;
const WIN_ADJ_STREAK: u32 = 5;
const DRAW_ADJ_MIN_PLY: u32 = 60;
const DRAW_ADJ_SCORE: i32 = 15;
const DRAW_ADJ_STREAK: u32 = 8;
const MAX_GAME_PLY: u32 = 400;
const WRITER_BUF_BYTES: usize = 256 * 1024;
const PROGRESS_INTERVAL_SECS: u64 = 5;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GameResult {
    BlackWin,
    Draw,
    WhiteWin,
}

impl GameResult {
    /// Returns the game result as `bulletformat` WDL code from `stm`'s perspective:
    /// `0` = loss, `1` = draw, `2` = win.
    #[inline(always)]
    pub const fn to_stm_u8(self, stm: Color) -> u8 {
        match (self, stm) {
            (GameResult::Draw, _) => 1,
            (GameResult::WhiteWin, Color::White) | (GameResult::BlackWin, Color::Black) => 2,
            (GameResult::WhiteWin, Color::Black) | (GameResult::BlackWin, Color::White) => 0,
        }
    }
}

/// Binary-compatible 32-byte `bulletformat::chess::ChessBoard` record.
///
/// Layout (all multi-byte integers are little-endian):
/// - `0..8`:   `occ: u64` occupancy bitboard (STM perspective; `swap_bytes()` flips ranks for Black).
/// - `8..24`:  `pcs: [u8; 16]` packed 4-bit nibbles in LSB->MSB order of `occ`.
///             Each nibble is `(is_opp << 3) | piece_type_0_to_5`.
/// - `24..26`: `score: i16` centipawn evaluation from the side-to-move perspective.
/// - `26`:     `result: u8` game outcome from the side-to-move perspective (`0`=loss, `1`=draw, `2`=win).
/// - `27`:     `ksq: u8` STM king square (`0..63`, STM perspective).
/// - `28`:     `opp_ksq: u8` opponent king square (opponent perspective: `opp_sq_in_stm ^ 56`).
/// - `29..32`: `extra: [u8; 3]` zero padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BulletChessBoard {
    pub occ: u64,
    pub pcs: [u8; 16],
    pub score: i16,
    pub result: u8,
    pub ksq: u8,
    pub opp_ksq: u8,
    pub extra: [u8; 3],
}

const _: () = assert!(mem::size_of::<BulletChessBoard>() == 32);

impl BulletChessBoard {
    /// Encodes `pos` into `bulletformat::ChessBoard` format.
    /// `stm_score` must already be from `pos.side_to_move`'s perspective.
    pub fn from_position(
        pos: &Position,
        stm_score: i16,
        white_result: GameResult,
    ) -> BulletChessBoard {
        let stm = pos.side_to_move;
        let opp = stm.flip();
        let flip = stm == Color::Black;

        let mut occ = pos.all_occupancy.0;
        if flip {
            occ = occ.swap_bytes();
        }

        let mut pcs = [0u8; 16];
        let mut iter_occ = occ;
        let mut piece_idx = 0usize;
        while iter_occ != 0 {
            let lsb = iter_occ.trailing_zeros() as usize;
            iter_occ &= iter_occ - 1;
            let real_sq = if flip { lsb ^ 56 } else { lsb };
            let piece = pos.mailbox[real_sq].expect("occupied square must have piece in mailbox");
            let is_opp = if piece.color() == stm { 0u8 } else { 1u8 };
            let nibble = (is_opp << 3) | (piece.piece_type().index() as u8);
            let byte_idx = piece_idx >> 1;
            if (piece_idx & 1) == 0 {
                pcs[byte_idx] |= nibble;
            } else {
                pcs[byte_idx] |= nibble << 4;
            }
            piece_idx += 1;
        }

        let ksq_real = pos.king_square(stm).index() as u8;
        let opp_ksq_real = pos.king_square(opp).index() as u8;
        let ksq = if flip { ksq_real ^ 56 } else { ksq_real };
        let opp_ksq_in_stm = if flip { opp_ksq_real ^ 56 } else { opp_ksq_real };
        // `bulletformat` stores `opp_ksq` already flipped into opponent's perspective.
        let opp_ksq = opp_ksq_in_stm ^ 56;

        BulletChessBoard {
            occ,
            pcs,
            score: stm_score,
            result: white_result.to_stm_u8(stm),
            ksq,
            opp_ksq,
            extra: [0; 3],
        }
    }

    #[inline(always)]
    pub fn set_result(&mut self, stm: Color, white_result: GameResult) {
        self.result = white_result.to_stm_u8(stm);
    }

    #[inline(always)]
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut buf = [0u8; 32];
        buf[0..8].copy_from_slice(&self.occ.to_le_bytes());
        buf[8..24].copy_from_slice(&self.pcs);
        buf[24..26].copy_from_slice(&self.score.to_le_bytes());
        buf[26] = self.result;
        buf[27] = self.ksq;
        buf[28] = self.opp_ksq;
        buf[29..32].copy_from_slice(&self.extra);
        buf
    }

    #[inline(always)]
    pub fn from_bytes(buf: &[u8; 32]) -> Self {
        let mut occ_bytes = [0u8; 8];
        occ_bytes.copy_from_slice(&buf[0..8]);
        let mut pcs = [0u8; 16];
        pcs.copy_from_slice(&buf[8..24]);
        let mut score_bytes = [0u8; 2];
        score_bytes.copy_from_slice(&buf[24..26]);
        BulletChessBoard {
            occ: u64::from_le_bytes(occ_bytes),
            pcs,
            score: i16::from_le_bytes(score_bytes),
            result: buf[26],
            ksq: buf[27],
            opp_ksq: buf[28],
            extra: [buf[29], buf[30], buf[31]],
        }
    }

    #[inline(always)]
    pub fn result_f32(&self) -> f32 {
        match self.result {
            0 => 0.0,
            1 => 0.5,
            2 => 1.0,
            _ => -1.0,
        }
    }

    /// Decodes packed pieces as `(sq_stm, is_opp, piece_type)`.
    pub fn decode_pieces(&self) -> Result<Vec<(u8, bool, PieceType)>, String> {
        let count = self.occ.count_ones() as usize;
        if count > 32 {
            return Err(format!("too many occupied squares: {count}"));
        }
        let mut out = Vec::with_capacity(count);
        let mut occ = self.occ;
        let mut idx = 0usize;
        while occ != 0 {
            let sq = occ.trailing_zeros() as u8;
            occ &= occ - 1;
            let byte = self.pcs[idx >> 1];
            let nibble = if (idx & 1) == 0 {
                byte & 0x0F
            } else {
                byte >> 4
            };
            let is_opp = (nibble & 0x08) != 0;
            let pt_idx = (nibble & 0x07) as usize;
            let pt = match pt_idx {
                0 => PieceType::Pawn,
                1 => PieceType::Knight,
                2 => PieceType::Bishop,
                3 => PieceType::Rook,
                4 => PieceType::Queen,
                5 => PieceType::King,
                other => return Err(format!("invalid piece type nibble {other} at index {idx}")),
            };
            out.push((sq, is_opp, pt));
            idx += 1;
        }
        Ok(out)
    }

    /// Validates structural integrity of a `BulletChessBoard` record.
    pub fn validate(&self) -> Result<(), String> {
        if self.result > 2 {
            return Err(format!("invalid result code: {}", self.result));
        }
        if self.ksq >= 64 || self.opp_ksq >= 64 {
            return Err(format!(
                "king square out of range: ksq={}, opp_ksq={}",
                self.ksq, self.opp_ksq
            ));
        }
        let pieces = self.decode_pieces()?;
        let mut our_kings = Vec::new();
        let mut opp_kings = Vec::new();
        for &(sq, is_opp, pt) in &pieces {
            if pt == PieceType::King {
                if is_opp {
                    opp_kings.push(sq);
                } else {
                    our_kings.push(sq);
                }
            } else if pt == PieceType::Pawn && !(8..56).contains(&sq) {
                return Err(format!("pawn on back rank square {sq}"));
            }
        }
        if our_kings.len() != 1 || opp_kings.len() != 1 {
            return Err(format!(
                "invalid king counts: stm={}, opp={}",
                our_kings.len(),
                opp_kings.len()
            ));
        }
        if our_kings[0] != self.ksq {
            return Err(format!(
                "ksq mismatch: field={}, board={}",
                self.ksq, our_kings[0]
            ));
        }
        let expected_opp_ksq = opp_kings[0] ^ 56;
        if expected_opp_ksq != self.opp_ksq {
            return Err(format!(
                "opp_ksq mismatch: field={}, expected={}",
                self.opp_ksq, expected_opp_ksq
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct DatagenConfig {
    pub threads: usize,
    pub nodes: u64,
    pub target_positions: u64,
    pub out_dir: PathBuf,
    pub hash_mb: usize,
    pub shard_size: u64,
    pub seed: u64,
    pub time_limit_secs: Option<u64>,
}

impl Default for DatagenConfig {
    fn default() -> Self {
        let now_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        DatagenConfig {
            threads: DEFAULT_THREADS,
            nodes: DEFAULT_NODES,
            target_positions: DEFAULT_POSITIONS,
            out_dir: PathBuf::from("trainer/data/v8_selfplay"),
            hash_mb: DEFAULT_HASH_MB,
            shard_size: DEFAULT_SHARD_SIZE,
            seed: now_seed,
            time_limit_secs: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DatagenStats {
    pub games_completed: u64,
    pub openings_rejected: u64,
    pub positions_written: u64,
    pub bytes_written: u64,
    pub elapsed_secs: f64,
    pub white_wins: u64,
    pub draws: u64,
    pub black_wins: u64,
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline(always)]
    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() as usize) % upper_exclusive
    }
}

static SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_stop_signal(_sig: std::os::raw::c_int) {
    SIGNAL_STOP.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    extern "C" {
        fn signal(
            signum: std::os::raw::c_int,
            handler: extern "C" fn(std::os::raw::c_int),
        ) -> usize;
    }
    const SIGINT: std::os::raw::c_int = 2;
    const SIGTERM: std::os::raw::c_int = 15;
    SIGNAL_STOP.store(false, Ordering::SeqCst);
    unsafe {
        let _ = signal(SIGINT, handle_stop_signal);
        let _ = signal(SIGTERM, handle_stop_signal);
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {
    SIGNAL_STOP.store(false, Ordering::SeqCst);
}

struct ShardWriter {
    out_dir: PathBuf,
    shard_size: u64,
    target_positions: u64,
    next_shard_idx: usize,
    cur_shard_positions: u64,
    /// Total accepted positions (already flushed to shards + held in `mix_buf`).
    total_positions: u64,
    total_bytes: u64,
    writer: Option<BufWriter<File>>,
    mix_buf: Vec<BulletChessBoard>,
    mix_cap: usize,
    rng: SplitMix64,
}

impl ShardWriter {
    fn new(
        out_dir: PathBuf,
        shard_size: u64,
        target_positions: u64,
        seed: u64,
    ) -> io::Result<Self> {
        fs::create_dir_all(&out_dir)?;
        let next_shard_idx = find_next_shard_index(&out_dir)?;
        let mix_cap = LIVE_MIX_BUFFER_CAP.min(target_positions.max(1) as usize);
        Ok(ShardWriter {
            out_dir,
            shard_size: shard_size.max(1),
            target_positions: target_positions.max(1),
            next_shard_idx,
            cur_shard_positions: 0,
            total_positions: 0,
            total_bytes: 0,
            writer: None,
            mix_buf: Vec::with_capacity(mix_cap),
            mix_cap,
            rng: SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678),
        })
    }

    fn open_next_shard(&mut self) -> io::Result<()> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
            w.get_ref().sync_data()?;
        }
        let path = self
            .out_dir
            .join(format!("shard_{:04}.data", self.next_shard_idx));
        let file = File::create(&path)?;
        self.next_shard_idx += 1;
        self.cur_shard_positions = 0;
        self.writer = Some(BufWriter::with_capacity(WRITER_BUF_BYTES, file));
        Ok(())
    }

    fn write_raw_record(&mut self, rec: &BulletChessBoard) -> io::Result<()> {
        if self.writer.is_none() || self.cur_shard_positions >= self.shard_size {
            self.open_next_shard()?;
        }
        let w = self.writer.as_mut().expect("active shard writer");
        w.write_all(&rec.to_bytes())?;
        self.cur_shard_positions += 1;
        self.total_bytes += 32;
        Ok(())
    }

    fn write_game(&mut self, records: &[BulletChessBoard]) -> io::Result<u64> {
        if records.is_empty() || self.total_positions >= self.target_positions {
            return Ok(0);
        }
        let remaining_target = (self.target_positions - self.total_positions) as usize;
        let to_accept = records.len().min(remaining_target);

        for rec in &records[..to_accept] {
            if self.mix_buf.len() < self.mix_cap {
                self.mix_buf.push(*rec);
            } else {
                let idx = self.rng.next_usize(self.mix_cap);
                let evicted = mem::replace(&mut self.mix_buf[idx], *rec);
                self.write_raw_record(&evicted)?;
            }
            self.total_positions += 1;
        }
        Ok(to_accept as u64)
    }

    fn finish(&mut self) -> io::Result<()> {
        // Fisher-Yates shuffle remaining records in `mix_buf` and drain cleanly to shards.
        let n = self.mix_buf.len();
        for i in (1..n).rev() {
            let j = self.rng.next_usize(i + 1);
            self.mix_buf.swap(i, j);
        }
        let pending = mem::take(&mut self.mix_buf);
        for rec in &pending {
            self.write_raw_record(rec)?;
        }
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
            w.get_ref().sync_data()?;
        }
        Ok(())
    }
}

fn find_next_shard_index(dir: &Path) -> io::Result<usize> {
    let mut max_idx: Option<usize> = None;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(rest) = name_str.strip_prefix("shard_") {
            if let Some(num_str) = rest.strip_suffix(".data") {
                if let Ok(idx) = num_str.parse::<usize>() {
                    max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                }
            }
        }
    }
    Ok(max_idx.map_or(0, |m| m + 1))
}

#[inline]
fn is_threefold(history: &[u64], hash: u64) -> bool {
    history.iter().filter(|&&h| h == hash).count() >= 3
}

fn format_hms(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn play_single_game(
    searcher: &mut LocalDatagenSearcher,
    net: &nnue::Network,
    rng: &mut SplitMix64,
    soft_nodes: u64,
    hard_nodes: u64,
    stop: &AtomicBool,
    history: &mut Vec<u64>,
    game_records: &mut Vec<(BulletChessBoard, Color)>,
    rejected_openings: &AtomicU64,
) -> Option<GameResult> {
    let tables = attacks::tables();

    // 1. Generate a balanced random opening (8 or 9 random legal half-moves).
    let mut pos = loop {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        let mut candidate = Position::startpos();
        history.clear();
        history.push(candidate.hash);
        let random_plies = 8 + (rng.next_u64() & 1) as usize;
        let mut valid_opening = true;
        let mut moves = MoveList::new();

        for _ in 0..random_plies {
            moves.clear();
            generate_legal_moves(&candidate, &mut moves);
            if moves.is_empty() {
                valid_opening = false;
                break;
            }
            let choice = moves.as_slice()[rng.next_usize(moves.len())];
            candidate.make_move(choice);
            history.push(candidate.hash);
            if eval::is_insufficient_material(&candidate) {
                valid_opening = false;
                break;
            }
        }

        if !valid_opening {
            rejected_openings.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        moves.clear();
        generate_legal_moves(&candidate, &mut moves);
        if moves.is_empty() || is_threefold(history, candidate.hash) {
            rejected_openings.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        searcher.clear_for_new_game();
        let probe = searcher.search_nodes(
            &mut candidate,
            history,
            net,
            OPENING_EVAL_SOFT_NODES,
            OPENING_EVAL_HARD_NODES,
            stop,
        );
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        if probe.best_move.is_none() || probe.score.abs() > MAX_OPENING_EVAL_CP {
            rejected_openings.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        break candidate;
    };

    // 2. Self-play loop after the random opening.
    game_records.clear();
    let mut win_w_streak = 0u32;
    let mut win_b_streak = 0u32;
    let mut draw_streak = 0u32;
    let mut game_ply = history.len().saturating_sub(1) as u32;
    let mut legal_buf = MoveList::new();

    let result = loop {
        if stop.load(Ordering::Relaxed) {
            return None;
        }

        let in_check = pos.in_check(tables);
        let res = searcher.search_nodes(&mut pos, history, net, soft_nodes, hard_nodes, stop);
        if stop.load(Ordering::Relaxed) {
            return None;
        }

        let Some(best_move) = res.best_move else {
            break if in_check {
                if pos.side_to_move == Color::White {
                    GameResult::BlackWin
                } else {
                    GameResult::WhiteWin
                }
            } else {
                GameResult::Draw
            };
        };

        let score = res.score;
        let is_quiet_move = !best_move.is_capture() && !best_move.is_promotion();
        if !in_check && is_quiet_move && score.abs() < MAX_SAVED_SCORE_ABS {
            let rec = BulletChessBoard::from_position(&pos, score as i16, GameResult::Draw);
            game_records.push((rec, pos.side_to_move));
        }

        // Adjudication checks.
        let white_score = if pos.side_to_move == Color::White {
            score
        } else {
            -score
        };
        if white_score >= WIN_ADJ_SCORE {
            win_w_streak += 1;
            win_b_streak = 0;
            if win_w_streak >= WIN_ADJ_STREAK {
                break GameResult::WhiteWin;
            }
        } else if white_score <= -WIN_ADJ_SCORE {
            win_b_streak += 1;
            win_w_streak = 0;
            if win_b_streak >= WIN_ADJ_STREAK {
                break GameResult::BlackWin;
            }
        } else {
            win_w_streak = 0;
            win_b_streak = 0;
        }

        if game_ply >= DRAW_ADJ_MIN_PLY && score.abs() <= DRAW_ADJ_SCORE {
            draw_streak += 1;
            if draw_streak >= DRAW_ADJ_STREAK {
                break GameResult::Draw;
            }
        } else {
            draw_streak = 0;
        }

        pos.make_move(best_move);
        history.push(pos.hash);
        game_ply += 1;

        if pos.halfmove_clock >= 100
            || eval::is_insufficient_material(&pos)
            || is_threefold(history, pos.hash)
            || game_ply >= MAX_GAME_PLY
        {
            break GameResult::Draw;
        }

        legal_buf.clear();
        generate_legal_moves(&pos, &mut legal_buf);
        if legal_buf.is_empty() {
            break if pos.in_check(tables) {
                if pos.side_to_move == Color::White {
                    GameResult::BlackWin
                } else {
                    GameResult::WhiteWin
                }
            } else {
                GameResult::Draw
            };
        }
    };

    for (rec, stm) in game_records.iter_mut() {
        rec.set_result(*stm, result);
    }

    Some(result)
}

/// Runs multi-threaded lock-free self-play data generation into `bulletformat` shard files.
pub fn run_datagen(
    config: &DatagenConfig,
    external_stop: Option<Arc<AtomicBool>>,
) -> io::Result<DatagenStats> {
    attacks::init();
    install_signal_handlers();

    let net = nnue::embedded();
    let threads = config.threads.max(1);
    let soft_nodes = config.nodes.max(1);
    let hard_nodes = (soft_nodes.saturating_mul(6)).max(soft_nodes.saturating_add(4_096));
    let target_positions = config.target_positions.max(1);

    let writer = Arc::new(Mutex::new(ShardWriter::new(
        config.out_dir.clone(),
        config.shard_size,
        target_positions,
        config.seed,
    )?));
    let stop = Arc::new(AtomicBool::new(false));
    let games_done = Arc::new(AtomicU64::new(0));
    let pos_written = Arc::new(AtomicU64::new(0));
    let bytes_written = Arc::new(AtomicU64::new(0));
    let rejected_openings = Arc::new(AtomicU64::new(0));
    let white_wins = Arc::new(AtomicU64::new(0));
    let draws = Arc::new(AtomicU64::new(0));
    let black_wins = Arc::new(AtomicU64::new(0));

    println!(
        "tyagas datagen | threads={threads} | nodes={soft_nodes} (hard={hard_nodes}) | \
         target={target_positions} | hash={}/t MB | shard={} | out={}",
        config.hash_mb,
        config.shard_size,
        config.out_dir.display()
    );
    let _ = io::stdout().flush();

    let start = Instant::now();
    let mut last_report = start;

    let write_err: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));

    thread::scope(|scope| {
        for tid in 0..threads {
            let net_ref = Arc::clone(&net);
            let writer_ref = Arc::clone(&writer);
            let stop_ref = Arc::clone(&stop);
            let games_ref = Arc::clone(&games_done);
            let pos_ref = Arc::clone(&pos_written);
            let bytes_ref = Arc::clone(&bytes_written);
            let rej_ref = Arc::clone(&rejected_openings);
            let ww_ref = Arc::clone(&white_wins);
            let dd_ref = Arc::clone(&draws);
            let bw_ref = Arc::clone(&black_wins);
            let err_ref = Arc::clone(&write_err);
            let hash_mb = config.hash_mb;
            let worker_seed = config
                .seed
                .wrapping_add((tid as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));

            scope.spawn(move || {
                let mut searcher = LocalDatagenSearcher::new(hash_mb);
                let mut rng = SplitMix64(worker_seed);
                let mut history = Vec::with_capacity(512);
                let mut game_records: Vec<(BulletChessBoard, Color)> = Vec::with_capacity(256);
                let mut batch: Vec<BulletChessBoard> = Vec::with_capacity(256);

                while !stop_ref.load(Ordering::Relaxed) {
                    if pos_ref.load(Ordering::Relaxed) >= target_positions {
                        stop_ref.store(true, Ordering::Relaxed);
                        break;
                    }

                    let Some(outcome) = play_single_game(
                        &mut searcher,
                        &net_ref,
                        &mut rng,
                        soft_nodes,
                        hard_nodes,
                        &stop_ref,
                        &mut history,
                        &mut game_records,
                        &rej_ref,
                    ) else {
                        break;
                    };

                    match outcome {
                        GameResult::WhiteWin => ww_ref.fetch_add(1, Ordering::Relaxed),
                        GameResult::Draw => dd_ref.fetch_add(1, Ordering::Relaxed),
                        GameResult::BlackWin => bw_ref.fetch_add(1, Ordering::Relaxed),
                    };
                    games_ref.fetch_add(1, Ordering::Relaxed);

                    if !game_records.is_empty() {
                        batch.clear();
                        batch.extend(game_records.iter().map(|(rec, _)| *rec));
                        let mut guard = writer_ref.lock().unwrap();
                        match guard.write_game(&batch) {
                            Ok(n) => {
                                pos_ref.fetch_add(n, Ordering::Relaxed);
                                bytes_ref.fetch_add(n * 32, Ordering::Relaxed);
                                if guard.total_positions >= target_positions {
                                    stop_ref.store(true, Ordering::Relaxed);
                                }
                            }
                            Err(e) => {
                                let mut eg = err_ref.lock().unwrap();
                                if eg.is_none() {
                                    *eg = Some(e);
                                }
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                }
            });
        }

        // Monitor loop: stop conditions + 5s progress reporting.
        loop {
            if SIGNAL_STOP.load(Ordering::Relaxed)
                || external_stop
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
                || pos_written.load(Ordering::Relaxed) >= target_positions
                || config
                    .time_limit_secs
                    .is_some_and(|limit| start.elapsed().as_secs_f64() >= limit as f64)
            {
                stop.store(true, Ordering::SeqCst);
                break;
            }

            if last_report.elapsed() >= Duration::from_secs(PROGRESS_INTERVAL_SECS) {
                let elapsed = start.elapsed().as_secs_f64().max(0.001);
                let g = games_done.load(Ordering::Relaxed);
                let p = pos_written.load(Ordering::Relaxed);
                let b = bytes_written.load(Ordering::Relaxed);
                let speed = p as f64 / elapsed;
                let eta_str = if speed > 1.0 && p < target_positions {
                    format_hms(((target_positions - p) as f64 / speed) as u64)
                } else {
                    "00:00:00".to_string()
                };
                println!(
                    "[{}] games={} | pos={}/{} | speed={:.0} pos/s | eta={} | size={:.2} MB",
                    format_hms(elapsed as u64),
                    g,
                    p,
                    target_positions,
                    speed,
                    eta_str,
                    b as f64 / (1024.0 * 1024.0)
                );
                let _ = io::stdout().flush();
                last_report = Instant::now();
            }

            thread::sleep(Duration::from_millis(100));
        }
    });

    // Workers have all joined cleanly; flush and sync final shard.
    writer.lock().unwrap().finish()?;

    if let Some(err) = write_err.lock().unwrap().take() {
        return Err(err);
    }

    let elapsed = start.elapsed().as_secs_f64().max(0.001);
    let stats = DatagenStats {
        games_completed: games_done.load(Ordering::Relaxed),
        openings_rejected: rejected_openings.load(Ordering::Relaxed),
        positions_written: pos_written.load(Ordering::Relaxed),
        bytes_written: bytes_written.load(Ordering::Relaxed),
        elapsed_secs: elapsed,
        white_wins: white_wins.load(Ordering::Relaxed),
        draws: draws.load(Ordering::Relaxed),
        black_wins: black_wins.load(Ordering::Relaxed),
    };
    let speed = stats.positions_written as f64 / elapsed;
    println!(
        "Done [{}] games={} (W={} D={} B={}) | rej={} | pos={} | speed={:.0} pos/s | size={:.2} MB",
        format_hms(elapsed as u64),
        stats.games_completed,
        stats.white_wins,
        stats.draws,
        stats.black_wins,
        stats.openings_rejected,
        stats.positions_written,
        speed,
        stats.bytes_written as f64 / (1024.0 * 1024.0)
    );
    let _ = io::stdout().flush();

    Ok(stats)
}

#[derive(Clone, Debug)]
pub struct ShuffleConfig {
    pub input: PathBuf,
    pub output: PathBuf,
    pub buckets: usize,
    pub shard_size: u64,
    pub seed: u64,
}

impl Default for ShuffleConfig {
    fn default() -> Self {
        let now_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xCAFE_BABE_1234_5678);
        ShuffleConfig {
            input: PathBuf::from("trainer/data/v8_selfplay"),
            output: PathBuf::from("trainer/data/v8_selfplay_shuffled"),
            buckets: DEFAULT_SHUFFLE_BUCKETS,
            shard_size: DEFAULT_SHARD_SIZE,
            seed: now_seed,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ShuffleStats {
    pub input_files: usize,
    pub output_files: usize,
    pub total_records: u64,
    pub elapsed_secs: f64,
}

fn collect_input_data_files(input: &Path) -> io::Result<Vec<PathBuf>> {
    if input.is_file() {
        let len = fs::metadata(input)?.len();
        if len % 32 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("input file '{}' size {len} is not a multiple of 32", input.display()),
            ));
        }
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("input path not found: '{}'", input.display()),
        ));
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(input)? {
        let p = entry?.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("data") {
            let len = fs::metadata(&p)?.len();
            if len % 32 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("input shard '{}' size {len} is not a multiple of 32", p.display()),
                ));
            }
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no .data files found in '{}'", input.display()),
        ));
    }
    Ok(files)
}

/// 2-pass out-of-core global shuffler for headerless 32-byte `bulletformat` `.data` files.
/// Pass 1 scatters records uniformly across `buckets` temp files; Pass 2 Fisher-Yates
/// shuffles each bucket in memory and writes sequential `shard_XXXX.data` (or a single `.data`).
pub fn shuffle_dataset(config: &ShuffleConfig) -> io::Result<ShuffleStats> {
    let start = Instant::now();
    let input_files = collect_input_data_files(&config.input)?;
    let num_buckets = config.buckets.clamp(1, 256);
    let shard_size = config.shard_size.max(1);
    let single_file_output = config
        .output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("data"));

    let tmp_parent = if single_file_output {
        config
            .output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        fs::create_dir_all(&config.output)?;
        config.output.clone()
    };
    if single_file_output {
        fs::create_dir_all(&tmp_parent)?;
    }

    let tmp_dir = tmp_parent.join(format!(
        ".shuffle_tmp_{}_{}",
        std::process::id(),
        config.seed
    ));
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> io::Result<ShuffleStats> {
        let mut rng = SplitMix64(config.seed);
        let mut bucket_paths = Vec::with_capacity(num_buckets);
        let mut bucket_writers = Vec::with_capacity(num_buckets);
        for b in 0..num_buckets {
            let bp = tmp_dir.join(format!("bucket_{b:04}.tmp"));
            let f = File::create(&bp)?;
            bucket_paths.push(bp);
            bucket_writers.push(BufWriter::with_capacity(64 * 1024, f));
        }

        // Pass 1: Scatter all 32-byte records randomly into K buckets.
        let mut total_records = 0u64;
        let mut read_buf = vec![0u8; 32 * 4096];
        for (fi, path) in input_files.iter().enumerate() {
            let mut reader = BufReader::with_capacity(256 * 1024, File::open(path)?);
            let mut carry = 0usize;
            loop {
                let n = reader.read(&mut read_buf[carry..])?;
                if n == 0 {
                    if carry != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("truncated 32-byte record in '{}'", path.display()),
                        ));
                    }
                    break;
                }
                let avail = carry + n;
                let full_bytes = (avail / 32) * 32;
                for rec in read_buf[..full_bytes].chunks_exact(32) {
                    let b = rng.next_usize(num_buckets);
                    bucket_writers[b].write_all(rec)?;
                    total_records += 1;
                }
                carry = avail - full_bytes;
                if carry > 0 {
                    read_buf.copy_within(full_bytes..avail, 0);
                }
            }
            if (fi + 1) % 4 == 0 || fi + 1 == input_files.len() {
                println!(
                    "shuffle pass 1/2: files={}/{} | records={}",
                    fi + 1,
                    input_files.len(),
                    total_records
                );
                let _ = io::stdout().flush();
            }
        }
        for mut bw in bucket_writers {
            bw.flush()?;
        }

        // Pass 2: Fisher-Yates shuffle each bucket in memory and write final output.
        let mut output_files = 0usize;
        let mut cur_writer: Option<BufWriter<File>> = None;
        let mut cur_shard_records = 0u64;
        let mut written_total = 0u64;

        let open_out = |w_opt: &mut Option<BufWriter<File>>,
                            shard_idx: &mut usize,
                            cur_cnt: &mut u64|
         -> io::Result<()> {
            if let Some(mut w) = w_opt.take() {
                w.flush()?;
                w.get_ref().sync_data()?;
            }
            let out_path = if single_file_output {
                config.output.clone()
            } else {
                config.output.join(format!("shard_{:04}.data", *shard_idx))
            };
            let f = File::create(&out_path)?;
            *shard_idx += 1;
            *cur_cnt = 0;
            *w_opt = Some(BufWriter::with_capacity(WRITER_BUF_BYTES, f));
            Ok(())
        };

        let mut recs: Vec<[u8; 32]> = Vec::new();
        for (bi, bp) in bucket_paths.iter().enumerate() {
            let raw = fs::read(bp)?;
            if raw.len() % 32 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bucket '{}' misaligned", bp.display()),
                ));
            }
            let count = raw.len() / 32;
            recs.clear();
            recs.reserve(count);
            for chunk in raw.chunks_exact(32) {
                let mut arr = [0u8; 32];
                arr.copy_from_slice(chunk);
                recs.push(arr);
            }
            drop(raw);

            for i in (1..recs.len()).rev() {
                let j = rng.next_usize(i + 1);
                recs.swap(i, j);
            }

            for rec in &recs {
                if cur_writer.is_none() || (!single_file_output && cur_shard_records >= shard_size)
                {
                    open_out(&mut cur_writer, &mut output_files, &mut cur_shard_records)?;
                }
                cur_writer
                    .as_mut()
                    .expect("active shuffle output writer")
                    .write_all(rec)?;
                cur_shard_records += 1;
                written_total += 1;
            }
            let _ = fs::remove_file(bp);

            if (bi + 1) % 16 == 0 || bi + 1 == bucket_paths.len() {
                println!(
                    "shuffle pass 2/2: buckets={}/{} | written={}/{}",
                    bi + 1,
                    bucket_paths.len(),
                    written_total,
                    total_records
                );
                let _ = io::stdout().flush();
            }
        }

        if let Some(mut w) = cur_writer.take() {
            w.flush()?;
            w.get_ref().sync_data()?;
        }

        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "Shuffle complete in {:.2}s | in_files={} | out_files={} | records={}",
            elapsed,
            input_files.len(),
            output_files,
            written_total
        );
        let _ = io::stdout().flush();

        Ok(ShuffleStats {
            input_files: input_files.len(),
            output_files,
            total_records: written_total,
            elapsed_secs: elapsed,
        })
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    res
}
