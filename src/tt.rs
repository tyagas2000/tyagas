use std::mem;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::search::MATE_THRESHOLD;
use crate::types::Move;

pub const DEFAULT_HASH_MB: usize = 64;
pub const MIN_HASH_MB: usize = 1;
pub const MAX_HASH_MB: usize = 4096;
const MIN_ENTRIES: usize = 1024;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

impl Bound {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Bound {
        match v {
            1 => Bound::Exact,
            2 => Bound::Lower,
            3 => Bound::Upper,
            _ => Bound::None,
        }
    }
}

/// Unpacked 16-byte transposition table entry view.
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub struct TTEntry {
    pub key: u64,
    pub best_move: u16,
    pub score: i16,
    pub depth: u8,
    pub bound: u8,
    pub age: u8,
    pub _pad: u8,
}

impl TTEntry {
    #[inline(always)]
    pub const fn bound(&self) -> Bound {
        Bound::from_u8(self.bound)
    }

    #[inline(always)]
    pub const fn best_move(&self) -> Move {
        Move(self.best_move)
    }
}

/// Lock-free 16-byte atomic TT slot using Robert Hyatt's XOR hashing trick:
/// `key` stores `position_key ^ data` so torn concurrent reads fail the key check cleanly.
#[repr(C)]
pub struct AtomicTTEntry {
    key: AtomicU64,
    data: AtomicU64,
}

impl AtomicTTEntry {
    #[inline(always)]
    fn zeroed() -> Self {
        AtomicTTEntry {
            key: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

#[inline(always)]
const fn pack_entry(best_move: u16, score: i16, depth: u8, bound: u8, age: u8) -> u64 {
    (best_move as u64)
        | ((score as u16 as u64) << 16)
        | ((depth as u64) << 32)
        | ((bound as u64) << 40)
        | ((age as u64) << 48)
}

#[inline(always)]
const fn unpack_entry(key: u64, data: u64) -> TTEntry {
    TTEntry {
        key,
        best_move: (data & 0xFFFF) as u16,
        score: ((data >> 16) & 0xFFFF) as u16 as i16,
        depth: ((data >> 32) & 0xFF) as u8,
        bound: ((data >> 40) & 0xFF) as u8,
        age: ((data >> 48) & 0xFF) as u8,
        _pad: 0,
    }
}

/// Adjusts a search score to be stored relative to the root of the TT subtree (mate-ply invariant).
#[inline(always)]
pub fn score_to_tt(score: i32, ply: usize) -> i16 {
    if score >= MATE_THRESHOLD {
        (score + ply as i32) as i16
    } else if score <= -MATE_THRESHOLD {
        (score - ply as i32) as i16
    } else {
        score as i16
    }
}

/// Restores a TT-stored score back to the current search ply.
#[inline(always)]
pub fn score_from_tt(score: i16, ply: usize) -> i32 {
    let s = score as i32;
    if s >= MATE_THRESHOLD {
        s - ply as i32
    } else if s <= -MATE_THRESHOLD {
        s + ply as i32
    } else {
        s
    }
}

fn entry_count_for_mb(mb: usize) -> usize {
    let clamped_mb = mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
    let bytes = clamped_mb.saturating_mul(1024 * 1024);
    let raw_count = (bytes / mem::size_of::<AtomicTTEntry>()).max(MIN_ENTRIES);
    if raw_count.is_power_of_two() {
        raw_count
    } else {
        raw_count.next_power_of_two() >> 1
    }
}

fn alloc_entries(count: usize) -> Vec<AtomicTTEntry> {
    let mut entries = Vec::with_capacity(count);
    entries.resize_with(count, AtomicTTEntry::zeroed);
    entries
}

pub struct TranspositionTable {
    entries: Vec<AtomicTTEntry>,
    mask: usize,
    age: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let count = entry_count_for_mb(mb);
        TranspositionTable {
            entries: alloc_entries(count),
            mask: count - 1,
            age: AtomicU8::new(0),
        }
    }

    pub fn resize(&mut self, mb: usize) {
        let count = entry_count_for_mb(mb);
        if count != self.entries.len() {
            self.entries = alloc_entries(count);
            self.mask = count - 1;
            self.age.store(0, Ordering::Relaxed);
        }
    }

    pub fn clear(&self) {
        for slot in &self.entries {
            slot.key.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
        self.age.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    pub fn age(&self) -> u8 {
        self.age.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let slot = &self.entries[(key as usize) & self.mask];
        let data = slot.data.load(Ordering::Relaxed);
        let stored_key = slot.key.load(Ordering::Relaxed);
        if (stored_key ^ data) == key {
            let entry = unpack_entry(key, data);
            if entry.bound != Bound::None as u8 {
                return Some(entry);
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(
        &self,
        key: u64,
        best_move: Move,
        score: i32,
        depth: u32,
        bound: Bound,
        ply: usize,
    ) {
        let slot = &self.entries[(key as usize) & self.mask];
        let old_data = slot.data.load(Ordering::Relaxed);
        let old_key = slot.key.load(Ordering::Relaxed);
        let old_decoded_key = old_key ^ old_data;
        let old_entry = unpack_entry(old_decoded_key, old_data);

        let current_age = self.age.load(Ordering::Relaxed);
        let depth_u8 = depth.min(u8::MAX as u32) as u8;
        let same_key = old_decoded_key == key;

        let replace = old_entry.bound == Bound::None as u8
            || old_entry.age != current_age
            || (bound == Bound::Exact
                && (old_entry.bound != Bound::Exact as u8 || depth_u8 >= old_entry.depth))
            || (same_key
                && old_entry.bound != Bound::Exact as u8
                && depth_u8.saturating_add(2) >= old_entry.depth)
            || depth_u8 >= old_entry.depth;

        if replace {
            let saved_move = if same_key && best_move.0 == 0 {
                old_entry.best_move
            } else {
                best_move.0
            };
            let new_data = pack_entry(
                saved_move,
                score_to_tt(score, ply),
                depth_u8,
                bound as u8,
                current_age,
            );
            slot.key.store(key ^ new_data, Ordering::Relaxed);
            slot.data.store(new_data, Ordering::Relaxed);
        }
    }

    /// Returns table occupancy in permille (0..=1000) based on the first 1000 slots.
    pub fn hashfull(&self) -> usize {
        let sample = self.entries.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let current_age = self.age.load(Ordering::Relaxed);
        let used = self.entries[..sample]
            .iter()
            .filter(|slot| {
                let data = slot.data.load(Ordering::Relaxed);
                let bound = ((data >> 40) & 0xFF) as u8;
                let age = ((data >> 48) & 0xFF) as u8;
                bound != Bound::None as u8 && age == current_age
            })
            .count();
        used * 1000 / sample
    }
}
