use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::position::Position;
use crate::types::{Color, Move, PieceType, Square};

pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 512;
pub const OUTPUT_BUCKETS: usize = 8;
pub const QA: i16 = 255;
pub const QB: i16 = 64;
pub const SCALE: i32 = 400;

/// Raw parameter count in `i16` values:
/// `l0w` (768 * 512) + `l0b` (512) + `l1w` (8 * 1024) + `l1b` (8)
pub const RAW_NETWORK_I16S: usize =
    INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * 2 * HIDDEN_SIZE + OUTPUT_BUCKETS;
pub const RAW_NETWORK_BYTES: usize = RAW_NETWORK_I16S * 2;
/// `bullet_lib` pads binary exports to a 64-byte boundary.
pub const PADDED_NETWORK_BYTES: usize = (RAW_NETWORK_BYTES + 63) & !63;

/// Default trained NNUE weights embedded directly in the binary (`(768->512)x2->8` SCReLU).
pub const EMBEDDED_NETWORK_BYTES: &[u8] =
    include_bytes!("../trainer/checkpoints/tyagas-512-ob8/quantised.bin");

/// Maps total piece count (2..=32) to output bucket (0..=7), matching `bullet_lib::game::outputs::MaterialCount<8>`.
#[inline(always)]
pub const fn output_bucket(piece_count: u32) -> usize {
    let b = (piece_count.saturating_sub(2) / 4) as usize;
    if b < OUTPUT_BUCKETS {
        b
    } else {
        OUTPUT_BUCKETS - 1
    }
}

static EMBEDDED_NET: OnceLock<Arc<Network>> = OnceLock::new();

/// Returns a lazily decoded handle to the embedded default NNUE network.
pub fn embedded() -> Arc<Network> {
    Arc::clone(EMBEDDED_NET.get_or_init(|| {
        let net = Network::from_bytes(EMBEDDED_NETWORK_BYTES)
            .expect("embedded NNUE weights must be valid");
        Arc::from(net)
    }))
}

/// Feature index matching `bullet_lib::game::inputs::Chess768`.
#[inline(always)]
pub const fn feature_index(
    perspective: Color,
    piece_color: Color,
    piece_type: PieceType,
    sq: Square,
) -> usize {
    let color_offset = match (perspective, piece_color) {
        (Color::White, Color::White) | (Color::Black, Color::Black) => 0,
        _ => 384,
    };
    let mapped_sq = match perspective {
        Color::White => sq.index(),
        Color::Black => sq.index() ^ 56,
    };
    color_offset + piece_type.index() * 64 + mapped_sq
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub vals: [i16; HIDDEN_SIZE],
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator {
            vals: [0i16; HIDDEN_SIZE],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AccumulatorPair {
    pub white: Accumulator,
    pub black: Accumulator,
}

/// Perspective-based `(768 -> 512)x2 -> 1` (8 output buckets) SCReLU quantized NNUE network.
#[derive(Clone)]
#[repr(C, align(64))]
pub struct Network {
    pub feature_weights: [Accumulator; INPUT_SIZE],
    pub feature_bias: Accumulator,
    pub output_weights: [[i16; 2 * HIDDEN_SIZE]; OUTPUT_BUCKETS],
    pub output_bias: [i16; OUTPUT_BUCKETS],
}

impl Network {
    pub fn zeroed() -> Box<Network> {
        let mut v: Vec<Network> = Vec::with_capacity(1);
        let ptr = v.as_mut_ptr();
        // SAFETY: `Network` contains only `i16` arrays/scalars (all-zeros is a valid value).
        unsafe {
            std::ptr::write_bytes(ptr, 0, 1);
            v.set_len(1);
        }
        v.into_boxed_slice()
            .into_vec()
            .pop()
            .expect("single network element")
            .into()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Box<Network>, String> {
        if bytes.len() != RAW_NETWORK_BYTES && bytes.len() != PADDED_NETWORK_BYTES {
            return Err(format!(
                "invalid NNUE file size: {} bytes (expected {} raw or {} padded)",
                bytes.len(),
                RAW_NETWORK_BYTES,
                PADDED_NETWORK_BYTES
            ));
        }

        let mut net = Self::zeroed();
        let mut cursor = 0usize;

        let mut read_i16 = || -> i16 {
            let val = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            val
        };

        for feat in 0..INPUT_SIZE {
            for h in 0..HIDDEN_SIZE {
                net.feature_weights[feat].vals[h] = read_i16();
            }
        }
        for h in 0..HIDDEN_SIZE {
            net.feature_bias.vals[h] = read_i16();
        }
        for b in 0..OUTPUT_BUCKETS {
            for h in 0..(2 * HIDDEN_SIZE) {
                net.output_weights[b][h] = read_i16();
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            net.output_bias[b] = read_i16();
        }

        debug_assert_eq!(cursor, RAW_NETWORK_BYTES);
        Ok(net)
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Box<Network>, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read '{}': {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(RAW_NETWORK_BYTES);
        for feat in 0..INPUT_SIZE {
            for h in 0..HIDDEN_SIZE {
                out.extend_from_slice(&self.feature_weights[feat].vals[h].to_le_bytes());
            }
        }
        for h in 0..HIDDEN_SIZE {
            out.extend_from_slice(&self.feature_bias.vals[h].to_le_bytes());
        }
        for b in 0..OUTPUT_BUCKETS {
            for h in 0..(2 * HIDDEN_SIZE) {
                out.extend_from_slice(&self.output_weights[b][h].to_le_bytes());
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            out.extend_from_slice(&self.output_bias[b].to_le_bytes());
        }
        out
    }

    #[inline(always)]
    pub fn evaluate_scalar(
        &self,
        acc: &AccumulatorPair,
        side_to_move: Color,
        bucket: usize,
    ) -> i32 {
        debug_assert!(bucket < OUTPUT_BUCKETS);
        let (stm, ntm) = match side_to_move {
            Color::White => (&acc.white.vals, &acc.black.vals),
            Color::Black => (&acc.black.vals, &acc.white.vals),
        };
        let weights = &self.output_weights[bucket];

        let mut total = 0i64;
        for i in 0..HIDDEN_SIZE {
            let v = (stm[i].clamp(0, QA)) as i64;
            total += v * v * (weights[i] as i64);
        }
        for i in 0..HIDDEN_SIZE {
            let v = (ntm[i].clamp(0, QA)) as i64;
            total += v * v * (weights[HIDDEN_SIZE + i] as i64);
        }

        let output = total / (QA as i64) + (self.output_bias[bucket] as i64);
        ((output * SCALE as i64) / ((QA as i64) * (QB as i64))) as i32
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn evaluate_avx2_inner(
        &self,
        acc: &AccumulatorPair,
        side_to_move: Color,
        bucket: usize,
    ) -> i32 {
        use std::arch::x86_64::*;

        debug_assert!(bucket < OUTPUT_BUCKETS);
        let (stm, ntm) = match side_to_move {
            Color::White => (&acc.white.vals, &acc.black.vals),
            Color::Black => (&acc.black.vals, &acc.white.vals),
        };
        let weights = &self.output_weights[bucket];

        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();

        let accumulate = |vals: &[i16; HIDDEN_SIZE],
                          w_slice: &[i16],
                          s0: &mut __m256i,
                          s1: &mut __m256i| {
            let mut i = 0usize;
            while i < HIDDEN_SIZE {
                let raw = _mm256_loadu_si256(vals.as_ptr().add(i) as *const __m256i);
                let w = _mm256_loadu_si256(w_slice.as_ptr().add(i) as *const __m256i);
                let clamped = _mm256_min_epi16(_mm256_max_epi16(raw, zero), qa);

                let v_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(clamped));
                let w_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w));
                let vv_lo = _mm256_mullo_epi32(v_lo, v_lo);
                let p_lo_even = _mm256_mul_epi32(vv_lo, w_lo);
                let p_lo_odd = _mm256_mul_epi32(
                    _mm256_srli_epi64(vv_lo, 32),
                    _mm256_srli_epi64(w_lo, 32),
                );
                *s0 = _mm256_add_epi64(*s0, p_lo_even);
                *s1 = _mm256_add_epi64(*s1, p_lo_odd);

                let v_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(clamped, 1));
                let w_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w, 1));
                let vv_hi = _mm256_mullo_epi32(v_hi, v_hi);
                let p_hi_even = _mm256_mul_epi32(vv_hi, w_hi);
                let p_hi_odd = _mm256_mul_epi32(
                    _mm256_srli_epi64(vv_hi, 32),
                    _mm256_srli_epi64(w_hi, 32),
                );
                *s0 = _mm256_add_epi64(*s0, p_hi_even);
                *s1 = _mm256_add_epi64(*s1, p_hi_odd);

                i += 16;
            }
        };

        accumulate(stm, &weights[..HIDDEN_SIZE], &mut sum0, &mut sum1);
        accumulate(ntm, &weights[HIDDEN_SIZE..], &mut sum0, &mut sum1);

        let total_vec = _mm256_add_epi64(sum0, sum1);
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, total_vec);
        let total = lanes[0] + lanes[1] + lanes[2] + lanes[3];

        let output = total / (QA as i64) + (self.output_bias[bucket] as i64);
        ((output * SCALE as i64) / ((QA as i64) * (QB as i64))) as i32
    }

    #[cfg(target_arch = "x86_64")]
    pub fn evaluate_avx2(&self, acc: &AccumulatorPair, side_to_move: Color, bucket: usize) -> i32 {
        // SAFETY: Caller only runs on x86_64 when AVX2 is detected.
        unsafe { self.evaluate_avx2_inner(acc, side_to_move, bucket) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn evaluate_neon_inner(
        &self,
        acc: &AccumulatorPair,
        side_to_move: Color,
        bucket: usize,
    ) -> i32 {
        use std::arch::aarch64::*;

        debug_assert!(bucket < OUTPUT_BUCKETS);
        let (stm, ntm) = match side_to_move {
            Color::White => (&acc.white.vals, &acc.black.vals),
            Color::Black => (&acc.black.vals, &acc.white.vals),
        };
        let weights = &self.output_weights[bucket];

        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA);
        let mut sum0 = vdupq_n_s64(0);
        let mut sum1 = vdupq_n_s64(0);

        let accumulate = |vals: &[i16; HIDDEN_SIZE],
                          w_slice: &[i16],
                          s0: &mut int64x2_t,
                          s1: &mut int64x2_t| {
            let mut i = 0usize;
            while i < HIDDEN_SIZE {
                let raw = vld1q_s16(vals.as_ptr().add(i));
                let w = vld1q_s16(w_slice.as_ptr().add(i));
                let clamped = vminq_s16(vmaxq_s16(raw, zero), qa);

                // Clamp guarantees values in [0, 255], so squares fit cleanly in i32 [0, 65025].
                let v_lo = vget_low_s16(clamped);
                let v_hi = vget_high_s16(clamped);
                let vv_lo = vmull_s16(v_lo, v_lo);
                let vv_hi = vmull_s16(v_hi, v_hi);

                // Widen weights to i32 and multiply-accumulate in exact i64 (zero overflow for all i16).
                let w_lo = vmovl_s16(vget_low_s16(w));
                let w_hi = vmovl_s16(vget_high_s16(w));

                *s0 = vmlal_s32(*s0, vget_low_s32(vv_lo), vget_low_s32(w_lo));
                *s1 = vmlal_s32(*s1, vget_high_s32(vv_lo), vget_high_s32(w_lo));
                *s0 = vmlal_s32(*s0, vget_low_s32(vv_hi), vget_low_s32(w_hi));
                *s1 = vmlal_s32(*s1, vget_high_s32(vv_hi), vget_high_s32(w_hi));

                i += 8;
            }
        };

        accumulate(stm, &weights[..HIDDEN_SIZE], &mut sum0, &mut sum1);
        accumulate(ntm, &weights[HIDDEN_SIZE..], &mut sum0, &mut sum1);

        let total_vec = vaddq_s64(sum0, sum1);
        let total = vgetq_lane_s64(total_vec, 0) + vgetq_lane_s64(total_vec, 1);

        let output = total / (QA as i64) + (self.output_bias[bucket] as i64);
        ((output * SCALE as i64) / ((QA as i64) * (QB as i64))) as i32
    }

    #[inline(always)]
    pub fn evaluate(&self, acc: &AccumulatorPair, side_to_move: Color, bucket: usize) -> i32 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                return unsafe { self.evaluate_avx2_inner(acc, side_to_move, bucket) };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            return unsafe { self.evaluate_neon_inner(acc, side_to_move, bucket) };
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        self.evaluate_scalar(acc, side_to_move, bucket)
    }

    pub fn evaluate_position(&self, pos: &Position) -> i32 {
        let acc = AccumulatorPair::from_position(pos, self);
        let bucket = output_bucket(pos.all_occupancy.count());
        self.evaluate(&acc, pos.side_to_move, bucket)
    }
}

impl Accumulator {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn add_feature_avx2_inner(&mut self, idx: usize, net: &Network) {
        use std::arch::x86_64::*;
        let w = &net.feature_weights[idx].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let a = _mm256_loadu_si256(self.vals.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
            let r = _mm256_add_epi16(a, b);
            _mm256_storeu_si256(self.vals.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 16;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn add_feature_neon_inner(&mut self, idx: usize, net: &Network) {
        use std::arch::aarch64::*;
        let w = &net.feature_weights[idx].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let a = vld1q_s16(self.vals.as_ptr().add(i));
            let b = vld1q_s16(w.as_ptr().add(i));
            vst1q_s16(self.vals.as_mut_ptr().add(i), vaddq_s16(a, b));
            i += 8;
        }
    }

    #[inline(always)]
    pub fn add_feature(&mut self, idx: usize, net: &Network) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { self.add_feature_avx2_inner(idx, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { self.add_feature_neon_inner(idx, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let w = &net.feature_weights[idx].vals;
            for i in 0..HIDDEN_SIZE {
                self.vals[i] = self.vals[i].wrapping_add(w[i]);
            }
        }
    }

    #[inline(always)]
    pub fn sub_feature(&mut self, idx: usize, net: &Network) {
        let w = &net.feature_weights[idx].vals;
        for i in 0..HIDDEN_SIZE {
            self.vals[i] = self.vals[i].wrapping_sub(w[i]);
        }
    }

    #[inline(always)]
    pub fn sub1_add1_scalar(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        a1: usize,
        net: &Network,
    ) {
        let ws1 = &net.feature_weights[s1].vals;
        let wa1 = &net.feature_weights[a1].vals;
        for i in 0..HIDDEN_SIZE {
            dst.vals[i] = prev.vals[i].wrapping_sub(ws1[i]).wrapping_add(wa1[i]);
        }
    }

    #[inline(always)]
    pub fn sub2_add1_scalar(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        net: &Network,
    ) {
        let ws1 = &net.feature_weights[s1].vals;
        let ws2 = &net.feature_weights[s2].vals;
        let wa1 = &net.feature_weights[a1].vals;
        for i in 0..HIDDEN_SIZE {
            dst.vals[i] = prev.vals[i]
                .wrapping_sub(ws1[i])
                .wrapping_sub(ws2[i])
                .wrapping_add(wa1[i]);
        }
    }

    #[inline(always)]
    pub fn sub2_add2_scalar(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        a2: usize,
        net: &Network,
    ) {
        let ws1 = &net.feature_weights[s1].vals;
        let ws2 = &net.feature_weights[s2].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let wa2 = &net.feature_weights[a2].vals;
        for i in 0..HIDDEN_SIZE {
            dst.vals[i] = prev.vals[i]
                .wrapping_sub(ws1[i])
                .wrapping_sub(ws2[i])
                .wrapping_add(wa1[i])
                .wrapping_add(wa2[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sub1_add1_avx2_inner(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        a1: usize,
        net: &Network,
    ) {
        use std::arch::x86_64::*;
        let ws1 = &net.feature_weights[s1].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p = _mm256_loadu_si256(prev.vals.as_ptr().add(i) as *const __m256i);
            let rs1 = _mm256_loadu_si256(ws1.as_ptr().add(i) as *const __m256i);
            let ra1 = _mm256_loadu_si256(wa1.as_ptr().add(i) as *const __m256i);
            let r = _mm256_add_epi16(_mm256_sub_epi16(p, rs1), ra1);
            _mm256_storeu_si256(dst.vals.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 16;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sub2_add1_avx2_inner(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        net: &Network,
    ) {
        use std::arch::x86_64::*;
        let ws1 = &net.feature_weights[s1].vals;
        let ws2 = &net.feature_weights[s2].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p = _mm256_loadu_si256(prev.vals.as_ptr().add(i) as *const __m256i);
            let rs1 = _mm256_loadu_si256(ws1.as_ptr().add(i) as *const __m256i);
            let rs2 = _mm256_loadu_si256(ws2.as_ptr().add(i) as *const __m256i);
            let ra1 = _mm256_loadu_si256(wa1.as_ptr().add(i) as *const __m256i);
            let r = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, rs1), rs2), ra1);
            _mm256_storeu_si256(dst.vals.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 16;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sub2_add2_avx2_inner(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        a2: usize,
        net: &Network,
    ) {
        use std::arch::x86_64::*;
        let ws1 = &net.feature_weights[s1].vals;
        let ws2 = &net.feature_weights[s2].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let wa2 = &net.feature_weights[a2].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p = _mm256_loadu_si256(prev.vals.as_ptr().add(i) as *const __m256i);
            let rs1 = _mm256_loadu_si256(ws1.as_ptr().add(i) as *const __m256i);
            let rs2 = _mm256_loadu_si256(ws2.as_ptr().add(i) as *const __m256i);
            let ra1 = _mm256_loadu_si256(wa1.as_ptr().add(i) as *const __m256i);
            let ra2 = _mm256_loadu_si256(wa2.as_ptr().add(i) as *const __m256i);
            let r = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, rs1), rs2), ra1),
                ra2,
            );
            _mm256_storeu_si256(dst.vals.as_mut_ptr().add(i) as *mut __m256i, r);
            i += 16;
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn sub1_add1_avx2(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        a1: usize,
        net: &Network,
    ) {
        unsafe { Self::sub1_add1_avx2_inner(prev, dst, s1, a1, net) }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn sub2_add1_avx2(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        net: &Network,
    ) {
        unsafe { Self::sub2_add1_avx2_inner(prev, dst, s1, s2, a1, net) }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn sub2_add2_avx2(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        a2: usize,
        net: &Network,
    ) {
        unsafe { Self::sub2_add2_avx2_inner(prev, dst, s1, s2, a1, a2, net) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn sub1_add1_neon_inner(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        a1: usize,
        net: &Network,
    ) {
        use std::arch::aarch64::*;
        let ws1 = &net.feature_weights[s1].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p = vld1q_s16(prev.vals.as_ptr().add(i));
            let rs1 = vld1q_s16(ws1.as_ptr().add(i));
            let ra1 = vld1q_s16(wa1.as_ptr().add(i));
            vst1q_s16(dst.vals.as_mut_ptr().add(i), vaddq_s16(vsubq_s16(p, rs1), ra1));
            i += 8;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn sub2_add1_neon_inner(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        net: &Network,
    ) {
        use std::arch::aarch64::*;
        let ws1 = &net.feature_weights[s1].vals;
        let ws2 = &net.feature_weights[s2].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p = vld1q_s16(prev.vals.as_ptr().add(i));
            let rs1 = vld1q_s16(ws1.as_ptr().add(i));
            let rs2 = vld1q_s16(ws2.as_ptr().add(i));
            let ra1 = vld1q_s16(wa1.as_ptr().add(i));
            vst1q_s16(
                dst.vals.as_mut_ptr().add(i),
                vaddq_s16(vsubq_s16(vsubq_s16(p, rs1), rs2), ra1),
            );
            i += 8;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn sub2_add2_neon_inner(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        a2: usize,
        net: &Network,
    ) {
        use std::arch::aarch64::*;
        let ws1 = &net.feature_weights[s1].vals;
        let ws2 = &net.feature_weights[s2].vals;
        let wa1 = &net.feature_weights[a1].vals;
        let wa2 = &net.feature_weights[a2].vals;
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p = vld1q_s16(prev.vals.as_ptr().add(i));
            let rs1 = vld1q_s16(ws1.as_ptr().add(i));
            let rs2 = vld1q_s16(ws2.as_ptr().add(i));
            let ra1 = vld1q_s16(wa1.as_ptr().add(i));
            let ra2 = vld1q_s16(wa2.as_ptr().add(i));
            vst1q_s16(
                dst.vals.as_mut_ptr().add(i),
                vaddq_s16(vaddq_s16(vsubq_s16(vsubq_s16(p, rs1), rs2), ra1), ra2),
            );
            i += 8;
        }
    }

    #[inline(always)]
    pub fn sub1_add1(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        a1: usize,
        net: &Network,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { Self::sub1_add1_avx2_inner(prev, dst, s1, a1, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { Self::sub1_add1_neon_inner(prev, dst, s1, a1, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        Self::sub1_add1_scalar(prev, dst, s1, a1, net);
    }

    #[inline(always)]
    pub fn sub2_add1(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        net: &Network,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { Self::sub2_add1_avx2_inner(prev, dst, s1, s2, a1, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { Self::sub2_add1_neon_inner(prev, dst, s1, s2, a1, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        Self::sub2_add1_scalar(prev, dst, s1, s2, a1, net);
    }

    #[inline(always)]
    pub fn sub2_add2(
        prev: &Accumulator,
        dst: &mut Accumulator,
        s1: usize,
        s2: usize,
        a1: usize,
        a2: usize,
        net: &Network,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { Self::sub2_add2_avx2_inner(prev, dst, s1, s2, a1, a2, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { Self::sub2_add2_neon_inner(prev, dst, s1, s2, a1, a2, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        Self::sub2_add2_scalar(prev, dst, s1, s2, a1, a2, net);
    }
}

impl AccumulatorPair {
    pub fn from_position(pos: &Position, net: &Network) -> AccumulatorPair {
        let mut white = net.feature_bias;
        let mut black = net.feature_bias;

        for color in Color::ALL {
            for pt in PieceType::ALL {
                let mut bb = pos.pieces[color.index()][pt.index()];
                while bb.is_not_empty() {
                    let sq = bb.pop_lsb();
                    let wf = feature_index(Color::White, color, pt, sq);
                    let bf = feature_index(Color::Black, color, pt, sq);
                    white.add_feature(wf, net);
                    black.add_feature(bf, net);
                }
            }
        }

        AccumulatorPair { white, black }
    }
}

/// Pre-allocated stack of dual-perspective accumulators for O(1) push/pop during search.
pub struct AccumulatorStack {
    stack: Vec<AccumulatorPair>,
    idx: usize,
}

impl AccumulatorStack {
    pub fn new(pos: &Position, net: &Network, capacity: usize) -> AccumulatorStack {
        let mut stack = vec![AccumulatorPair::default(); capacity.max(2)];
        stack[0] = AccumulatorPair::from_position(pos, net);
        AccumulatorStack { stack, idx: 0 }
    }

    pub fn reset(&mut self, pos: &Position, net: &Network) {
        self.idx = 0;
        self.stack[0] = AccumulatorPair::from_position(pos, net);
    }

    #[inline(always)]
    pub fn current(&self) -> &AccumulatorPair {
        &self.stack[self.idx]
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        debug_assert!(self.idx > 0);
        self.idx -= 1;
    }

    /// Updates the accumulator stack incrementally for `m`. Must be called **before**
    /// `pos_before.make_move(m)`.
    #[inline(always)]
    pub fn push_move(&mut self, pos_before: &Position, m: Move, net: &Network) {
        let next_idx = self.idx + 1;
        if next_idx >= self.stack.len() {
            self.stack.push(AccumulatorPair::default());
        }

        let (head, tail) = self.stack.split_at_mut(next_idx);
        let prev = &head[self.idx];
        let dst = &mut tail[0];
        self.idx = next_idx;

        let us = pos_before.side_to_move;
        let them = us.flip();
        let from = m.from();
        let to = m.to();
        let flags = m.flags();

        match flags {
            Move::KING_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                Accumulator::sub2_add2(
                    &prev.white,
                    &mut dst.white,
                    feature_index(Color::White, us, PieceType::King, from),
                    feature_index(Color::White, us, PieceType::Rook, rook_from),
                    feature_index(Color::White, us, PieceType::King, to),
                    feature_index(Color::White, us, PieceType::Rook, rook_to),
                    net,
                );
                Accumulator::sub2_add2(
                    &prev.black,
                    &mut dst.black,
                    feature_index(Color::Black, us, PieceType::King, from),
                    feature_index(Color::Black, us, PieceType::Rook, rook_from),
                    feature_index(Color::Black, us, PieceType::King, to),
                    feature_index(Color::Black, us, PieceType::Rook, rook_to),
                    net,
                );
            }
            Move::QUEEN_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                Accumulator::sub2_add2(
                    &prev.white,
                    &mut dst.white,
                    feature_index(Color::White, us, PieceType::King, from),
                    feature_index(Color::White, us, PieceType::Rook, rook_from),
                    feature_index(Color::White, us, PieceType::King, to),
                    feature_index(Color::White, us, PieceType::Rook, rook_to),
                    net,
                );
                Accumulator::sub2_add2(
                    &prev.black,
                    &mut dst.black,
                    feature_index(Color::Black, us, PieceType::King, from),
                    feature_index(Color::Black, us, PieceType::Rook, rook_from),
                    feature_index(Color::Black, us, PieceType::King, to),
                    feature_index(Color::Black, us, PieceType::Rook, rook_to),
                    net,
                );
            }
            Move::EN_PASSANT => {
                let cap_sq = if us == Color::White {
                    Square(to.0 - 8)
                } else {
                    Square(to.0 + 8)
                };
                Accumulator::sub2_add1(
                    &prev.white,
                    &mut dst.white,
                    feature_index(Color::White, us, PieceType::Pawn, from),
                    feature_index(Color::White, them, PieceType::Pawn, cap_sq),
                    feature_index(Color::White, us, PieceType::Pawn, to),
                    net,
                );
                Accumulator::sub2_add1(
                    &prev.black,
                    &mut dst.black,
                    feature_index(Color::Black, us, PieceType::Pawn, from),
                    feature_index(Color::Black, them, PieceType::Pawn, cap_sq),
                    feature_index(Color::Black, us, PieceType::Pawn, to),
                    net,
                );
            }
            _ => {
                let moved_pt = pos_before.mailbox[from.index()]
                    .expect("piece on source square")
                    .piece_type();
                let placed_pt = m.promotion_piece().unwrap_or(moved_pt);

                if m.is_capture() {
                    let cap_pt = pos_before.mailbox[to.index()]
                        .expect("captured piece on target square")
                        .piece_type();
                    Accumulator::sub2_add1(
                        &prev.white,
                        &mut dst.white,
                        feature_index(Color::White, us, moved_pt, from),
                        feature_index(Color::White, them, cap_pt, to),
                        feature_index(Color::White, us, placed_pt, to),
                        net,
                    );
                    Accumulator::sub2_add1(
                        &prev.black,
                        &mut dst.black,
                        feature_index(Color::Black, us, moved_pt, from),
                        feature_index(Color::Black, them, cap_pt, to),
                        feature_index(Color::Black, us, placed_pt, to),
                        net,
                    );
                } else {
                    Accumulator::sub1_add1(
                        &prev.white,
                        &mut dst.white,
                        feature_index(Color::White, us, moved_pt, from),
                        feature_index(Color::White, us, placed_pt, to),
                        net,
                    );
                    Accumulator::sub1_add1(
                        &prev.black,
                        &mut dst.black,
                        feature_index(Color::Black, us, moved_pt, from),
                        feature_index(Color::Black, us, placed_pt, to),
                        net,
                    );
                }
            }
        }
    }
}
