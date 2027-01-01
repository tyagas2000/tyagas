use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, Move, PieceType, Square};

pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 512;
pub const KING_BUCKETS: usize = 8;
pub const OUTPUT_BUCKETS: usize = 8;
pub const QA: i16 = 255;
pub const QB: i16 = 64;
pub const SCALE: i32 = 400;

/// Horizontally mirrored 8-king-bucket layout (ranks 1..=8, files a..=d; e..=h mirrored via `sq ^ 7`).
/// Must match `trainer/src/main.rs::KING_BUCKET_LAYOUT` identically.
#[rustfmt::skip]
pub const KING_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3, // Rank 1: a1/h1, b1/g1, c1/f1, d1/e1
    4, 4, 5, 5, // Rank 2: a2-b2/g2-h2, c2-d2/e2-f2
    6, 6, 6, 6, // Rank 3
    6, 6, 6, 6, // Rank 4
    7, 7, 7, 7, // Rank 5
    7, 7, 7, 7, // Rank 6
    7, 7, 7, 7, // Rank 7
    7, 7, 7, 7, // Rank 8
];

/// Raw parameter count in `i16` values (legacy 1-king-bucket format):
/// `l0w` (768 * 512) + `l0b` (512) + `l1w` (8 * 1024) + `l1b` (8)
pub const RAW_NETWORK_I16S: usize =
    INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * 2 * HIDDEN_SIZE + OUTPUT_BUCKETS;
pub const RAW_NETWORK_BYTES: usize = RAW_NETWORK_I16S * 2;
/// `bullet_lib` pads binary exports to a 64-byte boundary.
pub const PADDED_NETWORK_BYTES: usize = (RAW_NETWORK_BYTES + 63) & !63;

/// Raw parameter count in `i16` values (v8 horizontally mirrored 8-king-bucket format):
/// `l0w` (8 * 768 * 512) + `l0b` (512) + `l1w` (8 * 1024) + `l1b` (8)
pub const KB_INPUT_SIZE: usize = KING_BUCKETS * INPUT_SIZE;
pub const KB_RAW_NETWORK_I16S: usize =
    KB_INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * 2 * HIDDEN_SIZE + OUTPUT_BUCKETS;
pub const KB_RAW_NETWORK_BYTES: usize = KB_RAW_NETWORK_I16S * 2;
pub const KB_PADDED_NETWORK_BYTES: usize = (KB_RAW_NETWORK_BYTES + 63) & !63;

/// Default trained NNUE weights embedded directly in the binary (`(768*8hm->512)x2->8` SCReLU).
pub const EMBEDDED_NETWORK_BYTES: &[u8] =
    include_bytes!("../trainer/checkpoints/tyagas-v8-kb8-test80/quantised.bin");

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

/// Returns `(king_bucket, mirror_xor)` matching `bullet_lib::game::inputs::ChessBucketsMirrored`.
/// `mirror_xor` is `7` when the perspective king is on files `e..=h`, otherwise `0`.
#[inline(always)]
pub const fn king_bucket_and_mirror(perspective: Color, king_sq: Square) -> (usize, usize) {
    let mapped_sq = match perspective {
        Color::White => king_sq.index(),
        Color::Black => king_sq.index() ^ 56,
    };
    let rank = mapped_sq / 8;
    let file = mapped_sq % 8;
    let (mfile, mirror_xor) = if file > 3 {
        (7 - file, 7)
    } else {
        (file, 0)
    };
    let bucket = KING_BUCKET_LAYOUT[rank * 4 + mfile];
    (bucket, mirror_xor)
}

/// Bucketed and optionally horizontally mirrored feature index for `ChessBucketsMirrored`.
#[inline(always)]
pub const fn feature_index_bucketed(
    perspective: Color,
    piece_color: Color,
    piece_type: PieceType,
    sq: Square,
    bucket: usize,
    mirror_xor: usize,
) -> usize {
    bucket * INPUT_SIZE + (feature_index(perspective, piece_color, piece_type, sq) ^ mirror_xor)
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

/// Perspective-based `(768*KB -> 512)x2 -> 1` (8 output buckets) SCReLU quantized NNUE network.
/// Supports both legacy `KB = 1` (`803,904` B) and v8 mirrored `KB = 8` (`6,308,928` B) weights.
#[derive(Clone)]
#[repr(C, align(64))]
pub struct Network {
    pub feature_bias: Accumulator,
    pub output_weights: [[i16; 2 * HIDDEN_SIZE]; OUTPUT_BUCKETS],
    pub output_bias: [i16; OUTPUT_BUCKETS],
    /// True for buckets where every weight satisfies `|w| <= 128`, guaranteeing exact
    /// overflow-free `i16 -> i32` SCReLU dot products on AVX2 and ARM64 NEON.
    pub bucket_fits_i16: [bool; OUTPUT_BUCKETS],
    pub king_buckets: usize,
    /// Heap-allocated 64-byte-aligned table of length `king_buckets * INPUT_SIZE`.
    pub feature_weights: Box<[Accumulator]>,
}

impl Network {
    /// Creates a zeroed legacy 1-king-bucket network (`768 -> 512x2 -> 8`).
    pub fn zeroed() -> Box<Network> {
        Self::zeroed_with_king_buckets(1)
    }

    /// Creates a zeroed network with `king_buckets` (1 or `KING_BUCKETS`).
    pub fn zeroed_with_king_buckets(king_buckets: usize) -> Box<Network> {
        assert!(
            king_buckets == 1 || king_buckets == KING_BUCKETS,
            "unsupported king_buckets={king_buckets}"
        );
        let feature_count = king_buckets * INPUT_SIZE;
        let feature_weights = vec![Accumulator::default(); feature_count].into_boxed_slice();
        Box::new(Network {
            feature_bias: Accumulator::default(),
            output_weights: [[0i16; 2 * HIDDEN_SIZE]; OUTPUT_BUCKETS],
            output_bias: [0i16; OUTPUT_BUCKETS],
            bucket_fits_i16: [false; OUTPUT_BUCKETS],
            king_buckets,
            feature_weights,
        })
    }

    /// Returns `(bucket, mirror_xor)` for this network (`(0, 0)` for legacy 1-bucket nets).
    #[inline(always)]
    pub const fn king_bucket_and_mirror(
        &self,
        perspective: Color,
        king_sq: Square,
    ) -> (usize, usize) {
        if self.king_buckets == 1 {
            (0, 0)
        } else {
            king_bucket_and_mirror(perspective, king_sq)
        }
    }

    /// Recomputes per-bucket fast-path flags after loading or mutating `output_weights`.
    pub fn refresh_fast_flags(&mut self) {
        for b in 0..OUTPUT_BUCKETS {
            self.bucket_fits_i16[b] = self.output_weights[b]
                .iter()
                .all(|&w| w.unsigned_abs() <= 128);
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Box<Network>, String> {
        let (king_buckets, raw_bytes) = if bytes.len() == RAW_NETWORK_BYTES
            || bytes.len() == PADDED_NETWORK_BYTES
        {
            (1, RAW_NETWORK_BYTES)
        } else if bytes.len() == KB_RAW_NETWORK_BYTES || bytes.len() == KB_PADDED_NETWORK_BYTES {
            (KING_BUCKETS, KB_RAW_NETWORK_BYTES)
        } else {
            return Err(format!(
                "invalid NNUE file size: {} bytes (expected {}/{} for 1-bucket or {}/{} for {}-bucket)",
                bytes.len(),
                RAW_NETWORK_BYTES,
                PADDED_NETWORK_BYTES,
                KB_RAW_NETWORK_BYTES,
                KB_PADDED_NETWORK_BYTES,
                KING_BUCKETS
            ));
        };

        let mut net = Self::zeroed_with_king_buckets(king_buckets);
        let mut cursor = 0usize;

        let mut read_i16 = || -> i16 {
            let val = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            val
        };

        let total_inputs = king_buckets * INPUT_SIZE;
        for feat in 0..total_inputs {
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

        debug_assert_eq!(cursor, raw_bytes);
        net.refresh_fast_flags();
        Ok(net)
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Box<Network>, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read '{}': {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let raw_bytes = if self.king_buckets == 1 {
            RAW_NETWORK_BYTES
        } else {
            KB_RAW_NETWORK_BYTES
        };
        let total_inputs = self.king_buckets * INPUT_SIZE;
        let mut out = Vec::with_capacity(raw_bytes);
        for feat in 0..total_inputs {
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

    /// Fast 4× unrolled AVX2 SCReLU forward pass using `mullo_epi16` + `madd_epi16`.
    /// Requires `self.bucket_fits_i16[bucket]` (`|w| <= 128`), guaranteeing exact bit-for-bit
    /// parity with `evaluate_scalar` without overflow in either `i16` or `i32`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn evaluate_avx2_fast_inner(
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
        let mut sum2 = _mm256_setzero_si256();
        let mut sum3 = _mm256_setzero_si256();

        let accumulate = |vals: &[i16; HIDDEN_SIZE],
                          w_ptr: *const i16,
                          s0: &mut __m256i,
                          s1: &mut __m256i,
                          s2: &mut __m256i,
                          s3: &mut __m256i| {
            let v_ptr = vals.as_ptr();
            let mut i = 0usize;
            while i < HIDDEN_SIZE {
                let r0 = _mm256_load_si256(v_ptr.add(i) as *const __m256i);
                let r1 = _mm256_load_si256(v_ptr.add(i + 16) as *const __m256i);
                let r2 = _mm256_load_si256(v_ptr.add(i + 32) as *const __m256i);
                let r3 = _mm256_load_si256(v_ptr.add(i + 48) as *const __m256i);

                let c0 = _mm256_min_epi16(_mm256_max_epi16(r0, zero), qa);
                let c1 = _mm256_min_epi16(_mm256_max_epi16(r1, zero), qa);
                let c2 = _mm256_min_epi16(_mm256_max_epi16(r2, zero), qa);
                let c3 = _mm256_min_epi16(_mm256_max_epi16(r3, zero), qa);

                let w0 = _mm256_load_si256(w_ptr.add(i) as *const __m256i);
                let w1 = _mm256_load_si256(w_ptr.add(i + 16) as *const __m256i);
                let w2 = _mm256_load_si256(w_ptr.add(i + 32) as *const __m256i);
                let w3 = _mm256_load_si256(w_ptr.add(i + 48) as *const __m256i);

                let vw0 = _mm256_mullo_epi16(c0, w0);
                let vw1 = _mm256_mullo_epi16(c1, w1);
                let vw2 = _mm256_mullo_epi16(c2, w2);
                let vw3 = _mm256_mullo_epi16(c3, w3);

                *s0 = _mm256_add_epi32(*s0, _mm256_madd_epi16(vw0, c0));
                *s1 = _mm256_add_epi32(*s1, _mm256_madd_epi16(vw1, c1));
                *s2 = _mm256_add_epi32(*s2, _mm256_madd_epi16(vw2, c2));
                *s3 = _mm256_add_epi32(*s3, _mm256_madd_epi16(vw3, c3));

                i += 64;
            }
        };

        accumulate(stm, weights.as_ptr(), &mut sum0, &mut sum1, &mut sum2, &mut sum3);
        accumulate(
            ntm,
            weights.as_ptr().add(HIDDEN_SIZE),
            &mut sum0,
            &mut sum1,
            &mut sum2,
            &mut sum3,
        );

        let s_all = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3));
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(s_all));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(s_all, 1));
        let sum64 = _mm256_add_epi64(lo, hi);
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum64);
        let total = lanes[0] + lanes[1] + lanes[2] + lanes[3];

        let output = total / (QA as i64) + (self.output_bias[bucket] as i64);
        ((output * SCALE as i64) / ((QA as i64) * (QB as i64))) as i32
    }

    /// Exact `i64`-accumulating AVX2 SCReLU fallback for arbitrary `i16` output weights.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn evaluate_avx2_wide_inner(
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
                let raw = _mm256_load_si256(vals.as_ptr().add(i) as *const __m256i);
                let w = _mm256_load_si256(w_slice.as_ptr().add(i) as *const __m256i);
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
        unsafe {
            if self.bucket_fits_i16[bucket] {
                self.evaluate_avx2_fast_inner(acc, side_to_move, bucket)
            } else {
                self.evaluate_avx2_wide_inner(acc, side_to_move, bucket)
            }
        }
    }

    /// Fast 2× unrolled ARM64 NEON SCReLU forward pass using `vmulq_s16` + `vmlal_s16`.
    /// Requires `self.bucket_fits_i16[bucket]` (`|w| <= 128`), guaranteeing exact bit-for-bit
    /// parity with `evaluate_scalar` without overflow in either `i16` or `i32`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn evaluate_neon_fast_inner(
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
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);

        let accumulate = |vals: &[i16; HIDDEN_SIZE],
                          w_ptr: *const i16,
                          a0: &mut int32x4_t,
                          a1: &mut int32x4_t,
                          a2: &mut int32x4_t,
                          a3: &mut int32x4_t| {
            let v_ptr = vals.as_ptr();
            let mut i = 0usize;
            while i < HIDDEN_SIZE {
                let r0 = vld1q_s16(v_ptr.add(i));
                let r1 = vld1q_s16(v_ptr.add(i + 8));
                let c0 = vminq_s16(vmaxq_s16(r0, zero), qa);
                let c1 = vminq_s16(vmaxq_s16(r1, zero), qa);

                let w0 = vld1q_s16(w_ptr.add(i));
                let w1 = vld1q_s16(w_ptr.add(i + 8));

                let vw0 = vmulq_s16(c0, w0);
                let vw1 = vmulq_s16(c1, w1);

                *a0 = vmlal_s16(*a0, vget_low_s16(vw0), vget_low_s16(c0));
                *a1 = vmlal_s16(*a1, vget_high_s16(vw0), vget_high_s16(c0));
                *a2 = vmlal_s16(*a2, vget_low_s16(vw1), vget_low_s16(c1));
                *a3 = vmlal_s16(*a3, vget_high_s16(vw1), vget_high_s16(c1));

                i += 16;
            }
        };

        accumulate(stm, weights.as_ptr(), &mut s0, &mut s1, &mut s2, &mut s3);
        accumulate(
            ntm,
            weights.as_ptr().add(HIDDEN_SIZE),
            &mut s0,
            &mut s1,
            &mut s2,
            &mut s3,
        );

        let sum32 = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
        let sum64 = vaddl_s32(vget_low_s32(sum32), vget_high_s32(sum32));
        let total = vgetq_lane_s64(sum64, 0) + vgetq_lane_s64(sum64, 1);

        let output = total / (QA as i64) + (self.output_bias[bucket] as i64);
        ((output * SCALE as i64) / ((QA as i64) * (QB as i64))) as i32
    }

    /// Exact `i64`-accumulating ARM64 NEON fallback for arbitrary `i16` output weights.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn evaluate_neon_wide_inner(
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub fn evaluate_neon(&self, acc: &AccumulatorPair, side_to_move: Color, bucket: usize) -> i32 {
        unsafe {
            if self.bucket_fits_i16[bucket] {
                self.evaluate_neon_fast_inner(acc, side_to_move, bucket)
            } else {
                self.evaluate_neon_wide_inner(acc, side_to_move, bucket)
            }
        }
    }

    #[inline(always)]
    pub fn evaluate(&self, acc: &AccumulatorPair, side_to_move: Color, bucket: usize) -> i32 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                return unsafe {
                    if self.bucket_fits_i16[bucket] {
                        self.evaluate_avx2_fast_inner(acc, side_to_move, bucket)
                    } else {
                        self.evaluate_avx2_wide_inner(acc, side_to_move, bucket)
                    }
                };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            return self.evaluate_neon(acc, side_to_move, bucket);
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
    #[inline(always)]
    pub fn add_feature_scalar(&mut self, idx: usize, net: &Network) {
        let w = &net.feature_weights[idx].vals;
        for i in 0..HIDDEN_SIZE {
            self.vals[i] = self.vals[i].wrapping_add(w[i]);
        }
    }

    #[inline(always)]
    pub fn sub_feature_scalar(&mut self, idx: usize, net: &Network) {
        let w = &net.feature_weights[idx].vals;
        for i in 0..HIDDEN_SIZE {
            self.vals[i] = self.vals[i].wrapping_sub(w[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn add_feature_avx2_inner(&mut self, idx: usize, net: &Network) {
        use std::arch::x86_64::*;
        let dst = self.vals.as_mut_ptr();
        let w = net.feature_weights[idx].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let a0 = _mm256_load_si256(dst.add(i) as *const __m256i);
            let a1 = _mm256_load_si256(dst.add(i + 16) as *const __m256i);
            let a2 = _mm256_load_si256(dst.add(i + 32) as *const __m256i);
            let a3 = _mm256_load_si256(dst.add(i + 48) as *const __m256i);
            let b0 = _mm256_load_si256(w.add(i) as *const __m256i);
            let b1 = _mm256_load_si256(w.add(i + 16) as *const __m256i);
            let b2 = _mm256_load_si256(w.add(i + 32) as *const __m256i);
            let b3 = _mm256_load_si256(w.add(i + 48) as *const __m256i);
            _mm256_store_si256(dst.add(i) as *mut __m256i, _mm256_add_epi16(a0, b0));
            _mm256_store_si256(dst.add(i + 16) as *mut __m256i, _mm256_add_epi16(a1, b1));
            _mm256_store_si256(dst.add(i + 32) as *mut __m256i, _mm256_add_epi16(a2, b2));
            _mm256_store_si256(dst.add(i + 48) as *mut __m256i, _mm256_add_epi16(a3, b3));
            i += 64;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sub_feature_avx2_inner(&mut self, idx: usize, net: &Network) {
        use std::arch::x86_64::*;
        let dst = self.vals.as_mut_ptr();
        let w = net.feature_weights[idx].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let a0 = _mm256_load_si256(dst.add(i) as *const __m256i);
            let a1 = _mm256_load_si256(dst.add(i + 16) as *const __m256i);
            let a2 = _mm256_load_si256(dst.add(i + 32) as *const __m256i);
            let a3 = _mm256_load_si256(dst.add(i + 48) as *const __m256i);
            let b0 = _mm256_load_si256(w.add(i) as *const __m256i);
            let b1 = _mm256_load_si256(w.add(i + 16) as *const __m256i);
            let b2 = _mm256_load_si256(w.add(i + 32) as *const __m256i);
            let b3 = _mm256_load_si256(w.add(i + 48) as *const __m256i);
            _mm256_store_si256(dst.add(i) as *mut __m256i, _mm256_sub_epi16(a0, b0));
            _mm256_store_si256(dst.add(i + 16) as *mut __m256i, _mm256_sub_epi16(a1, b1));
            _mm256_store_si256(dst.add(i + 32) as *mut __m256i, _mm256_sub_epi16(a2, b2));
            _mm256_store_si256(dst.add(i + 48) as *mut __m256i, _mm256_sub_epi16(a3, b3));
            i += 64;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn add_feature_neon_inner(&mut self, idx: usize, net: &Network) {
        use std::arch::aarch64::*;
        let dst = self.vals.as_mut_ptr();
        let w = net.feature_weights[idx].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let a0 = vld1q_s16(dst.add(i));
            let a1 = vld1q_s16(dst.add(i + 8));
            let a2 = vld1q_s16(dst.add(i + 16));
            let a3 = vld1q_s16(dst.add(i + 24));
            let b0 = vld1q_s16(w.add(i));
            let b1 = vld1q_s16(w.add(i + 8));
            let b2 = vld1q_s16(w.add(i + 16));
            let b3 = vld1q_s16(w.add(i + 24));
            vst1q_s16(dst.add(i), vaddq_s16(a0, b0));
            vst1q_s16(dst.add(i + 8), vaddq_s16(a1, b1));
            vst1q_s16(dst.add(i + 16), vaddq_s16(a2, b2));
            vst1q_s16(dst.add(i + 24), vaddq_s16(a3, b3));
            i += 32;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn sub_feature_neon_inner(&mut self, idx: usize, net: &Network) {
        use std::arch::aarch64::*;
        let dst = self.vals.as_mut_ptr();
        let w = net.feature_weights[idx].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let a0 = vld1q_s16(dst.add(i));
            let a1 = vld1q_s16(dst.add(i + 8));
            let a2 = vld1q_s16(dst.add(i + 16));
            let a3 = vld1q_s16(dst.add(i + 24));
            let b0 = vld1q_s16(w.add(i));
            let b1 = vld1q_s16(w.add(i + 8));
            let b2 = vld1q_s16(w.add(i + 16));
            let b3 = vld1q_s16(w.add(i + 24));
            vst1q_s16(dst.add(i), vsubq_s16(a0, b0));
            vst1q_s16(dst.add(i + 8), vsubq_s16(a1, b1));
            vst1q_s16(dst.add(i + 16), vsubq_s16(a2, b2));
            vst1q_s16(dst.add(i + 24), vsubq_s16(a3, b3));
            i += 32;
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
        self.add_feature_scalar(idx, net);
    }

    #[inline(always)]
    pub fn sub_feature(&mut self, idx: usize, net: &Network) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { self.sub_feature_avx2_inner(idx, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { self.sub_feature_neon_inner(idx, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        self.sub_feature_scalar(idx, net);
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
        let p_ptr = prev.vals.as_ptr();
        let d_ptr = dst.vals.as_mut_ptr();
        let ws1 = net.feature_weights[s1].vals.as_ptr();
        let wa1 = net.feature_weights[a1].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            let p0 = _mm256_load_si256(p_ptr.add(i) as *const __m256i);
            let p1 = _mm256_load_si256(p_ptr.add(i + 16) as *const __m256i);
            let p2 = _mm256_load_si256(p_ptr.add(i + 32) as *const __m256i);
            let p3 = _mm256_load_si256(p_ptr.add(i + 48) as *const __m256i);

            let s0 = _mm256_load_si256(ws1.add(i) as *const __m256i);
            let s1v = _mm256_load_si256(ws1.add(i + 16) as *const __m256i);
            let s2 = _mm256_load_si256(ws1.add(i + 32) as *const __m256i);
            let s3 = _mm256_load_si256(ws1.add(i + 48) as *const __m256i);

            let a0 = _mm256_load_si256(wa1.add(i) as *const __m256i);
            let a1v = _mm256_load_si256(wa1.add(i + 16) as *const __m256i);
            let a2 = _mm256_load_si256(wa1.add(i + 32) as *const __m256i);
            let a3 = _mm256_load_si256(wa1.add(i + 48) as *const __m256i);

            _mm256_store_si256(
                d_ptr.add(i) as *mut __m256i,
                _mm256_add_epi16(_mm256_sub_epi16(p0, s0), a0),
            );
            _mm256_store_si256(
                d_ptr.add(i + 16) as *mut __m256i,
                _mm256_add_epi16(_mm256_sub_epi16(p1, s1v), a1v),
            );
            _mm256_store_si256(
                d_ptr.add(i + 32) as *mut __m256i,
                _mm256_add_epi16(_mm256_sub_epi16(p2, s2), a2),
            );
            _mm256_store_si256(
                d_ptr.add(i + 48) as *mut __m256i,
                _mm256_add_epi16(_mm256_sub_epi16(p3, s3), a3),
            );
            i += 64;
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
        let p_ptr = prev.vals.as_ptr();
        let d_ptr = dst.vals.as_mut_ptr();
        let ws1 = net.feature_weights[s1].vals.as_ptr();
        let ws2 = net.feature_weights[s2].vals.as_ptr();
        let wa1 = net.feature_weights[a1].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            for k in 0..4 {
                let off = i + k * 16;
                let p = _mm256_load_si256(p_ptr.add(off) as *const __m256i);
                let rs1 = _mm256_load_si256(ws1.add(off) as *const __m256i);
                let rs2 = _mm256_load_si256(ws2.add(off) as *const __m256i);
                let ra1 = _mm256_load_si256(wa1.add(off) as *const __m256i);
                let r = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, rs1), rs2), ra1);
                _mm256_store_si256(d_ptr.add(off) as *mut __m256i, r);
            }
            i += 64;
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
        let p_ptr = prev.vals.as_ptr();
        let d_ptr = dst.vals.as_mut_ptr();
        let ws1 = net.feature_weights[s1].vals.as_ptr();
        let ws2 = net.feature_weights[s2].vals.as_ptr();
        let wa1 = net.feature_weights[a1].vals.as_ptr();
        let wa2 = net.feature_weights[a2].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            for k in 0..4 {
                let off = i + k * 16;
                let p = _mm256_load_si256(p_ptr.add(off) as *const __m256i);
                let rs1 = _mm256_load_si256(ws1.add(off) as *const __m256i);
                let rs2 = _mm256_load_si256(ws2.add(off) as *const __m256i);
                let ra1 = _mm256_load_si256(wa1.add(off) as *const __m256i);
                let ra2 = _mm256_load_si256(wa2.add(off) as *const __m256i);
                let r = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, rs1), rs2), ra1),
                    ra2,
                );
                _mm256_store_si256(d_ptr.add(off) as *mut __m256i, r);
            }
            i += 64;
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
        let p_ptr = prev.vals.as_ptr();
        let d_ptr = dst.vals.as_mut_ptr();
        let ws1 = net.feature_weights[s1].vals.as_ptr();
        let wa1 = net.feature_weights[a1].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            for k in 0..4 {
                let off = i + k * 8;
                let p = vld1q_s16(p_ptr.add(off));
                let rs1 = vld1q_s16(ws1.add(off));
                let ra1 = vld1q_s16(wa1.add(off));
                vst1q_s16(d_ptr.add(off), vaddq_s16(vsubq_s16(p, rs1), ra1));
            }
            i += 32;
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
        let p_ptr = prev.vals.as_ptr();
        let d_ptr = dst.vals.as_mut_ptr();
        let ws1 = net.feature_weights[s1].vals.as_ptr();
        let ws2 = net.feature_weights[s2].vals.as_ptr();
        let wa1 = net.feature_weights[a1].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            for k in 0..4 {
                let off = i + k * 8;
                let p = vld1q_s16(p_ptr.add(off));
                let rs1 = vld1q_s16(ws1.add(off));
                let rs2 = vld1q_s16(ws2.add(off));
                let ra1 = vld1q_s16(wa1.add(off));
                vst1q_s16(
                    d_ptr.add(off),
                    vaddq_s16(vsubq_s16(vsubq_s16(p, rs1), rs2), ra1),
                );
            }
            i += 32;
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
        let p_ptr = prev.vals.as_ptr();
        let d_ptr = dst.vals.as_mut_ptr();
        let ws1 = net.feature_weights[s1].vals.as_ptr();
        let ws2 = net.feature_weights[s2].vals.as_ptr();
        let wa1 = net.feature_weights[a1].vals.as_ptr();
        let wa2 = net.feature_weights[a2].vals.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN_SIZE {
            for k in 0..4 {
                let off = i + k * 8;
                let p = vld1q_s16(p_ptr.add(off));
                let rs1 = vld1q_s16(ws1.add(off));
                let rs2 = vld1q_s16(ws2.add(off));
                let ra1 = vld1q_s16(wa1.add(off));
                let ra2 = vld1q_s16(wa2.add(off));
                vst1q_s16(
                    d_ptr.add(off),
                    vaddq_s16(vaddq_s16(vsubq_s16(vsubq_s16(p, rs1), rs2), ra1), ra2),
                );
            }
            i += 32;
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

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn refresh_avx2_inner(&mut self, active: &[usize], net: &Network) {
        use std::arch::x86_64::*;
        let bias = net.feature_bias.vals.as_ptr();
        let dst = self.vals.as_mut_ptr();
        let mut base = 0usize;
        while base < HIDDEN_SIZE {
            let mut r0 = _mm256_load_si256(bias.add(base) as *const __m256i);
            let mut r1 = _mm256_load_si256(bias.add(base + 16) as *const __m256i);
            let mut r2 = _mm256_load_si256(bias.add(base + 32) as *const __m256i);
            let mut r3 = _mm256_load_si256(bias.add(base + 48) as *const __m256i);
            let mut r4 = _mm256_load_si256(bias.add(base + 64) as *const __m256i);
            let mut r5 = _mm256_load_si256(bias.add(base + 80) as *const __m256i);
            let mut r6 = _mm256_load_si256(bias.add(base + 96) as *const __m256i);
            let mut r7 = _mm256_load_si256(bias.add(base + 112) as *const __m256i);

            for &feat in active {
                let w = net.feature_weights[feat].vals.as_ptr().add(base);
                r0 = _mm256_add_epi16(r0, _mm256_load_si256(w as *const __m256i));
                r1 = _mm256_add_epi16(r1, _mm256_load_si256(w.add(16) as *const __m256i));
                r2 = _mm256_add_epi16(r2, _mm256_load_si256(w.add(32) as *const __m256i));
                r3 = _mm256_add_epi16(r3, _mm256_load_si256(w.add(48) as *const __m256i));
                r4 = _mm256_add_epi16(r4, _mm256_load_si256(w.add(64) as *const __m256i));
                r5 = _mm256_add_epi16(r5, _mm256_load_si256(w.add(80) as *const __m256i));
                r6 = _mm256_add_epi16(r6, _mm256_load_si256(w.add(96) as *const __m256i));
                r7 = _mm256_add_epi16(r7, _mm256_load_si256(w.add(112) as *const __m256i));
            }

            _mm256_store_si256(dst.add(base) as *mut __m256i, r0);
            _mm256_store_si256(dst.add(base + 16) as *mut __m256i, r1);
            _mm256_store_si256(dst.add(base + 32) as *mut __m256i, r2);
            _mm256_store_si256(dst.add(base + 48) as *mut __m256i, r3);
            _mm256_store_si256(dst.add(base + 64) as *mut __m256i, r4);
            _mm256_store_si256(dst.add(base + 80) as *mut __m256i, r5);
            _mm256_store_si256(dst.add(base + 96) as *mut __m256i, r6);
            _mm256_store_si256(dst.add(base + 112) as *mut __m256i, r7);
            base += 128;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn refresh_neon_inner(&mut self, active: &[usize], net: &Network) {
        use std::arch::aarch64::*;
        let bias = net.feature_bias.vals.as_ptr();
        let dst = self.vals.as_mut_ptr();
        let mut base = 0usize;
        while base < HIDDEN_SIZE {
            let mut r0 = vld1q_s16(bias.add(base));
            let mut r1 = vld1q_s16(bias.add(base + 8));
            let mut r2 = vld1q_s16(bias.add(base + 16));
            let mut r3 = vld1q_s16(bias.add(base + 24));
            let mut r4 = vld1q_s16(bias.add(base + 32));
            let mut r5 = vld1q_s16(bias.add(base + 40));
            let mut r6 = vld1q_s16(bias.add(base + 48));
            let mut r7 = vld1q_s16(bias.add(base + 56));

            for &feat in active {
                let w = net.feature_weights[feat].vals.as_ptr().add(base);
                r0 = vaddq_s16(r0, vld1q_s16(w));
                r1 = vaddq_s16(r1, vld1q_s16(w.add(8)));
                r2 = vaddq_s16(r2, vld1q_s16(w.add(16)));
                r3 = vaddq_s16(r3, vld1q_s16(w.add(24)));
                r4 = vaddq_s16(r4, vld1q_s16(w.add(32)));
                r5 = vaddq_s16(r5, vld1q_s16(w.add(40)));
                r6 = vaddq_s16(r6, vld1q_s16(w.add(48)));
                r7 = vaddq_s16(r7, vld1q_s16(w.add(56)));
            }

            vst1q_s16(dst.add(base), r0);
            vst1q_s16(dst.add(base + 8), r1);
            vst1q_s16(dst.add(base + 16), r2);
            vst1q_s16(dst.add(base + 24), r3);
            vst1q_s16(dst.add(base + 32), r4);
            vst1q_s16(dst.add(base + 40), r5);
            vst1q_s16(dst.add(base + 48), r6);
            vst1q_s16(dst.add(base + 56), r7);
            base += 64;
        }
    }

    #[inline(always)]
    pub fn refresh_from_features(&mut self, active: &[usize], net: &Network) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { self.refresh_avx2_inner(active, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { self.refresh_neon_inner(active, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            *self = net.feature_bias;
            for &feat in active {
                self.add_feature_scalar(feat, net);
            }
        }
    }

    #[inline(always)]
    pub fn apply_diff_scalar(&mut self, subs: &[usize], adds: &[usize], net: &Network) {
        for &feat in subs {
            self.sub_feature_scalar(feat, net);
        }
        for &feat in adds {
            self.add_feature_scalar(feat, net);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_diff_avx2_inner(&mut self, subs: &[usize], adds: &[usize], net: &Network) {
        use std::arch::x86_64::*;
        let dst = self.vals.as_mut_ptr();
        let mut base = 0usize;
        while base < HIDDEN_SIZE {
            let mut r0 = _mm256_load_si256(dst.add(base) as *const __m256i);
            let mut r1 = _mm256_load_si256(dst.add(base + 16) as *const __m256i);
            let mut r2 = _mm256_load_si256(dst.add(base + 32) as *const __m256i);
            let mut r3 = _mm256_load_si256(dst.add(base + 48) as *const __m256i);
            let mut r4 = _mm256_load_si256(dst.add(base + 64) as *const __m256i);
            let mut r5 = _mm256_load_si256(dst.add(base + 80) as *const __m256i);
            let mut r6 = _mm256_load_si256(dst.add(base + 96) as *const __m256i);
            let mut r7 = _mm256_load_si256(dst.add(base + 112) as *const __m256i);

            for &feat in subs {
                let w = net.feature_weights[feat].vals.as_ptr().add(base);
                r0 = _mm256_sub_epi16(r0, _mm256_load_si256(w as *const __m256i));
                r1 = _mm256_sub_epi16(r1, _mm256_load_si256(w.add(16) as *const __m256i));
                r2 = _mm256_sub_epi16(r2, _mm256_load_si256(w.add(32) as *const __m256i));
                r3 = _mm256_sub_epi16(r3, _mm256_load_si256(w.add(48) as *const __m256i));
                r4 = _mm256_sub_epi16(r4, _mm256_load_si256(w.add(64) as *const __m256i));
                r5 = _mm256_sub_epi16(r5, _mm256_load_si256(w.add(80) as *const __m256i));
                r6 = _mm256_sub_epi16(r6, _mm256_load_si256(w.add(96) as *const __m256i));
                r7 = _mm256_sub_epi16(r7, _mm256_load_si256(w.add(112) as *const __m256i));
            }

            for &feat in adds {
                let w = net.feature_weights[feat].vals.as_ptr().add(base);
                r0 = _mm256_add_epi16(r0, _mm256_load_si256(w as *const __m256i));
                r1 = _mm256_add_epi16(r1, _mm256_load_si256(w.add(16) as *const __m256i));
                r2 = _mm256_add_epi16(r2, _mm256_load_si256(w.add(32) as *const __m256i));
                r3 = _mm256_add_epi16(r3, _mm256_load_si256(w.add(48) as *const __m256i));
                r4 = _mm256_add_epi16(r4, _mm256_load_si256(w.add(64) as *const __m256i));
                r5 = _mm256_add_epi16(r5, _mm256_load_si256(w.add(80) as *const __m256i));
                r6 = _mm256_add_epi16(r6, _mm256_load_si256(w.add(96) as *const __m256i));
                r7 = _mm256_add_epi16(r7, _mm256_load_si256(w.add(112) as *const __m256i));
            }

            _mm256_store_si256(dst.add(base) as *mut __m256i, r0);
            _mm256_store_si256(dst.add(base + 16) as *mut __m256i, r1);
            _mm256_store_si256(dst.add(base + 32) as *mut __m256i, r2);
            _mm256_store_si256(dst.add(base + 48) as *mut __m256i, r3);
            _mm256_store_si256(dst.add(base + 64) as *mut __m256i, r4);
            _mm256_store_si256(dst.add(base + 80) as *mut __m256i, r5);
            _mm256_store_si256(dst.add(base + 96) as *mut __m256i, r6);
            _mm256_store_si256(dst.add(base + 112) as *mut __m256i, r7);
            base += 128;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn apply_diff_neon_inner(&mut self, subs: &[usize], adds: &[usize], net: &Network) {
        use std::arch::aarch64::*;
        let dst = self.vals.as_mut_ptr();
        let mut base = 0usize;
        while base < HIDDEN_SIZE {
            let mut r0 = vld1q_s16(dst.add(base));
            let mut r1 = vld1q_s16(dst.add(base + 8));
            let mut r2 = vld1q_s16(dst.add(base + 16));
            let mut r3 = vld1q_s16(dst.add(base + 24));
            let mut r4 = vld1q_s16(dst.add(base + 32));
            let mut r5 = vld1q_s16(dst.add(base + 40));
            let mut r6 = vld1q_s16(dst.add(base + 48));
            let mut r7 = vld1q_s16(dst.add(base + 56));

            for &feat in subs {
                let w = net.feature_weights[feat].vals.as_ptr().add(base);
                r0 = vsubq_s16(r0, vld1q_s16(w));
                r1 = vsubq_s16(r1, vld1q_s16(w.add(8)));
                r2 = vsubq_s16(r2, vld1q_s16(w.add(16)));
                r3 = vsubq_s16(r3, vld1q_s16(w.add(24)));
                r4 = vsubq_s16(r4, vld1q_s16(w.add(32)));
                r5 = vsubq_s16(r5, vld1q_s16(w.add(40)));
                r6 = vsubq_s16(r6, vld1q_s16(w.add(48)));
                r7 = vsubq_s16(r7, vld1q_s16(w.add(56)));
            }

            for &feat in adds {
                let w = net.feature_weights[feat].vals.as_ptr().add(base);
                r0 = vaddq_s16(r0, vld1q_s16(w));
                r1 = vaddq_s16(r1, vld1q_s16(w.add(8)));
                r2 = vaddq_s16(r2, vld1q_s16(w.add(16)));
                r3 = vaddq_s16(r3, vld1q_s16(w.add(24)));
                r4 = vaddq_s16(r4, vld1q_s16(w.add(32)));
                r5 = vaddq_s16(r5, vld1q_s16(w.add(40)));
                r6 = vaddq_s16(r6, vld1q_s16(w.add(48)));
                r7 = vaddq_s16(r7, vld1q_s16(w.add(56)));
            }

            vst1q_s16(dst.add(base), r0);
            vst1q_s16(dst.add(base + 8), r1);
            vst1q_s16(dst.add(base + 16), r2);
            vst1q_s16(dst.add(base + 24), r3);
            vst1q_s16(dst.add(base + 32), r4);
            vst1q_s16(dst.add(base + 40), r5);
            vst1q_s16(dst.add(base + 48), r6);
            vst1q_s16(dst.add(base + 56), r7);
            base += 64;
        }
    }

    /// Applies subtracted and added feature deltas in a single register-blocked SIMD pass.
    #[inline(always)]
    pub fn apply_diff(&mut self, subs: &[usize], adds: &[usize], net: &Network) {
        if subs.is_empty() && adds.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { self.apply_diff_avx2_inner(subs, adds, net) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe { self.apply_diff_neon_inner(subs, adds, net) };
            return;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        self.apply_diff_scalar(subs, adds, net);
    }
}

impl AccumulatorPair {
    pub fn from_position_scalar(pos: &Position, net: &Network) -> AccumulatorPair {
        let mut white = net.feature_bias;
        let mut black = net.feature_bias;
        let (wb, wm) = net.king_bucket_and_mirror(Color::White, pos.king_square(Color::White));
        let (bb_idx, bm) = net.king_bucket_and_mirror(Color::Black, pos.king_square(Color::Black));

        for color in Color::ALL {
            for pt in PieceType::ALL {
                let mut bb = pos.pieces[color.index()][pt.index()];
                while bb.is_not_empty() {
                    let sq = bb.pop_lsb();
                    let wf = feature_index_bucketed(Color::White, color, pt, sq, wb, wm);
                    let bf = feature_index_bucketed(Color::Black, color, pt, sq, bb_idx, bm);
                    white.add_feature_scalar(wf, net);
                    black.add_feature_scalar(bf, net);
                }
            }
        }

        AccumulatorPair { white, black }
    }

    pub fn from_position(pos: &Position, net: &Network) -> AccumulatorPair {
        let (wb, wm) = net.king_bucket_and_mirror(Color::White, pos.king_square(Color::White));
        let (bb_idx, bm) = net.king_bucket_and_mirror(Color::Black, pos.king_square(Color::Black));
        let mut w_feats = [0usize; 64];
        let mut b_feats = [0usize; 64];
        let mut count = 0usize;

        for color in Color::ALL {
            for pt in PieceType::ALL {
                let mut bb = pos.pieces[color.index()][pt.index()];
                while bb.is_not_empty() {
                    let sq = bb.pop_lsb();
                    w_feats[count] = feature_index_bucketed(Color::White, color, pt, sq, wb, wm);
                    b_feats[count] = feature_index_bucketed(Color::Black, color, pt, sq, bb_idx, bm);
                    count += 1;
                }
            }
        }

        let mut pair = AccumulatorPair::default();
        pair.white.refresh_from_features(&w_feats[..count], net);
        pair.black.refresh_from_features(&b_feats[..count], net);
        pair
    }
}

#[derive(Clone, Copy)]
struct FinnyEntry {
    acc: Accumulator,
    pieces: [[Bitboard; 6]; 2],
    valid: bool,
}

impl Default for FinnyEntry {
    fn default() -> Self {
        FinnyEntry {
            acc: Accumulator::default(),
            pieces: [[Bitboard::EMPTY; 6]; 2],
            valid: false,
        }
    }
}

/// Per-worker accumulator cache indexed by `[perspective][mirror_idx][bucket]`.
/// When a king moves into a new bucket or crosses the horizontal mirror axis, only the
/// piece-board delta versus the cached entry is added/subtracted instead of a full refresh.
pub struct FinnyTable {
    entries: Box<[[[FinnyEntry; KING_BUCKETS]; 2]; 2]>,
    net_ptr: usize,
    net_king_buckets: usize,
}

impl FinnyTable {
    pub fn new() -> Self {
        FinnyTable {
            entries: Box::new([[[FinnyEntry::default(); KING_BUCKETS]; 2]; 2]),
            net_ptr: 0,
            net_king_buckets: 0,
        }
    }

    pub fn clear(&mut self) {
        for persp in self.entries.iter_mut() {
            for mir in persp.iter_mut() {
                for entry in mir.iter_mut() {
                    entry.valid = false;
                }
            }
        }
    }

    #[inline(always)]
    fn ensure_network(&mut self, net: &Network) {
        let ptr = net as *const Network as usize;
        if self.net_ptr != ptr || self.net_king_buckets != net.king_buckets {
            self.clear();
            self.net_ptr = ptr;
            self.net_king_buckets = net.king_buckets;
        }
    }

    pub fn refresh_perspective(
        &mut self,
        perspective: Color,
        bucket: usize,
        mirror_xor: usize,
        pieces: &[[Bitboard; 6]; 2],
        net: &Network,
        dst: &mut Accumulator,
    ) {
        self.ensure_network(net);
        let mirror_idx = usize::from(mirror_xor != 0);
        let entry = &mut self.entries[perspective.index()][mirror_idx][bucket];

        if !entry.valid {
            let mut active = [0usize; 64];
            let mut count = 0usize;
            for color in Color::ALL {
                for pt in PieceType::ALL {
                    let mut bb = pieces[color.index()][pt.index()];
                    while bb.is_not_empty() {
                        let sq = bb.pop_lsb();
                        active[count] =
                            feature_index_bucketed(perspective, color, pt, sq, bucket, mirror_xor);
                        count += 1;
                    }
                }
            }
            entry.acc.refresh_from_features(&active[..count], net);
            entry.pieces = *pieces;
            entry.valid = true;
            *dst = entry.acc;
            return;
        }

        let mut subs = [0usize; 64];
        let mut adds = [0usize; 64];
        let mut sub_count = 0usize;
        let mut add_count = 0usize;

        for color in Color::ALL {
            let ci = color.index();
            for pt in PieceType::ALL {
                let pti = pt.index();
                let old_bb = entry.pieces[ci][pti];
                let new_bb = pieces[ci][pti];
                let mut removed = Bitboard(old_bb.0 & !new_bb.0);
                let mut added = Bitboard(new_bb.0 & !old_bb.0);
                while removed.is_not_empty() {
                    let sq = removed.pop_lsb();
                    subs[sub_count] =
                        feature_index_bucketed(perspective, color, pt, sq, bucket, mirror_xor);
                    sub_count += 1;
                }
                while added.is_not_empty() {
                    let sq = added.pop_lsb();
                    adds[add_count] =
                        feature_index_bucketed(perspective, color, pt, sq, bucket, mirror_xor);
                    add_count += 1;
                }
            }
        }

        entry.acc.apply_diff(&subs[..sub_count], &adds[..add_count], net);
        entry.pieces = *pieces;
        *dst = entry.acc;
    }
}

impl Default for FinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Pre-allocated stack of dual-perspective accumulators for O(1) push/pop during search,
/// backed by a `FinnyTable` for fast delta refreshes when a king changes bucket or mirror side.
pub struct AccumulatorStack {
    stack: Vec<AccumulatorPair>,
    idx: usize,
    finny: FinnyTable,
}

impl AccumulatorStack {
    pub fn new(pos: &Position, net: &Network, capacity: usize) -> AccumulatorStack {
        let mut stack = vec![AccumulatorPair::default(); capacity.max(2)];
        let mut finny = FinnyTable::new();
        if net.king_buckets == 1 {
            stack[0] = AccumulatorPair::from_position(pos, net);
        } else {
            let (wb, wm) = net.king_bucket_and_mirror(Color::White, pos.king_square(Color::White));
            let (bb, bm) = net.king_bucket_and_mirror(Color::Black, pos.king_square(Color::Black));
            finny.refresh_perspective(Color::White, wb, wm, &pos.pieces, net, &mut stack[0].white);
            finny.refresh_perspective(Color::Black, bb, bm, &pos.pieces, net, &mut stack[0].black);
        }
        AccumulatorStack {
            stack,
            idx: 0,
            finny,
        }
    }

    pub fn reset(&mut self, pos: &Position, net: &Network) {
        self.idx = 0;
        if net.king_buckets == 1 {
            self.stack[0] = AccumulatorPair::from_position(pos, net);
            return;
        }
        let (wb, wm) = net.king_bucket_and_mirror(Color::White, pos.king_square(Color::White));
        let (bb, bm) = net.king_bucket_and_mirror(Color::Black, pos.king_square(Color::Black));
        self.finny.refresh_perspective(
            Color::White,
            wb,
            wm,
            &pos.pieces,
            net,
            &mut self.stack[0].white,
        );
        self.finny.refresh_perspective(
            Color::Black,
            bb,
            bm,
            &pos.pieces,
            net,
            &mut self.stack[0].black,
        );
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

    /// Cold-path delta refresh when the moving side's king crosses a bucket or mirror boundary.
    #[cold]
    #[inline(never)]
    fn refresh_king_move(
        finny: &mut FinnyTable,
        pos_before: &Position,
        m: Move,
        us: Color,
        new_bm: (usize, usize),
        net: &Network,
        dst_us: &mut Accumulator,
    ) {
        let them = us.flip();
        let from = m.from();
        let to = m.to();
        let flags = m.flags();

        let mut pieces_after = pos_before.pieces;
        let us_idx = us.index();
        let them_idx = them.index();

        pieces_after[us_idx][PieceType::King.index()] ^= from.bit() | to.bit();
        if m.is_capture() {
            let cap_pt = pos_before.mailbox[to.index()]
                .expect("captured piece on target square")
                .piece_type();
            pieces_after[them_idx][cap_pt.index()] ^= to.bit();
        }
        match flags {
            Move::KING_CASTLE => {
                let (rf, rt) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                pieces_after[us_idx][PieceType::Rook.index()] ^= rf.bit() | rt.bit();
            }
            Move::QUEEN_CASTLE => {
                let (rf, rt) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                pieces_after[us_idx][PieceType::Rook.index()] ^= rf.bit() | rt.bit();
            }
            _ => {}
        }

        finny.refresh_perspective(us, new_bm.0, new_bm.1, &pieces_after, net, dst_us);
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

        let (wb_old, wm_old) =
            net.king_bucket_and_mirror(Color::White, pos_before.king_square(Color::White));
        let (bb_old, bm_old) =
            net.king_bucket_and_mirror(Color::Black, pos_before.king_square(Color::Black));

        let moved_pt = pos_before.mailbox[from.index()]
            .expect("piece on source square")
            .piece_type();
        let placed_pt = m.promotion_piece().unwrap_or(moved_pt);

        let (us_bm_old, them_bm) = if us == Color::White {
            ((wb_old, wm_old), (bb_old, bm_old))
        } else {
            ((bb_old, bm_old), (wb_old, wm_old))
        };
        let us_bm_new = if moved_pt == PieceType::King && net.king_buckets > 1 {
            net.king_bucket_and_mirror(us, to)
        } else {
            us_bm_old
        };
        let us_needs_refresh = us_bm_new != us_bm_old;

        let (prev_us, prev_them, dst_us, dst_them) = if us == Color::White {
            (&prev.white, &prev.black, &mut dst.white, &mut dst.black)
        } else {
            (&prev.black, &prev.white, &mut dst.black, &mut dst.white)
        };

        if us_needs_refresh {
            Self::refresh_king_move(&mut self.finny, pos_before, m, us, us_bm_new, net, dst_us);
        }

        let (tb, tm) = them_bm;
        let (ub, um) = us_bm_old;

        match flags {
            Move::KING_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                if !us_needs_refresh {
                    Accumulator::sub2_add2(
                        prev_us,
                        dst_us,
                        feature_index_bucketed(us, us, PieceType::King, from, ub, um),
                        feature_index_bucketed(us, us, PieceType::Rook, rook_from, ub, um),
                        feature_index_bucketed(us, us, PieceType::King, to, ub, um),
                        feature_index_bucketed(us, us, PieceType::Rook, rook_to, ub, um),
                        net,
                    );
                }
                Accumulator::sub2_add2(
                    prev_them,
                    dst_them,
                    feature_index_bucketed(them, us, PieceType::King, from, tb, tm),
                    feature_index_bucketed(them, us, PieceType::Rook, rook_from, tb, tm),
                    feature_index_bucketed(them, us, PieceType::King, to, tb, tm),
                    feature_index_bucketed(them, us, PieceType::Rook, rook_to, tb, tm),
                    net,
                );
            }
            Move::QUEEN_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                if !us_needs_refresh {
                    Accumulator::sub2_add2(
                        prev_us,
                        dst_us,
                        feature_index_bucketed(us, us, PieceType::King, from, ub, um),
                        feature_index_bucketed(us, us, PieceType::Rook, rook_from, ub, um),
                        feature_index_bucketed(us, us, PieceType::King, to, ub, um),
                        feature_index_bucketed(us, us, PieceType::Rook, rook_to, ub, um),
                        net,
                    );
                }
                Accumulator::sub2_add2(
                    prev_them,
                    dst_them,
                    feature_index_bucketed(them, us, PieceType::King, from, tb, tm),
                    feature_index_bucketed(them, us, PieceType::Rook, rook_from, tb, tm),
                    feature_index_bucketed(them, us, PieceType::King, to, tb, tm),
                    feature_index_bucketed(them, us, PieceType::Rook, rook_to, tb, tm),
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
                    prev_us,
                    dst_us,
                    feature_index_bucketed(us, us, PieceType::Pawn, from, ub, um),
                    feature_index_bucketed(us, them, PieceType::Pawn, cap_sq, ub, um),
                    feature_index_bucketed(us, us, PieceType::Pawn, to, ub, um),
                    net,
                );
                Accumulator::sub2_add1(
                    prev_them,
                    dst_them,
                    feature_index_bucketed(them, us, PieceType::Pawn, from, tb, tm),
                    feature_index_bucketed(them, them, PieceType::Pawn, cap_sq, tb, tm),
                    feature_index_bucketed(them, us, PieceType::Pawn, to, tb, tm),
                    net,
                );
            }
            _ => {
                if m.is_capture() {
                    let cap_pt = pos_before.mailbox[to.index()]
                        .expect("captured piece on target square")
                        .piece_type();
                    if !us_needs_refresh {
                        Accumulator::sub2_add1(
                            prev_us,
                            dst_us,
                            feature_index_bucketed(us, us, moved_pt, from, ub, um),
                            feature_index_bucketed(us, them, cap_pt, to, ub, um),
                            feature_index_bucketed(us, us, placed_pt, to, ub, um),
                            net,
                        );
                    }
                    Accumulator::sub2_add1(
                        prev_them,
                        dst_them,
                        feature_index_bucketed(them, us, moved_pt, from, tb, tm),
                        feature_index_bucketed(them, them, cap_pt, to, tb, tm),
                        feature_index_bucketed(them, us, placed_pt, to, tb, tm),
                        net,
                    );
                } else {
                    if !us_needs_refresh {
                        Accumulator::sub1_add1(
                            prev_us,
                            dst_us,
                            feature_index_bucketed(us, us, moved_pt, from, ub, um),
                            feature_index_bucketed(us, us, placed_pt, to, ub, um),
                            net,
                        );
                    }
                    Accumulator::sub1_add1(
                        prev_them,
                        dst_them,
                        feature_index_bucketed(them, us, moved_pt, from, tb, tm),
                        feature_index_bucketed(them, us, placed_pt, to, tb, tm),
                        net,
                    );
                }
            }
        }
    }
}
