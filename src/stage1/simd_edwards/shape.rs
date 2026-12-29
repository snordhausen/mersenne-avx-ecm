/// Maximum real DWT length supported by the generalized SIMD Stage 1 engine (`N = 262,144`).
pub const MAX_SIMD_DWT_LEN: usize = 262_144;

/// Minimum Mersenne exponent eligible for SIMD Stage 1 batching.
pub const MIN_SIMD_EXPONENT: u64 = 13;

/// Maximum Mersenne exponent supported by the SIMD DWT ladder.
pub const MAX_SIMD_EXPONENT: u64 = 3_500_000;

#[inline]
fn lanes_of<S: Simd>(_: S) -> usize {
    S::f64s::LEN
}

/// Returns the native hardware `f64` SIMD lane count (`8` on AVX-512, `4` on AVX2, `2` on
/// NEON/SSE/WASM/fallback).
#[inline]
pub fn native_simd_lanes() -> usize {
    static LANES: LazyLock<usize> = LazyLock::new(|| {
        let level = Level::new();
        dispatch!(level, simd => lanes_of(simd))
    });
    *LANES
}

/// Human-readable backend descriptor and real DWT length for `(p, safety_margin, larger_fft)`.
pub fn simd_batch_fft_desc_and_len(
    p: u64,
    safety_margin: f32,
    larger_fft: i32,
) -> Option<(String, usize)> {
    let shape = select_simd_dwt_shape(p, safety_margin, larger_fft.max(0) as usize)?;
    let lanes = native_simd_lanes();
    let isa = native_simd_name();
    Some((format!("CurveBatch-M{p}-{}-{lanes}x({isa})", shape.n), shape.n))
}

/// Returns true iff the CPU has real hardware SIMD support (not pure scalar fallback).
#[inline]
pub fn has_hardware_simd() -> bool {
    !Level::new().is_fallback()
}

/// Short human-readable label for the active runtime `fearless_simd` backend.
pub fn native_simd_name() -> &'static str {
    static NAME: LazyLock<&'static str> = LazyLock::new(|| {
        let level = Level::new();
        if level.is_fallback() {
            return "Scalar";
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if level.as_avx512().is_some() {
                return "AVX-512";
            }
            if level.as_avx2().is_some() {
                return "AVX2+FMA";
            }
            if level.as_sse4_2().is_some() {
                return "SSE4.2";
            }
            if level.as_sse2().is_some() {
                return "SSE2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level.as_neon().is_some() {
                return "NEON";
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if level.as_wasm_simd128().is_some() {
                return "WASM128";
            }
        }
        "SIMD"
    });
    *NAME
}

/// One smooth real DWT shape `N = 2 * odd_m * pow2_m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdDwtShape {
    pub n: usize,
    pub half: usize,
    pub odd_m: usize,
    pub pow2_m: usize,
}

/// Ordered catalog of all zero-spill smooth DWT lengths `N = 2 * m * 2^a` with `m in {1, 3, 5}`
/// and `2^a >= 4`, up to `MAX_SIMD_DWT_LEN`.
pub fn simd_dwt_ladder() -> &'static [SimdDwtShape] {
    static LADDER: LazyLock<Vec<SimdDwtShape>> = LazyLock::new(|| {
        let mut out = Vec::new();
        for &odd_m in &[1_usize, 3, 5] {
            let mut pow2_m = 4_usize;
            while let Some(half) = odd_m.checked_mul(pow2_m) {
                let n = half.saturating_mul(2);
                if n > MAX_SIMD_DWT_LEN {
                    break;
                }
                out.push(SimdDwtShape {
                    n,
                    half,
                    odd_m,
                    pow2_m,
                });
                pow2_m <<= 1;
            }
        }
        out.sort_by_key(|s| (s.n, s.odd_m));
        out.dedup_by_key(|s| s.n);
        out
    });
    &LADDER
}

#[inline]
fn balanced_cyclic_bound(p: usize, n: usize) -> u128 {
    let (mut g, mut rem) = (p, n);
    while rem != 0 {
        (g, rem) = (rem, g % rem);
    }
    let exp = 2 * p / n;
    let res = 2 * p % n;
    if exp < 2 {
        return (2 * n) as u128;
    }
    if res == 0 {
        ((2 * n - g) as u128) << (exp - 2)
    } else {
        ((n + res - g) as u128) << (exp - 1)
    }
}

#[inline]
fn simd_max_bits_per_word(n: usize, safety_margin: f32) -> f64 {
    let margin = f64::from(safety_margin.max(0.0));
    (22.55 - 0.30 * (n as f64).log2() - margin).clamp(13.5, 20.0)
}

#[inline]
fn shape_eligible(p: usize, n: usize, safety_margin: f32) -> bool {
    if p < MIN_SIMD_EXPONENT as usize || n < 8 || n > p || n > MAX_SIMD_DWT_LEN {
        return false;
    }
    let max_w = p.div_ceil(n);
    if max_w > 20 {
        return false;
    }
    let bpw = (p as f64) / (n as f64);
    if bpw > simd_max_bits_per_word(n, safety_margin) {
        return false;
    }
    let bound = balanced_cyclic_bound(p, n);
    bound < (1_u128 << 51)
}

/// Selects the smallest eligible smooth SIMD DWT shape for Mersenne exponent `p`,
/// optionally stepping `larger_fft_steps` slots higher up the ladder.
pub fn select_simd_dwt_shape(
    p: u64,
    safety_margin: f32,
    larger_fft_steps: usize,
) -> Option<SimdDwtShape> {
    if !(MIN_SIMD_EXPONENT..=MAX_SIMD_EXPONENT).contains(&p) {
        return None;
    }
    let p_usize = usize::try_from(p).ok()?;
    simd_dwt_ladder()
        .iter()
        .copied()
        .filter(|s| shape_eligible(p_usize, s.n, safety_margin))
        .nth(larger_fft_steps)
}

/// Returns `true` if `M_p` has an eligible smooth SIMD DWT plan.
#[inline]
pub fn supports_simd_mersenne(p: u64, safety_margin: f32, larger_fft: i32) -> bool {
    select_simd_dwt_shape(p, safety_margin, larger_fft.max(0) as usize).is_some()
}

/// Byte footprint of one spectral slot across all native SIMD lanes (for cache-aware `w`-NAF sizing).
pub fn simd_batch_slot_bytes(p: u64, safety_margin: f32, larger_fft: i32) -> Option<u64> {
    let shape = select_simd_dwt_shape(p, safety_margin, larger_fft.max(0) as usize)?;
    let lanes = native_simd_lanes() as u64;
    Some((shape.n as u64) * lanes * 8)
}

#[inline]
fn edge(i: usize, p: usize, n: usize) -> usize {
    (i * p).div_ceil(n)
}

fn dif_row_slot(k: usize, m: usize) -> usize {
    match m {
        4 | 8 | 16 => k,
        _ => {
            debug_assert!(m.is_power_of_two() && m >= 32);
            let q = m >> 2;
            (k & 3) * q + dif_row_slot(k >> 2, q)
        }
    }
}

#[inline]
fn frequency_slot(k: usize, odd_m: usize, pow2_m: usize) -> usize {
    (k % odd_m) * pow2_m + dif_row_slot(k % pow2_m, pow2_m)
}

// ================================================================================================
// 64-byte cache-line aligned contiguous slab buffer (zero padding overhead on 128-bit NEON/SSE)
// ================================================================================================

