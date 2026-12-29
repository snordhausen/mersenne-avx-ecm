//! Portable, native-width SIMD batched Stage 1 untwisted Edwards (`a = +1`) `w`-NAF evaluator
//! for general Mersenne prime exponents `M_p = 2^p - 1`.
//!
//! Architecture:
//! - Single portable `fearless_simd` implementation generic over `<S: Simd>`, compiled via
//!   `#[fearless_simd_macros::simd]` + `dispatch!` for every supported ISA with zero duplicated
//!   kernels:
//!   - AVX-512 (`f64x8`): 8 independent ECM curves per worker
//!   - AVX2+FMA (`f64x4`): 4 independent ECM curves per worker
//!   - AArch64 NEON / x86 SSE4.2 / SSE2 / WASM128 (`f64x2`): 2 independent ECM curves per worker
//! - Smooth, zero-spill real IBDWT length ladder `N = 2 * H` with `H = m * 2^a`, `m in {1, 3, 5}`
//!   and `2^a >= 4` (`N = 8 ..= 262_144`, using a smooth `{1, 3, 5}` radix set
//!   where every kernel fits inside 16 AVX2 YMM registers with zero stack spills).
//! - Flat, single-allocation 64-byte-aligned contiguous arenas for both `ExecState` (27 KiB
//!   L1d-resident at `M1619`) and the `w`-NAF `TableArena` (1 contiguous slab per worker instead
//!   of per-entry heap allocations), flat `&[ComplexV<S>]` spectra, interleaved pre-scaled
//!   `BinPair` tables, compile-time specialized `ODD_M in {1, 3, 5}` Good-Thomas PFA passes fused
//!   into `prepare_into` and `inverse_and_normalize`, zero-copy `ODD_M == 1` weighted forward and
//!   inverse+normalize fusion, and SIMD-native roundoff/carry checks.

use crate::config::{
    FactorResult, Point, TargetSpec, gcd_val, invert_mod_n, mod_pos, should_stop,
    verify_proper_divisor,
};
use crate::curve_e16::CurveE16;
use crate::stage1::cache::Stage1Plan;
use crate::stage1::{Stage1Options, Stage1Report};
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;
use rug::Integer;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::LazyLock;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

include!("simd_edwards/shape.rs");
include!("simd_edwards/complex.rs");
include!("simd_edwards/plan.rs");
include!("simd_edwards/fft.rs");
include!("simd_edwards/transform.rs");
include!("simd_edwards/edwards.rs");
include!("simd_edwards/batch.rs");
include!("simd_edwards/api.rs");
include!("simd_edwards/tests.rs");
