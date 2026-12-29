/// Precomputed DWT & FFT plan for `(p, shape)` on native SIMD backend `S`.
struct DwtPlan<S: Simd> {
    shape: SimdDwtShape,
    base_w: usize,
    widths_flag: Vec<u8>,
    inv_bases: [S::f64s; 2],
    neg_bases: [S::f64s; 2],
    weights_col: Vec<(f64, f64)>,
    /// Pre-scaled byte offsets `idx * size_of::<ComplexV<S>>()` for PFA column gather/scatter.
    col_input_off: Vec<u32>,
    /// Packed 64-byte-aligned radix-3 column taps (`offs + weights` in 1 cache line per column).
    col_taps3: Vec<ColTap3>,
    /// Packed 64-byte-aligned radix-5 column taps (`offs + weights` sequentially per column).
    col_taps5: Vec<ColTap5>,
    norm_scales: Vec<f64>,
    norm_scales_x2: Vec<f64>,
    /// Interleaved `(inv_base, neg_base)` pairs matching `norm_scales` order (eliminates `movzbl` + indexed base loads).
    norm_inv_neg: Vec<(f64, f64)>,
    bnd_wide_off: [(u8, u8); 4],
    mid_idx: usize,
    /// Power-of-2 (8B) pre-scaled byte-offset pairs `(lo_off, hi_off)` for spectral folding.
    bin_offs: Vec<[u32; 2]>,
    /// Power-of-2 (16B) spectral folding twiddles `(-cos, -sin)` aligned with `bin_offs`.
    bin_tws: Vec<(f64, f64)>,
    tw_r4_32: [[(f64, f64); 3]; 8],
    tw_r4_stages: Vec<Vec<[(f64, f64); 3]>>,
}

impl<S: Simd> DwtPlan<S> {
    fn new(simd: S, p: usize, shape: SimdDwtShape) -> Self {
        let n = shape.n;
        let half = shape.half;
        let odd_m = shape.odd_m;
        let pow2_m = shape.pow2_m;
        debug_assert_eq!(half, odd_m * pow2_m);
        debug_assert!(half.is_multiple_of(4));

        let cv_bytes = std::mem::size_of::<ComplexV<S>>();
        let vec_bytes = std::mem::size_of::<S::f64s>() as u8;

        let base_w = p / n;
        let widths_flag: Vec<u8> = (0..n)
            .map(|i| {
                let w = edge(i + 1, p, n) - edge(i, p, n);
                debug_assert!(w == base_w || w == base_w + 1);
                (w - base_w) as u8
            })
            .collect();

        let b0 = (1_u64 << base_w) as f64;
        let b1 = (1_u64 << (base_w + 1)) as f64;
        let inv_bases = [S::f64s::splat(simd, 1.0 / b0), S::f64s::splat(simd, 1.0 / b1)];
        let neg_bases = [S::f64s::splat(simd, -b0), S::f64s::splat(simd, -b1)];

        let weights: Vec<f64> = (0..n)
            .map(|i| 2_f64.powf((edge(i, p, n) * n - i * p) as f64 / (n as f64)))
            .collect();
        let scales: Vec<f64> = weights
            .iter()
            .map(|&w| 1.0 / (4.0 * (half as f64) * w))
            .collect();
        let scales_x2: Vec<f64> = weights
            .iter()
            .map(|&w| 2.0 / (4.0 * (half as f64) * w))
            .collect();

        let mut weights_col = Vec::with_capacity(half);
        let mut col_input_off = if odd_m > 1 {
            Vec::with_capacity(half)
        } else {
            Vec::new()
        };
        let mut col_taps3 = if odd_m == 3 {
            Vec::with_capacity(pow2_m)
        } else {
            Vec::new()
        };
        let mut col_taps5 = if odd_m == 5 {
            Vec::with_capacity(pow2_m)
        } else {
            Vec::new()
        };
        if odd_m == 1 {
            for i in 0..half {
                weights_col.push((weights[2 * i], weights[2 * i + 1]));
            }
        } else {
            for col in 0..pow2_m {
                for row in 0..odd_m {
                    let idx = (pow2_m * row + odd_m * col) % half;
                    col_input_off.push((idx * cv_bytes) as u32);
                    weights_col.push((weights[2 * idx], weights[2 * idx + 1]));
                }
                if odd_m == 3 {
                    let base = col * 3;
                    col_taps3.push(ColTap3 {
                        offs: [
                            col_input_off[base],
                            col_input_off[base + 1],
                            col_input_off[base + 2],
                        ],
                        _pad: 0,
                        w: [weights_col[base], weights_col[base + 1], weights_col[base + 2]],
                    });
                } else if odd_m == 5 {
                    let base = col * 5;
                    col_taps5.push(ColTap5 {
                        offs: [
                            col_input_off[base],
                            col_input_off[base + 1],
                            col_input_off[base + 2],
                            col_input_off[base + 3],
                            col_input_off[base + 4],
                        ],
                        _pad: 0,
                        w: [
                            weights_col[base],
                            weights_col[base + 1],
                            weights_col[base + 2],
                            weights_col[base + 3],
                            weights_col[base + 4],
                        ],
                    });
                }
            }
        }

        let pairs_per_band = half / 4;
        let inv_b_scalar = [1.0 / b0, 1.0 / b1];
        let neg_b_scalar = [-b0, -b1];
        let mut norm_scales = Vec::with_capacity(n);
        let mut norm_scales_x2 = Vec::with_capacity(n);
        let mut norm_inv_neg = Vec::with_capacity(n);
        for pair in 0..pairs_per_band {
            for band in 0..4 {
                let i = pairs_per_band * band + pair;
                norm_scales.push(scales[2 * i]);
                norm_scales.push(scales[2 * i + 1]);
                norm_scales_x2.push(scales_x2[2 * i]);
                norm_scales_x2.push(scales_x2[2 * i + 1]);
                let f0 = widths_flag[2 * i] as usize;
                let f1 = widths_flag[2 * i + 1] as usize;
                norm_inv_neg.push((inv_b_scalar[f0], neg_b_scalar[f0]));
                norm_inv_neg.push((inv_b_scalar[f1], neg_b_scalar[f1]));
            }
        }
        let bnd_wide_off = std::array::from_fn(|band| {
            let i = ((band + 1) * pairs_per_band) % half;
            (widths_flag[2 * i] * vec_bytes, widths_flag[2 * i + 1] * vec_bytes)
        });

        let mid_idx = frequency_slot(half / 2, odd_m, pow2_m);
        let pair_count = half / 2 - 1;
        let mut raw_pairs: Vec<([u32; 2], (f64, f64))> = Vec::with_capacity(pair_count);
        for k in 1..(half / 2) {
            let lo = frequency_slot(k, odd_m, pow2_m);
            let hi = frequency_slot(half - k, odd_m, pow2_m);
            let angle = -std::f64::consts::TAU * (k as f64) / (half as f64);
            let (sin_a, cos_a) = angle.sin_cos();
            raw_pairs.push((
                [(lo * cv_bytes) as u32, (hi * cv_bytes) as u32],
                (-cos_a, -sin_a),
            ));
        }
        if half > 64 {
            raw_pairs.sort_unstable_by_key(|p| p.0[0]);
        }
        let bin_offs: Vec<[u32; 2]> = raw_pairs.iter().map(|p| p.0).collect();
        let bin_tws: Vec<(f64, f64)> = raw_pairs.iter().map(|p| p.1).collect();

        let tw_r4_32 = std::array::from_fn(|j| {
            let a1 = -std::f64::consts::TAU * (j as f64) / 32.0;
            let (s1, c1) = a1.sin_cos();
            let (s2, c2) = (2.0 * a1).sin_cos();
            let (s3, c3) = (3.0 * a1).sin_cos();
            [(c1, s1), (c2, s2), (c3, s3)]
        });
        let mut tw_r4_stages = Vec::new();
        let mut len = pow2_m;
        while len >= 64 {
            let q = len >> 2;
            let mut stage_tw = Vec::with_capacity(q);
            for j in 0..q {
                let a1 = -std::f64::consts::TAU * (j as f64) / (len as f64);
                let (s1, c1) = a1.sin_cos();
                let (s2, c2) = (2.0 * a1).sin_cos();
                let (s3, c3) = (3.0 * a1).sin_cos();
                stage_tw.push([(c1, s1), (c2, s2), (c3, s3)]);
            }
            tw_r4_stages.push(stage_tw);
            len >>= 2;
        }

        Self {
            shape,
            base_w,
            widths_flag,
            inv_bases,
            neg_bases,
            weights_col,
            col_input_off,
            col_taps3,
            col_taps5,
            norm_scales,
            norm_scales_x2,
            norm_inv_neg,
            bnd_wide_off,
            mid_idx,
            bin_offs,
            bin_tws,
            tw_r4_32,
            tw_r4_stages,
        }
    }

    fn import_into(
        &self,
        simd: S,
        values: &[&Integer],
        ring_mod: &Integer,
        dst: &mut [ComplexV<S>],
    ) {
        let lanes = S::f64s::LEN;
        debug_assert_eq!(values.len(), lanes);
        let n = self.shape.n;
        debug_assert_eq!(dst.len(), self.shape.half);
        let mut digits = vec![0_i64; lanes * n];
        for (lane, val) in values.iter().enumerate() {
            let mut v = mod_pos(val, ring_mod);
            let mut carry = 0_i64;
            let row = &mut digits[lane * n..(lane + 1) * n];
            for (d_slot, &wf) in row.iter_mut().zip(&self.widths_flag) {
                let width = self.base_w + (wf as usize);
                let base = 1_i64 << width;
                let mask = (base - 1) as u64;
                let low = v.to_u64_wrapping() & mask;
                v >>= width as u32;
                let total = (low as i64) + carry;
                carry = (total + base / 2) >> width;
                *d_slot = total - carry * base;
            }
            while carry != 0 {
                for (d_slot, &wf) in row.iter_mut().zip(&self.widths_flag) {
                    let width = self.base_w + (wf as usize);
                    let base = 1_i64 << width;
                    let total = *d_slot + carry;
                    carry = (total + base / 2) >> width;
                    *d_slot = total - carry * base;
                }
            }
        }
        let mut re_tmp = vec![0.0_f64; lanes];
        let mut im_tmp = vec![0.0_f64; lanes];
        for (pair, slot) in dst.iter_mut().enumerate() {
            for lane in 0..lanes {
                re_tmp[lane] = digits[lane * n + 2 * pair] as f64;
                im_tmp[lane] = digits[lane * n + 2 * pair + 1] as f64;
            }
            *slot = ComplexV {
                re: S::f64s::from_slice(simd, &re_tmp),
                im: S::f64s::from_slice(simd, &im_tmp),
            };
        }
    }

    fn export(&self, value: &[ComplexV<S>], ring_mod: &Integer) -> Vec<Integer> {
        let lanes = S::f64s::LEN;
        let mut out = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let mut acc = Integer::from(0);
            for (pair, blk) in value.iter().enumerate().rev() {
                let w_im = (self.base_w + self.widths_flag[2 * pair + 1] as usize) as u32;
                let w_re = (self.base_w + self.widths_flag[2 * pair] as usize) as u32;
                acc = (acc << w_im) + (blk.im.as_slice()[lane] as i64);
                acc = (acc << w_re) + (blk.re.as_slice()[lane] as i64);
            }
            out.push(mod_pos(&acc, ring_mod));
        }
        out
    }
}

/// Flat spectrum layout (`len == half`):
/// - `[0]` = `dc`
/// - `[1]` = `midpoint`
/// - `[2 + 2*slot]`, `[2 + 2*slot + 1]` = `(s, d)` folded pair for `slot in 0..pair_count`.
///
/// Single contiguous `TableArena` holding all `npts` precomputed odd-multiple entries in ONE
/// 64-byte-aligned heap slab (`entry_stride = 3 * half` `ComplexV<S>` per entry):
/// - `[0]` = `x_dc`, `[1]` = `y_dc`, `[2]` = `x_mid`, `[3]` = `y_mid`
/// - `[4 + 4*slot .. +4]` = `[x_s, x_d, y_s, y_d]` interleaved for sequential streaming in `combine_madd_eh`
/// - `[2 * half .. 3 * half]` = flat `c` spectrum `[c_dc, c_mid, c_s0, c_d0, ...]`
struct TableArena<S: Simd> {
    data: AlignedBuf<ComplexV<S>>,
    entry_stride: usize,
}

impl<S: Simd> TableArena<S> {
    fn new(simd: S, npts: usize, half: usize) -> Self {
        let entry_stride = 3 * half;
        Self {
            data: AlignedBuf::new_filled(npts * entry_stride, ComplexV::zero(simd)),
            entry_stride,
        }
    }

    #[inline(always)]
    fn write_entry(
        &mut self,
        idx: usize,
        half: usize,
        sx: &[ComplexV<S>],
        sy: &[ComplexV<S>],
        sc: &[ComplexV<S>],
    ) {
        let pair_count = half / 2 - 1;
        let dst = &mut self.data[idx * self.entry_stride..(idx + 1) * self.entry_stride];
        dst[0] = sx[0]; // x_dc
        dst[1] = sy[0]; // y_dc
        dst[2] = sx[1]; // x_mid
        dst[3] = sy[1]; // y_mid
        for slot in 0..pair_count {
            let s_off = 2 + 2 * slot;
            let d_off = 4 + 4 * slot;
            dst[d_off] = sx[s_off];
            dst[d_off + 1] = sx[s_off + 1];
            dst[d_off + 2] = sy[s_off];
            dst[d_off + 3] = sy[s_off + 1];
        }
        dst[2 * half..3 * half].copy_from_slice(sc);
    }

    #[inline(always)]
    unsafe fn entry_unchecked(&self, idx: usize) -> &[ComplexV<S>] {
        let base = idx * self.entry_stride;
        unsafe { self.data.get_unchecked(base..base + self.entry_stride) }
    }
}

/// Single contiguous 64-byte-aligned execution arena (`28 KiB` at `M1619`, 100% L1d-resident):
/// Slot map (`0..9`):
/// `0 = rx`, `1 = ry`, `2 = rz`, `3 = rt`, `4 = spec0`, `5 = spec1`, `6 = spec2`, `7 = spec3`, `8 = tmp`.
struct ExecState<S: Simd> {
    arena: AlignedBuf<ComplexV<S>>,
    half: usize,
    stride: usize,
    max_roundoff: S::f64s,
}

impl<S: Simd> ExecState<S> {
    const RX: usize = 0;
    const RY: usize = 1;
    const RZ: usize = 2;
    const RT: usize = 3;
    const SPEC0: usize = 4;
    const SPEC1: usize = 5;
    const SPEC2: usize = 6;
    const SPEC3: usize = 7;
    const TMP: usize = 8;

    fn new(simd: S, half: usize) -> Self {
        // Add +1 ComplexV anti-aliasing pad whenever `half * sizeof(ComplexV)` is a 1 KiB multiple
        // (e.g. M1619's 3072B = 3 KiB where RX=0, SPEC0=12 KiB, TMP=24 KiB would otherwise all
        // alias at offset 0 mod 4 KiB on Zen 3 STLF, and power-of-2 shapes N >= 128).
        let byte_len = half * std::mem::size_of::<ComplexV<S>>();
        let stride = if byte_len >= 1024 && byte_len.is_multiple_of(1024) {
            half + 1
        } else {
            half
        };
        Self {
            arena: AlignedBuf::new_filled(9 * stride, ComplexV::zero(simd)),
            half,
            stride,
            max_roundoff: S::f64s::splat(simd, 0.0),
        }
    }

    #[inline(always)]
    fn slot_ptr(&self, idx: usize) -> *const ComplexV<S> {
        unsafe { self.arena.as_ptr().add(idx * self.stride) }
    }

    #[inline(always)]
    fn slot_mut_ptr(&mut self, idx: usize) -> *mut ComplexV<S> {
        unsafe { self.arena.as_mut_ptr().add(idx * self.stride) }
    }

    #[inline(always)]
    fn slot(&self, idx: usize) -> &[ComplexV<S>] {
        let off = idx * self.stride;
        &self.arena[off..off + self.half]
    }

    #[inline(always)]
    fn slot_mut(&mut self, idx: usize) -> &mut [ComplexV<S>] {
        let off = idx * self.stride;
        &mut self.arena[off..off + self.half]
    }
}

enum ExecResult {
    Ok { dbls: u64, madds: u64 },
    Interrupted,
    Roundoff(usize, &'static str, f64),
    SetupNonUnit,
}

