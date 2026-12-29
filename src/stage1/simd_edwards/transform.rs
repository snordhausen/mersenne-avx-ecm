/// Forward FFT + fold into flat spectrum slice `prepared` (`[dc, mid, s0, d0, s1, d1, ...]`).
#[inline(never)]
#[simd]
unsafe fn prepare_into<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    input: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
    prepared: *mut ComplexV<S>,
) {
    unsafe {
        forward_inline::<S, ODD_M>(simd, plan, input, sp);
        *prepared = *sp;
        *prepared.add(1) = *sp.add(plan.mid_idx);
        let mut dst = prepared.add(2);
        for &[lo_off, hi_off] in &plan.bin_offs {
            let left = load_off(sp, lo_off as usize);
            let right = load_off(sp, hi_off as usize);
            *dst = ComplexV {
                re: left.re + right.re,
                im: left.im - right.im,
            };
            *dst.add(1) = ComplexV {
                re: left.re - right.re,
                im: left.im + right.im,
            };
            dst = dst.add(2);
        }
    }
}

#[cold]
#[inline(never)]
#[simd]
fn repair_bands_slow<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    buf: &mut [ComplexV<S>],
    r0: S::f64s,
    r1: S::f64s,
    r2: S::f64s,
    r3: S::f64s,
) -> Result<(), f64> {
    let half = plan.shape.half;
    let pairs = half / 4;
    let zero = S::f64s::splat(simd, 0.0);
    for (band, mut carry) in [r0, r1, r2, r3].into_iter().enumerate() {
        let mut i = ((band + 1) * pairs + 1) % half;
        for _ in 0..=half {
            if carry.simd_eq(zero).all_true() {
                break;
            }
            unsafe {
                let old = *buf.get_unchecked(i);
                let w0 = *plan.widths_flag.get_unchecked(2 * i) as usize;
                let v0 = old.re + carry;
                let c0 = (v0 * *plan.inv_bases.get_unchecked(w0)).round_ties_even();
                let re = c0.mul_add(*plan.neg_bases.get_unchecked(w0), v0);

                let w1 = *plan.widths_flag.get_unchecked(2 * i + 1) as usize;
                let v1 = old.im + c0;
                let c1 = (v1 * *plan.inv_bases.get_unchecked(w1)).round_ties_even();
                let im = c1.mul_add(*plan.neg_bases.get_unchecked(w1), v1);

                *buf.get_unchecked_mut(i) = ComplexV { re, im };
                carry = c1;
            }
            i = (i + 1) % half;
        }
        if !carry.simd_eq(zero).all_true() {
            return Err(f64::INFINITY);
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[simd]
fn extract_roundoff_error<S: Simd>(_simd: S, err_vec: S::f64s, carry_sum: S::f64s) -> f64 {
    for &cs in carry_sum.as_slice() {
        if !cs.is_finite() {
            return f64::INFINITY;
        }
    }
    let mut peak = 0.0_f64;
    for &ev in err_vec.as_slice() {
        if ev.is_nan() {
            return f64::NAN;
        }
        if ev > peak {
            peak = ev;
        }
    }
    peak
}

/// Single L1i-compact 4-band parallel inverse-DWT scaling, roundoff check, and carry propagation
/// (shared for both `scales` and `scales_x2` to halve Op-Cache footprint).
///
/// - For `ODD_M == 1` and `pow2_m >= 32`, fuses the top-level inverse radix-4 pass directly with
///   the 4-band scale + round + carry loop so `[y0, y1, y2, y3]` never round-trip through `sp`.
/// - `CHECK_ERR == true` measures exact `max(|x - round(x)|)` and enforces `< 0.25`;
///   `CHECK_ERR == false` skips the per-element error delta while keeping finite/NaN and carry guards.
#[inline(never)]
#[simd]
unsafe fn inverse_and_normalize<S: Simd, const ODD_M: usize, const CHECK_ERR: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    scales: *const f64,
    sp: *mut ComplexV<S>,
    out_ptr: *mut ComplexV<S>,
    max_roundoff: &mut S::f64s,
) -> Result<(), f64> {
    let pow2_m = plan.shape.pow2_m;
    let half = plan.shape.half;
    let pairs = half / 4;
    let inv_neg_ptr = plan.norm_inv_neg.as_ptr();
    let inv_ptr = plan.inv_bases.as_ptr();
    let neg_ptr = plan.neg_bases.as_ptr();
    let zero = S::f64s::splat(simd, 0.0);
    let mut c0 = zero;
    let mut c1 = zero;
    let mut c2 = zero;
    let mut c3 = zero;
    let mut err_re = zero;
    let mut err_im = zero;

    macro_rules! norm_val {
        ($band:expr, $pair:expr, $val:expr, $carry:ident, $s_off:expr) => {{
            let i = pairs * $band + $pair;
            let r = $val;
            let x = r.re * S::f64s::splat(simd, *scales.add($s_off));
            let y = r.im * S::f64s::splat(simd, *scales.add($s_off + 1));
            let rx = x.round_ties_even();
            let ry = y.round_ties_even();
            if CHECK_ERR {
                err_re = err_re.max((x - rx).abs());
                err_im = err_im.max((y - ry).abs());
            }

            let (inv0, neg0) = *inv_neg_ptr.add($s_off);
            let v0 = rx + $carry;
            let mid_c = (v0 * S::f64s::splat(simd, inv0)).round_ties_even();
            let d_re = mid_c.mul_add(S::f64s::splat(simd, neg0), v0);

            let (inv1, neg1) = *inv_neg_ptr.add($s_off + 1);
            let v1 = ry + mid_c;
            let next_c = (v1 * S::f64s::splat(simd, inv1)).round_ties_even();
            let d_im = next_c.mul_add(S::f64s::splat(simd, neg1), v1);

            $carry = next_c;
            *out_ptr.add(i) = ComplexV { re: d_re, im: d_im };
        }};
    }

    unsafe {
        if ODD_M == 1 && pow2_m >= 32 {
            let q = pow2_m >> 2;
            let tw_ptr: *const [(f64, f64); 3] = match pow2_m {
                32 => {
                    let row = std::slice::from_raw_parts_mut(sp, 32);
                    fft8::<S, true>(simd, row.get_unchecked_mut(0..8));
                    fft8::<S, true>(simd, row.get_unchecked_mut(8..16));
                    fft8::<S, true>(simd, row.get_unchecked_mut(16..24));
                    fft8::<S, true>(simd, row.get_unchecked_mut(24..32));
                    plan.tw_r4_32.as_ptr()
                }
                64 => {
                    fft16::<S, true>(simd, &mut *(sp as *mut [ComplexV<S>; 16]));
                    fft16::<S, true>(simd, &mut *(sp.add(16) as *mut [ComplexV<S>; 16]));
                    fft16::<S, true>(simd, &mut *(sp.add(32) as *mut [ComplexV<S>; 16]));
                    fft16::<S, true>(simd, &mut *(sp.add(48) as *mut [ComplexV<S>; 16]));
                    plan.tw_r4_stages.get_unchecked(0).as_ptr()
                }
                128 => {
                    let row = std::slice::from_raw_parts_mut(sp, 128);
                    fft32::<S, true>(simd, row.get_unchecked_mut(0..32), &plan.tw_r4_32);
                    fft32::<S, true>(simd, row.get_unchecked_mut(32..64), &plan.tw_r4_32);
                    fft32::<S, true>(simd, row.get_unchecked_mut(64..96), &plan.tw_r4_32);
                    fft32::<S, true>(simd, row.get_unchecked_mut(96..128), &plan.tw_r4_32);
                    plan.tw_r4_stages.get_unchecked(0).as_ptr()
                }
                _ => {
                    let row = std::slice::from_raw_parts_mut(sp, pow2_m);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(0..q), 1, plan);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(q..2 * q), 1, plan);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(2 * q..3 * q), 1, plan);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(3 * q..4 * q), 1, plan);
                    plan.tw_r4_stages.get_unchecked(0).as_ptr()
                }
            };
            let sp1 = sp.add(q);
            let sp2 = sp.add(2 * q);
            let sp3 = sp.add(3 * q);
            for pair in 0..q {
                let tw = *tw_ptr.add(pair);
                let a0 = *sp.add(pair);
                let a1 = (*sp1.add(pair)).mul_tw::<true>(simd, tw[0]);
                let a2 = (*sp2.add(pair)).mul_tw::<true>(simd, tw[1]);
                let a3 = (*sp3.add(pair)).mul_tw::<true>(simd, tw[2]);
                let [y0, y1, y2, y3] = radix4::<S, true>(a0, a1, a2, a3);
                let base_off = pair * 8;
                norm_val!(0, pair, y0, c0, base_off);
                norm_val!(1, pair, y1, c1, base_off + 2);
                norm_val!(2, pair, y2, c2, base_off + 4);
                norm_val!(3, pair, y3, c3, base_off + 6);
            }
        } else {
            if pow2_m == 16 {
                for r in 0..ODD_M {
                    fft16::<S, true>(simd, &mut *(sp.add(r * 16) as *mut [ComplexV<S>; 16]));
                }
            } else if pow2_m == 32 {
                for r in 0..ODD_M {
                    let row = std::slice::from_raw_parts_mut(sp.add(r * 32), 32);
                    fft32::<S, true>(simd, row, &plan.tw_r4_32);
                }
            } else {
                for r in 0..ODD_M {
                    let row = std::slice::from_raw_parts_mut(sp.add(r * pow2_m), pow2_m);
                    fft_pow2_rec::<S, true>(simd, row, 0, plan);
                }
            }

            if ODD_M == 3 {
                let neg_half = S::f64s::splat(simd, -0.5);
                let s3_2 = S::f64s::splat(simd, SQRT3_2);
                for col in 0..pow2_m {
                    let x0 = *sp.add(col);
                    let x1 = *sp.add(pow2_m + col);
                    let x2 = *sp.add(2 * pow2_m + col);
                    let [y0, y1, y2] = radix3::<S, true>(x0, x1, x2, neg_half, s3_2);
                    let base = col * 3;
                    store_off(out_ptr, *plan.col_input_off.get_unchecked(base) as usize, y0);
                    store_off(out_ptr, *plan.col_input_off.get_unchecked(base + 1) as usize, y1);
                    store_off(out_ptr, *plan.col_input_off.get_unchecked(base + 2) as usize, y2);
                }
            } else if ODD_M == 5 {
                for col in 0..pow2_m {
                    let x: [ComplexV<S>; 5] =
                        std::array::from_fn(|r| *sp.add(r * pow2_m + col));
                    let y = radix5::<S, true>(simd, x);
                    let base = col * 5;
                    for (r, &val) in y.iter().enumerate() {
                        store_off(out_ptr, *plan.col_input_off.get_unchecked(base + r) as usize, val);
                    }
                }
            } else if ODD_M != 1 {
                unreachable!("unsupported ODD_M={ODD_M}");
            }

            let src_ptr = if ODD_M == 1 {
                sp as *const ComplexV<S>
            } else {
                out_ptr as *const ComplexV<S>
            };
            for pair in 0..pairs {
                let base_off = pair * 8;
                norm_val!(0, pair, *src_ptr.add(pair), c0, base_off);
                norm_val!(1, pair, *src_ptr.add(pairs + pair), c1, base_off + 2);
                norm_val!(2, pair, *src_ptr.add(2 * pairs + pair), c2, base_off + 4);
                norm_val!(3, pair, *src_ptr.add(3 * pairs + pair), c3, base_off + 6);
            }
        }
    }

    let carry_sum = (c0 + c1) + (c2 + c3);
    #[allow(clippy::eq_op)]
    let finite_mask = (carry_sum - carry_sum).simd_eq(zero);
    if CHECK_ERR {
        let err_vec = err_re.max(err_im);
        let limit = S::f64s::splat(simd, 0.25);
        let ok_mask = err_vec.simd_lt(limit) & finite_mask;
        if !ok_mask.all_true() {
            return Err(extract_roundoff_error::<S>(simd, err_vec, carry_sum));
        }
        *max_roundoff = (*max_roundoff).max(err_vec);
    } else if !finite_mask.all_true() {
        return Err(f64::INFINITY);
    }

    let bnd_step = |band: usize, carry: S::f64s, idx: usize| -> S::f64s {
        unsafe {
            let old = *out_ptr.add(idx);
            let (w0, w1) = *plan.bnd_wide_off.get_unchecked(band);
            let v0 = old.re + carry;
            let m = (v0 * load_f64s_off::<S>(inv_ptr, w0 as usize)).round_ties_even();
            let d_re = m.mul_add(load_f64s_off::<S>(neg_ptr, w0 as usize), v0);
            let v1 = old.im + m;
            let next = (v1 * load_f64s_off::<S>(inv_ptr, w1 as usize)).round_ties_even();
            let d_im = next.mul_add(load_f64s_off::<S>(neg_ptr, w1 as usize), v1);
            *out_ptr.add(idx) = ComplexV { re: d_re, im: d_im };
            next
        }
    };
    let r0 = bnd_step(0, c0, pairs);
    let r1 = bnd_step(1, c1, 2 * pairs);
    let r2 = bnd_step(2, c2, 3 * pairs);
    let r3 = bnd_step(3, c3, 0);
    let rem_abs = (r0.abs() + r1.abs()) + (r2.abs() + r3.abs());

    if !rem_abs.simd_eq(zero).all_true() {
        let buf = unsafe { std::slice::from_raw_parts_mut(out_ptr, half) };
        return repair_bands_slow(simd, plan, buf, r0, r1, r2, r3);
    }
    Ok(())
}

#[inline(never)]
#[simd]
unsafe fn spectral_square<S: Simd>(simd: S, plan: &DwtPlan<S>, ap: *mut ComplexV<S>) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let x0 = *ap;
        *ap = real_product(x0, x0, four);
        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            let left = load_off(ap, lo_off);
            let right = load_off(ap, hi_off);
            let s = ComplexV {
                re: left.re + right.re,
                im: left.im - right.im,
            };
            let d = ComplexV {
                re: left.re - right.re,
                im: left.im + right.im,
            };
            let f = d.square().fmadd_scalar(simd, tw_re, tw_im, s.square());
            let s_x2 = ComplexV {
                re: s.re + s.re,
                im: s.im + s.im,
            };
            let h = s_x2.mul(d);
            let (lo, hi) = emit_folded(f, h);
            store_off(ap, lo_off, lo);
            store_off(ap, hi_off, hi);
        }
        let xm = *ap.add(plan.mid_idx);
        *ap.add(plan.mid_idx) = xm.square().scale(four);
    }
}

#[inline(never)]
#[simd]
unsafe fn spectral_mul_prepared<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    ap: *mut ComplexV<S>,
    b: *const ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        *ap = real_product(*ap, *b, four);
        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut bp_ptr = b.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            let left = load_off(ap, lo_off);
            let right = load_off(ap, hi_off);
            let s = ComplexV {
                re: left.re + right.re,
                im: left.im - right.im,
            };
            let d = ComplexV {
                re: left.re - right.re,
                im: left.im + right.im,
            };
            let b0 = *bp_ptr;
            let b1 = *bp_ptr.add(1);
            bp_ptr = bp_ptr.add(2);
            let f = d.mul(b1).fmadd_scalar(simd, tw_re, tw_im, s.mul(b0));
            let h = s.fmadd(b1, d.mul(b0));
            let (lo, hi) = emit_folded(f, h);
            store_off(ap, lo_off, lo);
            store_off(ap, hi_off, hi);
        }
        let xm = *ap.add(plan.mid_idx);
        *ap.add(plan.mid_idx) = xm.mul(*b.add(1)).scale(four);
    }
}

#[inline(never)]
#[simd]
unsafe fn prepared_product_into<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    a: *const ComplexV<S>,
    b: *const ComplexV<S>,
    dp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        *dp = real_product(*a, *b, four);
        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut ap = a.add(2);
        let mut bp = b.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let a0 = *ap;
            let a1 = *ap.add(1);
            let b0 = *bp;
            let b1 = *bp.add(1);
            ap = ap.add(2);
            bp = bp.add(2);
            let f = a1.mul(b1).fmadd_scalar(simd, tw_re, tw_im, a0.mul(b0));
            let h = a0.fmadd(b1, a1.mul(b0));
            let (lo, hi) = emit_folded(f, h);
            store_off(dp, lo_off as usize, lo);
            store_off(dp, hi_off as usize, hi);
        }
        *dp.add(plan.mid_idx) = (*a.add(1)).mul(*b.add(1)).scale(four);
    }
}

#[cfg(test)]
#[inline(never)]
#[simd]
unsafe fn combine_squares<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    spec_x: *const ComplexV<S>,
    spec_y: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
    dp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let x0 = *spec_x;
        let y0 = *spec_y;
        let x2_dc = real_product(x0, x0, four);
        let y2_dc = real_product(y0, y0, four);
        *sp = y2_dc.add(x2_dc);
        *dp = y2_dc.sub(x2_dc);

        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut xp = spec_x.add(2);
        let mut yp = spec_y.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let x_s = *xp;
            let x_d = *xp.add(1);
            xp = xp.add(2);
            let fx = x_d.square().fmadd_scalar(simd, tw_re, tw_im, x_s.square());
            let hx = ComplexV {
                re: x_s.re + x_s.re,
                im: x_s.im + x_s.im,
            }
            .mul(x_d);

            let y_s = *yp;
            let y_d = *yp.add(1);
            yp = yp.add(2);
            let fy = y_d.square().fmadd_scalar(simd, tw_re, tw_im, y_s.square());
            let hy = ComplexV {
                re: y_s.re + y_s.re,
                im: y_s.im + y_s.im,
            }
            .mul(y_d);

            let (s_lo, s_hi) = emit_folded(fy.add(fx), hy.add(hx));
            let (d_lo, d_hi) = emit_folded(fy.sub(fx), hy.sub(hx));
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            store_off(sp, lo_off, s_lo);
            store_off(sp, hi_off, s_hi);
            store_off(dp, lo_off, d_lo);
            store_off(dp, hi_off, d_hi);
        }

        let x2_mid = (*spec_x.add(1)).square().scale(four);
        let y2_mid = (*spec_y.add(1)).square().scale(four);
        *sp.add(plan.mid_idx) = y2_mid.add(x2_mid);
        *dp.add(plan.mid_idx) = y2_mid.sub(x2_mid);
    }
}

/// Single-pass spectral computation of `(Y^2 + X^2, Y^2 - X^2, X * Y)` from prepared `(spec_x, spec_y)`.
/// Eliminates the second read pass over `spec_x`, `spec_y`, `bin_offs`, and `bin_tws` in every `ed_dbl`.
#[inline(never)]
#[simd]
unsafe fn combine_squares_and_xy<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    spec_x: *const ComplexV<S>,
    spec_y: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
    dp: *mut ComplexV<S>,
    xyp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let x0 = *spec_x;
        let y0 = *spec_y;
        let x2_dc = real_product(x0, x0, four);
        let y2_dc = real_product(y0, y0, four);
        let xy_dc = real_product(x0, y0, four);
        *sp = y2_dc.add(x2_dc);
        *dp = y2_dc.sub(x2_dc);
        *xyp = xy_dc;

        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut xp = spec_x.add(2);
        let mut yp = spec_y.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let x_s = *xp;
            let x_d = *xp.add(1);
            xp = xp.add(2);
            let y_s = *yp;
            let y_d = *yp.add(1);
            yp = yp.add(2);

            let fx = x_d.square().fmadd_scalar(simd, tw_re, tw_im, x_s.square());
            let hx = ComplexV {
                re: x_s.re + x_s.re,
                im: x_s.im + x_s.im,
            }
            .mul(x_d);

            let fy = y_d.square().fmadd_scalar(simd, tw_re, tw_im, y_s.square());
            let hy = ComplexV {
                re: y_s.re + y_s.re,
                im: y_s.im + y_s.im,
            }
            .mul(y_d);

            let fxy = x_d.mul(y_d).fmadd_scalar(simd, tw_re, tw_im, x_s.mul(y_s));
            let hxy = x_s.fmadd(y_d, x_d.mul(y_s));

            let (s_lo, s_hi) = emit_folded(fy.add(fx), hy.add(hx));
            let (d_lo, d_hi) = emit_folded(fy.sub(fx), hy.sub(hx));
            let (xy_lo, xy_hi) = emit_folded(fxy, hxy);
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            store_off(sp, lo_off, s_lo);
            store_off(sp, hi_off, s_hi);
            store_off(dp, lo_off, d_lo);
            store_off(dp, hi_off, d_hi);
            store_off(xyp, lo_off, xy_lo);
            store_off(xyp, hi_off, xy_hi);
        }

        let x_m = *spec_x.add(1);
        let y_m = *spec_y.add(1);
        let x2_mid = x_m.square().scale(four);
        let y2_mid = y_m.square().scale(four);
        let xy_mid = x_m.mul(y_m).scale(four);
        *sp.add(plan.mid_idx) = y2_mid.add(x2_mid);
        *dp.add(plan.mid_idx) = y2_mid.sub(x2_mid);
        *xyp.add(plan.mid_idx) = xy_mid;
    }
}

#[inline(never)]
#[simd]
unsafe fn combine_madd_eh<S: Simd, const IS_NEG: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    spec_x: *const ComplexV<S>,
    spec_y: *const ComplexV<S>,
    entry: *const ComplexV<S>,
    ep: *mut ComplexV<S>,
    hp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let sx_dc = *spec_x;
        let sy_dc = *spec_y;
        let ex_dc = *entry;
        let ey_dc = *entry.add(1);
        let p_xy = real_product(sx_dc, ey_dc, four);
        let p_yx = real_product(sy_dc, ex_dc, four);
        let p_yy = real_product(sy_dc, ey_dc, four);
        let p_xx = real_product(sx_dc, ex_dc, four);
        if IS_NEG {
            *ep = p_xy.sub(p_yx);
            *hp = p_yy.add(p_xx);
        } else {
            *ep = p_xy.add(p_yx);
            *hp = p_yy.sub(p_xx);
        }

        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut xp = spec_x.add(2);
        let mut yp = spec_y.add(2);
        let mut qp = entry.add(4);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let x0 = *xp;
            let x1 = *xp.add(1);
            let y0 = *yp;
            let y1 = *yp.add(1);
            let qx0 = *qp;
            let qx1 = *qp.add(1);
            let qy0 = *qp.add(2);
            let qy1 = *qp.add(3);
            xp = xp.add(2);
            yp = yp.add(2);
            qp = qp.add(4);

            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;

            {
                let fe_s0 = x0.mul(qy0);
                let fe_d0 = x1.mul(qy1);
                let he0 = x1.fmadd(qy0, x0.mul(qy1));
                let (fe_s, fe_d, he) = if IS_NEG {
                    (
                        y0.fnmadd(qx0, fe_s0),
                        y1.fnmadd(qx1, fe_d0),
                        y1.fnmadd(qx0, y0.fnmadd(qx1, he0)),
                    )
                } else {
                    (
                        y0.fmadd(qx0, fe_s0),
                        y1.fmadd(qx1, fe_d0),
                        y1.fmadd(qx0, y0.fmadd(qx1, he0)),
                    )
                };
                let fe = fe_d.fmadd_scalar(simd, tw_re, tw_im, fe_s);
                let (e_lo, e_hi) = emit_folded(fe, he);
                store_off(ep, lo_off, e_lo);
                store_off(ep, hi_off, e_hi);
            }

            {
                let fh_s0 = y0.mul(qy0);
                let fh_d0 = y1.mul(qy1);
                let hh0 = y1.fmadd(qy0, y0.mul(qy1));
                let (fh_s, fh_d, hh) = if IS_NEG {
                    (
                        x0.fmadd(qx0, fh_s0),
                        x1.fmadd(qx1, fh_d0),
                        x1.fmadd(qx0, x0.fmadd(qx1, hh0)),
                    )
                } else {
                    (
                        x0.fnmadd(qx0, fh_s0),
                        x1.fnmadd(qx1, fh_d0),
                        x1.fnmadd(qx0, x0.fnmadd(qx1, hh0)),
                    )
                };
                let fh = fh_d.fmadd_scalar(simd, tw_re, tw_im, fh_s);
                let (h_lo, h_hi) = emit_folded(fh, hh);
                store_off(hp, lo_off, h_lo);
                store_off(hp, hi_off, h_hi);
            }
        }

        let sx_m = *spec_x.add(1);
        let sy_m = *spec_y.add(1);
        let ex_m = *entry.add(2);
        let ey_m = *entry.add(3);
        let (em, hm) = if IS_NEG {
            (
                sy_m.fnmadd(ex_m, sx_m.mul(ey_m)).scale(four),
                sx_m.fmadd(ex_m, sy_m.mul(ey_m)).scale(four),
            )
        } else {
            (
                sy_m.fmadd(ex_m, sx_m.mul(ey_m)).scale(four),
                sx_m.fnmadd(ex_m, sy_m.mul(ey_m)).scale(four),
            )
        };
        *ep.add(plan.mid_idx) = em;
        *hp.add(plan.mid_idx) = hm;
    }
}

#[inline(always)]
unsafe fn sub_spectrum_in_place<S: Simd>(
    dp: *mut ComplexV<S>,
    rp: *const ComplexV<S>,
    n: usize,
) {
    unsafe {
        for i in 0..n {
            *dp.add(i) = (*dp.add(i)).sub(*rp.add(i));
        }
    }
}

#[inline(always)]
unsafe fn butterfly_spectra<S: Simd, const IS_NEG: bool>(
    ap: *mut ComplexV<S>,
    bp: *mut ComplexV<S>,
    n: usize,
) {
    unsafe {
        for i in 0..n {
            let av = *ap.add(i);
            let bv = *bp.add(i);
            if IS_NEG {
                *ap.add(i) = av.add(bv);
                *bp.add(i) = av.sub(bv);
            } else {
                *ap.add(i) = av.sub(bv);
                *bp.add(i) = av.add(bv);
            }
        }
    }
}

