#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TargetSpec;
    use crate::curve_e16::build_curve;

    fn edwards_scalar_mul_gmp(
        p0: (&Integer, &Integer),
        exp: &Integer,
        d: &Integer,
        ring_mod: &Integer,
    ) -> (Integer, Integer) {
        let nbits = crate::stage1::cache::integer_bit_len(exp);
        let mut acc = (Integer::from(0), Integer::from(1), Integer::from(1));
        let base = (
            mod_pos(p0.0, ring_mod),
            mod_pos(p0.1, ring_mod),
            Integer::from(1),
        );
        for bit in (0..nbits).rev() {
            acc = proj_ed_dbl_gmp((&acc.0, &acc.1, &acc.2), ring_mod);
            if exp.get_bit(bit as u32) {
                acc = proj_ed_add_gmp((&acc.0, &acc.1, &acc.2), (&base.0, &base.1, &base.2), d, ring_mod);
            }
        }
        let inv_z = invert_mod_n(&acc.2, ring_mod).expect("reference Z invertible");
        (
            mod_pos(&(acc.0 * &inv_z), ring_mod),
            mod_pos(&(acc.1 * &inv_z), ring_mod),
        )
    }

    fn test_mul_with_simd_odd<S: Simd, const ODD_M: usize>(
        simd: S,
        p: usize,
        shape: SimdDwtShape,
    ) {
        let lanes = S::f64s::LEN;
        let m = (Integer::from(1) << (p as u32)) - 1;
        let dwt = DwtPlan::new(simd, p, shape);

        let mut a_vals = Vec::with_capacity(lanes);
        let mut b_vals = Vec::with_capacity(lanes);
        for l in 0..lanes {
            let a = mod_pos(
                &(Integer::from(&m / ((3 + 2 * l) as u64)) + ((l as u64 + 1) * 123_456_789)),
                &m,
            );
            let b = mod_pos(
                &(Integer::from(&m / ((5 + 2 * l) as u64)) + ((l as u64 + 1) * 987_654_321)),
                &m,
            );
            a_vals.push(a);
            b_vals.push(b);
        }
        let a_refs: Vec<&Integer> = a_vals.iter().collect();
        let b_refs: Vec<&Integer> = b_vals.iter().collect();

        let z = ComplexV::zero(simd);
        let mut ra = AlignedBuf::new_filled(shape.half, z);
        let mut rb = AlignedBuf::new_filled(shape.half, z);
        dwt.import_into(simd, &a_refs, &m, &mut ra);
        dwt.import_into(simd, &b_refs, &m, &mut rb);
        assert_eq!(dwt.export(&ra, &m), a_vals, "import/export mismatch p={p} shape={shape:?}");

        let mut tmp = AlignedBuf::new_filled(shape.half, z);
        let mut out = AlignedBuf::new_filled(shape.half, z);
        let mut sa = AlignedBuf::new_filled(shape.half, z);
        let mut sb = AlignedBuf::new_filled(shape.half, z);
        let mut max_err = S::f64s::splat(simd, 0.0);

        unsafe {
            prepare_into::<S, ODD_M>(simd, &dwt, ra.as_ptr(), tmp.as_mut_ptr(), sa.as_mut_ptr());
            prepare_into::<S, ODD_M>(simd, &dwt, rb.as_ptr(), tmp.as_mut_ptr(), sb.as_mut_ptr());

            prepared_product_into(simd, &dwt, sa.as_ptr(), sb.as_ptr(), tmp.as_mut_ptr());
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                tmp.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got_ab = dwt.export(&out, &m);
        for l in 0..lanes {
            let exp = mod_pos(&Integer::from(&a_vals[l] * &b_vals[l]), &m);
            assert_eq!(got_ab[l], exp, "a*b mismatch p={p} shape={shape:?} lane={l}");
        }

        unsafe {
            forward::<S, ODD_M>(simd, &dwt, ra.as_ptr(), tmp.as_mut_ptr());
            spectral_square(simd, &dwt, tmp.as_mut_ptr());
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                tmp.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got_a2 = dwt.export(&out, &m);
        for l in 0..lanes {
            let exp = mod_pos(&Integer::from(&a_vals[l] * &a_vals[l]), &m);
            assert_eq!(got_a2[l], exp, "a^2 mismatch p={p} shape={shape:?} lane={l}");
        }

        let mut sum_s = AlignedBuf::new_filled(shape.half, z);
        let mut diff_s = AlignedBuf::new_filled(shape.half, z);
        let mut out_sum = AlignedBuf::new_filled(shape.half, z);
        let mut out_diff = AlignedBuf::new_filled(shape.half, z);
        unsafe {
            combine_squares(
                simd,
                &dwt,
                sa.as_ptr(),
                sb.as_ptr(),
                sum_s.as_mut_ptr(),
                diff_s.as_mut_ptr(),
            );
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                sum_s.as_mut_ptr(),
                out_sum.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                diff_s.as_mut_ptr(),
                out_diff.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got_sum = dwt.export(&out_sum, &m);
        let got_diff = dwt.export(&out_diff, &m);
        for l in 0..lanes {
            let a2 = Integer::from(&a_vals[l] * &a_vals[l]);
            let b2 = Integer::from(&b_vals[l] * &b_vals[l]);
            assert_eq!(
                got_sum[l],
                mod_pos(&Integer::from(&b2 + &a2), &m),
                "b^2+a^2 mismatch p={p} shape={shape:?} lane={l}"
            );
            assert_eq!(
                got_diff[l],
                mod_pos(&Integer::from(&b2 - &a2), &m),
                "b^2-a^2 mismatch p={p} shape={shape:?} lane={l}"
            );
        }
    }

    fn test_mul_with_simd<S: Simd>(simd: S, p: usize, shape: SimdDwtShape) {
        match shape.odd_m {
            1 => test_mul_with_simd_odd::<S, 1>(simd, p, shape),
            3 => test_mul_with_simd_odd::<S, 3>(simd, p, shape),
            5 => test_mul_with_simd_odd::<S, 5>(simd, p, shape),
            m => panic!("unsupported odd_m={m}"),
        }
    }

    #[test]
    fn all_odd_radices_and_pow2_shapes_multiply_exact() {
        let level = Level::new();
        let test_cases: &[(usize, usize, usize)] = &[
            (67, 1, 4),        // N=8 (fft4)
            (127, 1, 8),       // N=16 (fft8)
            (257, 3, 4),       // N=24 (radix3 + fft4)
            (521, 1, 16),      // N=32 (fft16)
            (607, 5, 4),       // N=40 (radix5 + fft4)
            (751, 3, 8),       // N=48 (radix3 + fft8)
            (1279, 1, 32),     // N=64 (fft32)
            (1279, 5, 8),      // N=80 (radix5 + fft8)
            (1619, 3, 16),     // N=96 (radix3 + fft16)
            (2281, 1, 64),     // N=128 (r4 + fft16)
            (2557, 5, 16),     // N=160 (radix5 + fft16)
            (3217, 3, 32),     // N=192 (radix3 + fft32)
            (4423, 1, 128),    // N=256 (r4 + fft32)
            (9941, 1, 256),    // N=512 (r4 + r4 + fft16)
            (19937, 1, 512),   // N=1024 (r4 + r4 + fft32)
            (44497, 5, 256),   // N=2560 (radix5 + 256)
            (86243, 5, 512),   // N=5120 (radix5 + 512)
            (132049, 1, 4096), // N=8192 (r4 x 4 + fft16)
            (216091, 3, 2048), // N=12288 (radix3 + 2048)
        ];
        for &(p, odd_m, pow2_m) in test_cases {
            let half = odd_m * pow2_m;
            let shape = SimdDwtShape {
                n: 2 * half,
                half,
                odd_m,
                pow2_m,
            };
            dispatch!(level, simd => test_mul_with_simd(simd, p, shape));
        }
    }

    fn test_carry_repair_with_simd<S: Simd>(simd: S, p: usize, shape: SimdDwtShape) {
        let m = (Integer::from(1) << (p as u32)) - 1;
        let lanes = S::f64s::LEN;
        let dwt = DwtPlan::new(simd, p, shape);
        let a_vals: Vec<Integer> = (0..lanes)
            .map(|l| Integer::from(&m - (1_u64 << (l * 7))))
            .collect();
        let b_vals: Vec<Integer> = (0..lanes)
            .map(|l| Integer::from(&m - (3_u64 + l as u64 * 17)))
            .collect();
        let a_refs: Vec<&Integer> = a_vals.iter().collect();
        let b_refs: Vec<&Integer> = b_vals.iter().collect();
        let z = ComplexV::zero(simd);
        let mut ra = AlignedBuf::new_filled(shape.half, z);
        let mut rb = AlignedBuf::new_filled(shape.half, z);
        dwt.import_into(simd, &a_refs, &m, &mut ra);
        dwt.import_into(simd, &b_refs, &m, &mut rb);
        let mut tmp = AlignedBuf::new_filled(shape.half, z);
        let mut out = AlignedBuf::new_filled(shape.half, z);
        let mut sa = AlignedBuf::new_filled(shape.half, z);
        let mut sb = AlignedBuf::new_filled(shape.half, z);
        let mut max_err = S::f64s::splat(simd, 0.0);
        unsafe {
            prepare_into::<S, 3>(simd, &dwt, ra.as_ptr(), tmp.as_mut_ptr(), sa.as_mut_ptr());
            prepare_into::<S, 3>(simd, &dwt, rb.as_ptr(), tmp.as_mut_ptr(), sb.as_mut_ptr());
            prepared_product_into(simd, &dwt, sa.as_ptr(), sb.as_ptr(), tmp.as_mut_ptr());
            inverse_and_normalize::<S, 3, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                tmp.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got = dwt.export(&out, &m);
        for l in 0..lanes {
            let exp = mod_pos(&Integer::from(&a_vals[l] * &b_vals[l]), &m);
            assert_eq!(got[l], exp, "carry repair mismatch lane {l}");
        }
    }

    #[test]
    fn boundary_carry_repair_matches_exact_arithmetic() {
        let level = Level::new();
        let p = 1619_usize;
        let shape = select_simd_dwt_shape(p as u64, 0.0, 0).unwrap();
        dispatch!(level, simd => test_carry_repair_with_simd(simd, p, shape));
    }

    #[test]
    fn general_simd_stage1_matches_gmp_across_wide_exponents() {
        let lanes = native_simd_lanes();
        for &(p, b1) in &[
            (67_u64, 250_u64),
            (127, 250),
            (521, 250),
            (1279, 250),
            (1619, 250),
            (2281, 200),
            (4423, 150),
            (9941, 100),
            (19937, 80),
            (44497, 50),
        ] {
            let target = TargetSpec::from_mersenne(p, Vec::new());
            let ring_mod = target.m_full.clone();
            let mut curves = Vec::with_capacity(lanes);
            for idx in 0..lanes {
                let model = if idx == 0 { 1 } else { 16 };
                let param = if idx == 0 { 1 } else { idx as u64 };
                let mut res = FactorResult::default();
                let c = build_curve(&target, model, idx as u64, param, &ring_mod, &mut res)
                    .unwrap()
                    .expect("curve build");
                curves.push(c);
            }

            let slot_b = simd_batch_slot_bytes(p, 0.0, 0).unwrap();
            let plan = Stage1Plan::build(b1, 1, slot_b, 32 * 1024 * 1024, 1);
            let opt = Stage1Options {
                b1,
                b1_prev_target: 0,
                resume_from_prime: 0,
                prev_extra_powers: Vec::new(),
                start_ed: None,
                stop_flag: None,
            };
            let inputs: Vec<SimdBatchCurveInput<'_>> = curves
                .iter()
                .map(|c| SimdBatchCurveInput {
                    curve: c,
                    start_ed: None,
                })
                .collect();
            let batch_out = run_stage1_edwards_wnaf_simd_batch(
                &target, &ring_mod, &inputs, &plan, &opt, 0.0, 0,
            );

            for (i, (curve, out)) in curves.iter().zip(batch_out).enumerate() {
                let simd_rep = match out {
                    SimdCurveOutcome::Report(r) => *r,
                    SimdCurveOutcome::Fallback(msg) => {
                        panic!("unexpected fallback on M{p} lane {i}: {msg}")
                    }
                };
                let ref_ed = edwards_scalar_mul_gmp(
                    (&curve.ed_x0, &curve.ed_y0),
                    &plan.exponent,
                    &curve.ed_d,
                    &ring_mod,
                );
                assert_eq!(
                    simd_rep.ed_point.as_ref(),
                    Some(&ref_ed),
                    "M{p} lane {i} affine ed_point mismatch vs exact GMP reference"
                );
                let ref_qx = mod_pos(&(Integer::from(1) + &ref_ed.1), &ring_mod);
                let ref_qz = mod_pos(&(Integer::from(1) + &ring_mod - &ref_ed.1), &ring_mod);
                let lhs = mod_pos(&Integer::from(&simd_rep.q.x * &ref_qz), &ring_mod);
                let rhs = mod_pos(&Integer::from(&ref_qx * &simd_rep.q.z), &ring_mod);
                assert_eq!(lhs, rhs, "M{p} lane {i} Montgomery X/Z mismatch vs exact GMP reference");
            }
        }
    }
}
