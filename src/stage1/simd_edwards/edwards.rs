#[inline(never)]
#[simd]
fn ed_dbl<S: Simd, const ODD_M: usize, const NEED_T: bool, const CHECK_ERR: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
) -> Result<(), f64> {
    let sc1 = plan.norm_scales.as_ptr();
    let sc2 = plan.norm_scales_x2.as_ptr();
    let half = st.half;
    let rx = st.slot_mut_ptr(ExecState::<S>::RX);
    let ry = st.slot_mut_ptr(ExecState::<S>::RY);
    let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
    let rt = st.slot_mut_ptr(ExecState::<S>::RT);
    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
    let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
    let mut mr = st.max_roundoff;
    unsafe {
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s1);
        combine_squares_and_xy(simd, plan, s0, s1, tmp, ry, rt);

        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s2);

        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, ry, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s3);

        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc2, rt, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);

        forward::<S, ODD_M>(simd, plan, rz, tmp);
        spectral_square(simd, plan, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc2, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s1);
        sub_spectrum_in_place(s1, s2, half);

        prepared_product_into(simd, plan, s2, s3, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, ry, &mut mr)?;

        prepared_product_into(simd, plan, s2, s1, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rz, &mut mr)?;

        prepared_product_into(simd, plan, s0, s1, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rx, &mut mr)?;

        if NEED_T {
            prepared_product_into(simd, plan, s0, s3, tmp);
            inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rt, &mut mr)?;
        }
    }
    st.max_roundoff = mr;
    Ok(())
}

#[inline(never)]
#[simd]
fn ed_madd<S: Simd, const ODD_M: usize, const IS_NEG: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
    entry: &[ComplexV<S>],
) -> Result<(), f64> {
    let sc1 = plan.norm_scales.as_ptr();
    let half = st.half;
    let entry_p = entry.as_ptr();
    let entry_c = unsafe { entry_p.add(2 * half) };
    let rx = st.slot_mut_ptr(ExecState::<S>::RX);
    let ry = st.slot_mut_ptr(ExecState::<S>::RY);
    let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
    let rt = st.slot_mut_ptr(ExecState::<S>::RT);
    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
    let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
    let mut mr = st.max_roundoff;
    unsafe {
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s1);
        combine_madd_eh::<S, IS_NEG>(simd, plan, s0, s1, entry_p, tmp, ry);

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, ry, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s1);

        forward::<S, ODD_M>(simd, plan, rt, tmp);
        spectral_mul_prepared(simd, plan, tmp, entry_c);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;

        prepare_into::<S, ODD_M>(simd, plan, rz, tmp, s2);
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s3);
        butterfly_spectra::<S, IS_NEG>(s2, s3, half);

        prepared_product_into(simd, plan, s1, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, ry, &mut mr)?;

        prepared_product_into(simd, plan, s2, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rz, &mut mr)?;

        prepared_product_into(simd, plan, s0, s2, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;
    }
    st.max_roundoff = mr;
    Ok(())
}

#[inline(never)]
fn execute_wnaf_loop<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
    table: &TableArena<S>,
    ops: &[u16],
    stop_flag: Option<&AtomicBool>,
) -> ExecResult {
    let mut dbls_total = 0_u64;
    let mut madds_total = 0_u64;
    for (op_i, &op) in ops.iter().enumerate() {
        if (op_i & 31) == 0 && should_stop(stop_flag) {
            return ExecResult::Interrupted;
        }
        let check_dbl = op_i < 16 || (op_i & 63) == 0;
        let dbls = (op >> 10) as usize;
        let code = (op & 0x3FF) as usize;
        if code == 0 {
            if check_dbl {
                for _ in 0..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, true>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            } else {
                for _ in 0..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, false>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            }
            dbls_total += dbls as u64;
        } else {
            if check_dbl {
                for _ in 1..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, true>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            } else {
                for _ in 1..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, false>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            }
            if dbls > 0
                && let Err(err) = ed_dbl::<S, ODD_M, true, true>(simd, plan, st)
            {
                return ExecResult::Roundoff(op_i, "dbl_t", err);
            }
            dbls_total += dbls as u64;
            let c = code - 1;
            let tidx = c >> 1;
            let entry = unsafe { table.entry_unchecked(tidx) };
            let res = if (c & 1) != 0 {
                ed_madd::<S, ODD_M, true>(simd, plan, st, entry)
            } else {
                ed_madd::<S, ODD_M, false>(simd, plan, st, entry)
            };
            if let Err(err) = res {
                return ExecResult::Roundoff(op_i, "madd", err);
            }
            madds_total += 1;
        }
    }
    ExecResult::Ok {
        dbls: dbls_total,
        madds: madds_total,
    }
}

/// Interleave two prepared spectra `(sx, sy)` into the `[x_dc, y_dc, x_mid, y_mid, x_s, x_d, y_s, y_d, ...]`
/// layout expected by `combine_madd_eh`.
fn pack_xy_pair<S: Simd>(half: usize, sx: &[ComplexV<S>], sy: &[ComplexV<S>], dst: &mut [ComplexV<S>]) {
    let pair_count = half / 2 - 1;
    dst[0] = sx[0];
    dst[1] = sy[0];
    dst[2] = sx[1];
    dst[3] = sy[1];
    for slot in 0..pair_count {
        let s_off = 2 + 2 * slot;
        let d_off = 4 + 4 * slot;
        dst[d_off] = sx[s_off];
        dst[d_off + 1] = sx[s_off + 1];
        dst[d_off + 2] = sy[s_off];
        dst[d_off + 3] = sy[s_off + 1];
    }
}

/// Projective untwisted Edwards addition `st <- st + P2` with precomputed fixed `P2`
/// (`p2_xy` interleaved `(X2, Y2)`, `p2_z = prep(Z2)`, `p2_dt = prep(d * T2)`).
#[inline(never)]
#[simd]
#[allow(clippy::too_many_arguments)]
fn ed_add_fixed_proj<S: Simd, const ODD_M: usize, const NEED_T: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
    p2_xy: *const ComplexV<S>,
    p2_z: *const ComplexV<S>,
    p2_dt: *const ComplexV<S>,
) -> Result<(), f64> {
    let sc1 = plan.norm_scales.as_ptr();
    let half = st.half;
    let rx = st.slot_mut_ptr(ExecState::<S>::RX);
    let ry = st.slot_mut_ptr(ExecState::<S>::RY);
    let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
    let rt = st.slot_mut_ptr(ExecState::<S>::RT);
    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
    let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
    let mut mr = st.max_roundoff;
    unsafe {
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s1);
        combine_madd_eh::<S, false>(simd, plan, s0, s1, p2_xy, tmp, ry);

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0); // s0 = prep(E)

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, ry, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s1); // s1 = prep(H)

        forward::<S, ODD_M>(simd, plan, rt, tmp);
        spectral_mul_prepared(simd, plan, tmp, p2_dt);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?; // rx = C = T1 * (d*T2)

        forward::<S, ODD_M>(simd, plan, rz, tmp);
        spectral_mul_prepared(simd, plan, tmp, p2_z);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, ry, &mut mr)?; // ry = D = Z1 * Z2

        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s2);
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s3);
        butterfly_spectra::<S, false>(s2, s3, half); // s2 = prep(F = D - C), s3 = prep(G = D + C)

        prepared_product_into(simd, plan, s0, s2, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?; // X3 = E * F

        prepared_product_into(simd, plan, s1, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, ry, &mut mr)?; // Y3 = H * G

        prepared_product_into(simd, plan, s2, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rz, &mut mr)?; // Z3 = F * G

        if NEED_T {
            prepared_product_into(simd, plan, s0, s1, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rt, &mut mr)?; // T3 = E * H
        }
    }
    st.max_roundoff = mr;
    Ok(())
}

/// Builds the full `w`-NAF odd-multiples `TableArena` (`P, 3P, 5P, ..., (2*npts-1)P`) and
/// initializes `st` to `top_idx` entirely inside the native-width SIMD DWT engine using
/// projective Edwards arithmetic + 1 Montgomery batch inversion per curve mod `ring_mod`.
#[allow(clippy::too_many_arguments)]
fn build_table_simd<S: Simd, const ODD_M: usize>(
    simd: S,
    dwt: &DwtPlan<S>,
    st: &mut ExecState<S>,
    table: &mut TableArena<S>,
    p1_lanes: &[(Integer, Integer)],
    lane_active: &[bool],
    donor: usize,
    d_lanes: &[Integer],
    ring_mod: &Integer,
    npts: usize,
    top_idx: usize,
) -> Result<(), ExecResult> {
    let lanes = S::f64s::LEN;
    let half = st.half;
    let sc1 = dwt.norm_scales.as_ptr();
    let z0 = ComplexV::zero(simd);

    // Import d -> prepared d_spec
    let d_refs: Vec<&Integer> = d_lanes.iter().collect();
    let mut d_spec = AlignedBuf::new_filled(half, z0);
    dwt.import_into(simd, &d_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
    unsafe {
        prepare_into::<S, ODD_M>(
            simd,
            dwt,
            st.slot_ptr(ExecState::<S>::RX),
            st.slot_mut_ptr(ExecState::<S>::TMP),
            d_spec.as_mut_ptr(),
        );
    }

    // Import P1 = (x1, y1, 1)
    let x1_refs: Vec<&Integer> = p1_lanes.iter().map(|p| &p.0).collect();
    let y1_refs: Vec<&Integer> = p1_lanes.iter().map(|p| &p.1).collect();
    let one_int = Integer::from(1);
    let one_refs = vec![&one_int; lanes];
    dwt.import_into(simd, &x1_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
    dwt.import_into(simd, &y1_refs, ring_mod, st.slot_mut(ExecState::<S>::RY));
    dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));

    let mut top_x = AlignedBuf::new_filled(half, z0);
    let mut top_y = AlignedBuf::new_filled(half, z0);
    if top_idx == 0 {
        top_x.copy_from_slice(st.slot(ExecState::<S>::RX));
        top_y.copy_from_slice(st.slot(ExecState::<S>::RY));
    }

    // Entry 0: (prep(x1), prep(y1), prep(d * x1 * y1)), and RT = x1 * y1
    let mut mr = st.max_roundoff;
    unsafe {
        let rx = st.slot_ptr(ExecState::<S>::RX);
        let ry = st.slot_ptr(ExecState::<S>::RY);
        let rt = st.slot_mut_ptr(ExecState::<S>::RT);
        let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
        let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
        let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
        let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
        let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
        prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
        prepared_product_into(simd, dwt, s0, s1, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rt, &mut mr)
            .map_err(|e| ExecResult::Roundoff(0, "table_t1", e))?;
        prepare_into::<S, ODD_M>(simd, dwt, rt, tmp, s3);
        prepared_product_into(simd, dwt, s3, d_spec.as_ptr(), tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, s2, &mut mr)
            .map_err(|e| ExecResult::Roundoff(0, "table_c0", e))?;
        prepare_into::<S, ODD_M>(simd, dwt, s2, tmp, s3);
    }
    st.max_roundoff = mr;
    table.write_entry(
        0,
        half,
        st.slot(ExecState::<S>::SPEC0),
        st.slot(ExecState::<S>::SPEC1),
        st.slot(ExecState::<S>::SPEC3),
    );

    if npts <= 1 {
        st.slot_mut(ExecState::<S>::RX).copy_from_slice(&top_x);
        st.slot_mut(ExecState::<S>::RY).copy_from_slice(&top_y);
        dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
        return Ok(());
    }

    // Save P1 = (X1, Y1, Z1=1, T1=x1*y1), compute 2P, and precompute fixed spectra for 2P.
    let mut p1_x = AlignedBuf::new_filled(half, z0);
    let mut p1_y = AlignedBuf::new_filled(half, z0);
    let mut p1_z = AlignedBuf::new_filled(half, z0);
    let mut p1_t = AlignedBuf::new_filled(half, z0);
    p1_x.copy_from_slice(st.slot(ExecState::<S>::RX));
    p1_y.copy_from_slice(st.slot(ExecState::<S>::RY));
    p1_z.copy_from_slice(st.slot(ExecState::<S>::RZ));
    p1_t.copy_from_slice(st.slot(ExecState::<S>::RT));

    ed_dbl::<S, ODD_M, true, true>(simd, dwt, st)
        .map_err(|e| ExecResult::Roundoff(0, "table_2p", e))?;

    let mut p2_xy = AlignedBuf::new_filled(2 * half, z0);
    let mut p2_z = AlignedBuf::new_filled(half, z0);
    let mut p2_dt = AlignedBuf::new_filled(half, z0);
    mr = st.max_roundoff;
    unsafe {
        let rx = st.slot_mut_ptr(ExecState::<S>::RX);
        let ry = st.slot_ptr(ExecState::<S>::RY);
        let rz = st.slot_ptr(ExecState::<S>::RZ);
        let rt = st.slot_ptr(ExecState::<S>::RT);
        let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
        let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
        let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
        prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
        prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, p2_z.as_mut_ptr());
        prepare_into::<S, ODD_M>(simd, dwt, rt, tmp, p2_dt.as_mut_ptr());
        prepared_product_into(simd, dwt, p2_dt.as_ptr(), d_spec.as_ptr(), tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rx, &mut mr)
            .map_err(|e| ExecResult::Roundoff(0, "table_dt2", e))?;
        prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, p2_dt.as_mut_ptr());
    }
    st.max_roundoff = mr;
    pack_xy_pair(
        half,
        st.slot(ExecState::<S>::SPEC0),
        st.slot(ExecState::<S>::SPEC1),
        &mut p2_xy,
    );

    // Restore P1 into st and generate 3P, 5P, ..., (2*npts-1)P + Z prefix products in SIMD.
    st.slot_mut(ExecState::<S>::RX).copy_from_slice(&p1_x);
    st.slot_mut(ExecState::<S>::RY).copy_from_slice(&p1_y);
    st.slot_mut(ExecState::<S>::RZ).copy_from_slice(&p1_z);
    st.slot_mut(ExecState::<S>::RT).copy_from_slice(&p1_t);

    let m = npts - 1;
    let mut proj_x = AlignedBuf::new_filled(m * half, z0);
    let mut proj_y = AlignedBuf::new_filled(m * half, z0);
    let mut proj_z = AlignedBuf::new_filled(m * half, z0);
    let mut prefix_z = AlignedBuf::new_filled(m * half, z0);

    for k in 0..m {
        if k + 1 < m {
            ed_add_fixed_proj::<S, ODD_M, true>(
                simd,
                dwt,
                st,
                p2_xy.as_ptr(),
                p2_z.as_ptr(),
                p2_dt.as_ptr(),
            )
            .map_err(|e| ExecResult::Roundoff(0, "table_add", e))?;
        } else {
            ed_add_fixed_proj::<S, ODD_M, false>(
                simd,
                dwt,
                st,
                p2_xy.as_ptr(),
                p2_z.as_ptr(),
                p2_dt.as_ptr(),
            )
            .map_err(|e| ExecResult::Roundoff(0, "table_add", e))?;
        }
        let off = k * half;
        proj_x[off..off + half].copy_from_slice(st.slot(ExecState::<S>::RX));
        proj_y[off..off + half].copy_from_slice(st.slot(ExecState::<S>::RY));
        proj_z[off..off + half].copy_from_slice(st.slot(ExecState::<S>::RZ));

        if k == 0 {
            prefix_z[0..half].copy_from_slice(st.slot(ExecState::<S>::RZ));
        } else {
            mr = st.max_roundoff;
            unsafe {
                let prev_p = prefix_z.as_ptr().add((k - 1) * half);
                let cur_z = st.slot_ptr(ExecState::<S>::RZ);
                let dst_p = prefix_z.as_mut_ptr().add(off);
                let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
                let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
                let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
                prepare_into::<S, ODD_M>(simd, dwt, prev_p, tmp, s0);
                prepare_into::<S, ODD_M>(simd, dwt, cur_z, tmp, s1);
                prepared_product_into(simd, dwt, s0, s1, tmp);
                inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, dst_p, &mut mr)
                    .map_err(|e| ExecResult::Roundoff(0, "table_pref", e))?;
            }
            st.max_roundoff = mr;
        }
    }

    // Export final prefix product (4 integers total) and perform 1 modular inverse per active lane.
    let acc_lanes = dwt.export(&prefix_z[(m - 1) * half..m * half], ring_mod);
    let mut inv_lanes: Vec<Integer> = vec![Integer::new(); lanes];
    for l in 0..lanes {
        if !lane_active[l] {
            continue;
        }
        let v = mod_pos(&acc_lanes[l], ring_mod);
        if v == 0 {
            return Err(ExecResult::SetupNonUnit);
        }
        match invert_mod_n(&v, ring_mod) {
            Ok(inv) => inv_lanes[l] = inv,
            Err(_) => return Err(ExecResult::SetupNonUnit),
        }
    }
    for l in 0..lanes {
        if !lane_active[l] {
            inv_lanes[l] = inv_lanes[donor].clone();
        }
    }
    let inv_refs: Vec<&Integer> = inv_lanes.iter().collect();
    dwt.import_into(simd, &inv_refs, ring_mod, st.slot_mut(ExecState::<S>::RT));

    // Unwind Montgomery batch inversion and populate TableArena entries `j = npts-1 ..= 1` in SIMD.
    for j in (1..npts).rev() {
        let k = j - 1;
        let off = k * half;
        mr = st.max_roundoff;
        unsafe {
            let rx = st.slot_mut_ptr(ExecState::<S>::RX);
            let ry = st.slot_mut_ptr(ExecState::<S>::RY);
            let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
            let rt = st.slot_mut_ptr(ExecState::<S>::RT);
            let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
            let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
            let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
            let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
            let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);

            if j == 1 {
                std::ptr::copy_nonoverlapping(rt, rz, half);
            } else {
                prepare_into::<S, ODD_M>(simd, dwt, rt, tmp, s3); // prep(inv_acc)
                prepare_into::<S, ODD_M>(simd, dwt, prefix_z.as_ptr().add((k - 1) * half), tmp, s0);
                prepared_product_into(simd, dwt, s3, s0, tmp);
                inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rz, &mut mr)
                    .map_err(|e| ExecResult::Roundoff(0, "table_zinv", e))?;
                prepare_into::<S, ODD_M>(simd, dwt, proj_z.as_ptr().add(off), tmp, s1);
                prepared_product_into(simd, dwt, s3, s1, tmp);
                inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rt, &mut mr)
                    .map_err(|e| ExecResult::Roundoff(0, "table_inva", e))?;
            }

            prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s3); // prep(z_inv)
            prepare_into::<S, ODD_M>(simd, dwt, proj_x.as_ptr().add(off), tmp, s0);
            prepared_product_into(simd, dwt, s0, s3, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rx, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_ax", e))?;

            prepare_into::<S, ODD_M>(simd, dwt, proj_y.as_ptr().add(off), tmp, s1);
            prepared_product_into(simd, dwt, s1, s3, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, ry, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_ay", e))?;

            prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
            prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
            prepared_product_into(simd, dwt, s0, s1, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rz, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_xy", e))?;
            prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s2);
            prepared_product_into(simd, dwt, s2, d_spec.as_ptr(), tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rz, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_c", e))?;
            prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s2);
        }
        st.max_roundoff = mr;

        if j == top_idx {
            top_x.copy_from_slice(st.slot(ExecState::<S>::RX));
            top_y.copy_from_slice(st.slot(ExecState::<S>::RY));
        }
        table.write_entry(
            j,
            half,
            st.slot(ExecState::<S>::SPEC0),
            st.slot(ExecState::<S>::SPEC1),
            st.slot(ExecState::<S>::SPEC2),
        );
    }

    // Initialize w-NAF accumulator to `top_idx` point with Z = 1.
    st.slot_mut(ExecState::<S>::RX).copy_from_slice(&top_x);
    st.slot_mut(ExecState::<S>::RY).copy_from_slice(&top_y);
    dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
    Ok(())
}

type BatchExportedTriples = (Vec<Integer>, Vec<Integer>, Vec<Integer>);
type BatchRunOutput = (ExecResult, Vec<f64>, Option<BatchExportedTriples>);

type SimdScratchKey = (usize, SimdDwtShape, usize, TypeId);

thread_local! {
    static SIMD_WORKER_SCRATCH: RefCell<Option<(SimdScratchKey, Box<dyn Any>)>> =
        const { RefCell::new(None) };
}
