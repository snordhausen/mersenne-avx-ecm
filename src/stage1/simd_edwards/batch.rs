
struct SimdBatchScratch<S: Simd> {
    dwt: DwtPlan<S>,
    table: TableArena<S>,
    st: ExecState<S>,
}

#[allow(clippy::too_many_arguments)]
fn run_batch_with_simd_odd<S: Simd + 'static, const ODD_M: usize>(
    simd: S,
    shape: SimdDwtShape,
    p: usize,
    p1_lanes: &[(Integer, Integer)],
    prebuilt_pts: Option<&[Vec<(Integer, Integer)>]>,
    lane_active: &[bool],
    donor: usize,
    d_lanes: &[Integer],
    ring_mod: &Integer,
    plan_s1: &Stage1Plan,
    stop_flag: Option<&AtomicBool>,
) -> BatchRunOutput {
    let lanes = S::f64s::LEN;
    let npts = 1_usize << (plan_s1.naf.w - 2);
    let half = shape.half;
    let top_idx = plan_s1.naf.top_idx;
    let key: SimdScratchKey = (p, shape, npts, TypeId::of::<S>());

    SIMD_WORKER_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let reuse = guard.as_ref().is_some_and(|(k, _)| *k == key);
        if !reuse {
            let scratch = SimdBatchScratch {
                dwt: DwtPlan::new(simd, p, shape),
                table: TableArena::new(simd, npts, half),
                st: ExecState::new(simd, half),
            };
            *guard = Some((key, Box::new(scratch)));
        }
        let scratch = guard
            .as_mut()
            .unwrap()
            .1
            .downcast_mut::<SimdBatchScratch<S>>()
            .expect("SIMD worker scratch type matches TypeId key");
        let dwt = &scratch.dwt;
        let table = &mut scratch.table;
        let st = &mut scratch.st;
        st.max_roundoff = S::f64s::splat(simd, 0.0);

        if let Some(lane_pts) = prebuilt_pts {
            let mut xs_refs: Vec<&Integer> = Vec::with_capacity(lanes);
            let mut ys_refs: Vec<&Integer> = Vec::with_capacity(lanes);
            let mut cs_vals: Vec<Integer> = Vec::with_capacity(lanes);

            for j in 0..npts {
                xs_refs.clear();
                ys_refs.clear();
                cs_vals.clear();
                for l in 0..lanes {
                    let pt = if lane_active[l] {
                        &lane_pts[l][j]
                    } else {
                        &lane_pts[donor][j]
                    };
                    xs_refs.push(&pt.0);
                    ys_refs.push(&pt.1);
                    cs_vals.push(mod_pos(
                        &(Integer::from(&d_lanes[l] * &pt.0) * &pt.1),
                        ring_mod,
                    ));
                }
                let cs_refs: Vec<&Integer> = cs_vals.iter().collect();
                dwt.import_into(simd, &xs_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
                dwt.import_into(simd, &ys_refs, ring_mod, st.slot_mut(ExecState::<S>::RY));
                dwt.import_into(simd, &cs_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
                unsafe {
                    let rx = st.slot_ptr(ExecState::<S>::RX);
                    let ry = st.slot_ptr(ExecState::<S>::RY);
                    let rz = st.slot_ptr(ExecState::<S>::RZ);
                    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
                    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
                    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
                    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
                    prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
                    prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
                    prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s2);
                }
                table.write_entry(
                    j,
                    half,
                    st.slot(ExecState::<S>::SPEC0),
                    st.slot(ExecState::<S>::SPEC1),
                    st.slot(ExecState::<S>::SPEC2),
                );
            }

            xs_refs.clear();
            ys_refs.clear();
            let one_int = Integer::from(1);
            let one_refs = vec![&one_int; lanes];
            for l in 0..lanes {
                let pt = if lane_active[l] {
                    &lane_pts[l][top_idx]
                } else {
                    &lane_pts[donor][top_idx]
                };
                xs_refs.push(&pt.0);
                ys_refs.push(&pt.1);
            }
            dwt.import_into(simd, &xs_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
            dwt.import_into(simd, &ys_refs, ring_mod, st.slot_mut(ExecState::<S>::RY));
            dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
        } else if let Err(exec_err) = build_table_simd::<S, ODD_M>(
            simd,
            dwt,
            st,
            table,
            p1_lanes,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            npts,
            top_idx,
        ) {
            let roundoff = st.max_roundoff.as_slice().to_vec();
            return (exec_err, roundoff, None);
        }

        let res =
            execute_wnaf_loop::<S, ODD_M>(simd, dwt, st, table, &plan_s1.naf.ops, stop_flag);
        let roundoff = st.max_roundoff.as_slice().to_vec();
        let exported = matches!(res, ExecResult::Ok { .. }).then(|| {
            (
                dwt.export(st.slot(ExecState::<S>::RX), ring_mod),
                dwt.export(st.slot(ExecState::<S>::RY), ring_mod),
                dwt.export(st.slot(ExecState::<S>::RZ), ring_mod),
            )
        });
        (res, roundoff, exported)
    })
}

#[allow(clippy::too_many_arguments)]
fn run_batch_with_simd<S: Simd + 'static>(
    simd: S,
    shape: SimdDwtShape,
    p: usize,
    p1_lanes: &[(Integer, Integer)],
    prebuilt_pts: Option<&[Vec<(Integer, Integer)>]>,
    lane_active: &[bool],
    donor: usize,
    d_lanes: &[Integer],
    ring_mod: &Integer,
    plan_s1: &Stage1Plan,
    stop_flag: Option<&AtomicBool>,
) -> BatchRunOutput {
    match shape.odd_m {
        1 => run_batch_with_simd_odd::<S, 1>(
            simd,
            shape,
            p,
            p1_lanes,
            prebuilt_pts,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            plan_s1,
            stop_flag,
        ),
        3 => run_batch_with_simd_odd::<S, 3>(
            simd,
            shape,
            p,
            p1_lanes,
            prebuilt_pts,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            plan_s1,
            stop_flag,
        ),
        5 => run_batch_with_simd_odd::<S, 5>(
            simd,
            shape,
            p,
            p1_lanes,
            prebuilt_pts,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            plan_s1,
            stop_flag,
        ),
        m => unreachable!("unsupported odd_m={m}"),
    }
}

// ================================================================================================
// Fast projective + Montgomery batch-inversion odd-multiple table builder (1 inv/curve vs 2*npts)
// ================================================================================================

fn proj_ed_dbl_gmp(
    (x, y, z): (&Integer, &Integer, &Integer),
    ring_mod: &Integer,
) -> (Integer, Integer, Integer) {
    let b = Integer::from(x + y);
    let b2 = mod_pos(&Integer::from(&b * &b), ring_mod);
    let c = mod_pos(&Integer::from(x * x), ring_mod);
    let d = mod_pos(&Integer::from(y * y), ring_mod);
    let e = mod_pos(&Integer::from(&c + &d), ring_mod);
    let h = mod_pos(&Integer::from(z * z), ring_mod);
    let j_raw = &e - Integer::from(&h << 1);
    let j = mod_pos(&j_raw, ring_mod);
    let b2_minus_e = Integer::from(&b2 - &e);
    let c_minus_d = Integer::from(&c - &d);
    let x3 = mod_pos(&Integer::from(&b2_minus_e * &j), ring_mod);
    let y3 = mod_pos(&Integer::from(&e * &c_minus_d), ring_mod);
    let z3 = mod_pos(&Integer::from(&e * &j), ring_mod);
    (x3, y3, z3)
}

fn proj_ed_add_gmp(
    (x1, y1, z1): (&Integer, &Integer, &Integer),
    (x2, y2, z2): (&Integer, &Integer, &Integer),
    d: &Integer,
    ring_mod: &Integer,
) -> (Integer, Integer, Integer) {
    let a = mod_pos(&Integer::from(z1 * z2), ring_mod);
    let b = mod_pos(&Integer::from(&a * &a), ring_mod);
    let c = mod_pos(&Integer::from(x1 * x2), ring_mod);
    let dd = mod_pos(&Integer::from(y1 * y2), ring_mod);
    let e = mod_pos(&(Integer::from(d * &c) * &dd), ring_mod);
    let f = mod_pos(&Integer::from(&b - &e), ring_mod);
    let g = mod_pos(&Integer::from(&b + &e), ring_mod);
    let s1 = Integer::from(x1 + y1);
    let s2 = Integer::from(x2 + y2);
    let cross = mod_pos(&(Integer::from(&s1 * &s2) - &c - &dd), ring_mod);
    let dd_minus_c = Integer::from(&dd - &c);
    let x3 = mod_pos(&(Integer::from(&a * &f) * &cross), ring_mod);
    let y3 = mod_pos(&(Integer::from(&a * &g) * &dd_minus_c), ring_mod);
    let z3 = mod_pos(&Integer::from(&f * &g), ring_mod);
    (x3, y3, z3)
}

fn build_odd_multiples_batch_gmp(
    p1: (Integer, Integer),
    npts: usize,
    d: &Integer,
    ring_mod: &Integer,
    n_mod: &Integer,
) -> Result<Vec<(Integer, Integer)>, Integer> {
    if npts == 1 {
        return Ok(vec![p1]);
    }
    let one = Integer::from(1);
    let mut proj: Vec<(Integer, Integer, Integer)> = Vec::with_capacity(npts);
    proj.push((p1.0.clone(), p1.1.clone(), one));
    let p2 = proj_ed_dbl_gmp((&proj[0].0, &proj[0].1, &proj[0].2), ring_mod);
    for _ in 1..npts {
        let prev = proj.last().unwrap();
        let nxt = proj_ed_add_gmp((&prev.0, &prev.1, &prev.2), (&p2.0, &p2.1, &p2.2), d, ring_mod);
        proj.push(nxt);
    }

    let mut prefix: Vec<Integer> = Vec::with_capacity(npts);
    let mut acc = Integer::from(1);
    for pt in &proj[1..] {
        let z_n = mod_pos(&pt.2, n_mod);
        if z_n == 0 {
            return Err(n_mod.clone());
        }
        acc = mod_pos(&Integer::from(&acc * &z_n), n_mod);
        prefix.push(acc.clone());
    }
    let mut inv_acc = match invert_mod_n(&acc, n_mod) {
        Ok(inv) => inv,
        Err(g) => {
            if verify_proper_divisor(&g, n_mod) {
                return Err(g);
            }
            for pt in &proj[1..] {
                let gz = gcd_val(&mod_pos(&pt.2, n_mod), n_mod);
                if verify_proper_divisor(&gz, n_mod) {
                    return Err(gz);
                }
            }
            return Err(g);
        }
    };

    let mut out = vec![(Integer::new(), Integer::new()); npts];
    out[0] = p1;
    for j in (1..npts).rev() {
        let z_inv = if j == 1 {
            inv_acc.clone()
        } else {
            mod_pos(&Integer::from(&inv_acc * &prefix[j - 2]), n_mod)
        };
        let z_n = mod_pos(&proj[j].2, n_mod);
        inv_acc = mod_pos(&Integer::from(&inv_acc * &z_n), n_mod);
        let ax = mod_pos(&(mod_pos(&proj[j].0, n_mod) * &z_inv), n_mod);
        let ay = mod_pos(&(mod_pos(&proj[j].1, n_mod) * &z_inv), n_mod);
        out[j] = (mod_pos(&ax, ring_mod), mod_pos(&ay, ring_mod));
    }
    Ok(out)
}

