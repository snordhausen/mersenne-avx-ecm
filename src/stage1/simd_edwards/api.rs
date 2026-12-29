// ================================================================================================
// Public generalized batch entry point
// ================================================================================================

pub struct SimdBatchCurveInput<'a> {
    pub curve: &'a CurveE16,
    pub start_ed: Option<&'a (Integer, Integer)>,
}

#[derive(Clone)]
pub enum SimdCurveOutcome {
    Report(Box<Stage1Report>),
    Fallback(String),
}

/// Runs up to `native_simd_lanes()` independent `E_{16,Mers}` curves simultaneously in native SIMD
/// lanes modulo `M_p = 2^p - 1`, automatically bumping up the smooth DWT ladder on roundoff.
#[allow(clippy::too_many_arguments)]
pub fn run_stage1_edwards_wnaf_simd_batch(
    target: &TargetSpec,
    ring_mod: &Integer,
    inputs: &[SimdBatchCurveInput<'_>],
    plan: &Stage1Plan,
    opt: &Stage1Options<'_>,
    safety_margin: f32,
    larger_fft: i32,
) -> Vec<SimdCurveOutcome> {
    let lanes = native_simd_lanes();
    assert!(!inputs.is_empty() && inputs.len() <= lanes);

    let t0 = Instant::now();
    let count = inputs.len();
    let n_mod = &target.n;
    let base_step = larger_fft.max(0) as usize;
    let Some(init_shape) = select_simd_dwt_shape(target.p, safety_margin, base_step) else {
        return vec![
            SimdCurveOutcome::Fallback(format!(
                "No eligible SIMD DWT length for M{} (safety_margin={safety_margin}, larger_fft={larger_fft})",
                target.p
            ));
            count
        ];
    };

    let w = plan.naf.w;
    let npts = 1_usize << (w - 2);
    let n_ops = plan.naf.ops.len();
    let isa_name = native_simd_name();

    let mut outcomes: Vec<Option<SimdCurveOutcome>> = vec![None; count];
    let mut p1_init: Vec<Option<(Integer, Integer)>> = vec![None; lanes];
    let mut lane_active = vec![false; lanes];

    for (lane, inp) in inputs.iter().enumerate() {
        let (sx0, sy0) = match inp.start_ed {
            Some((x, y)) => (x.clone(), y.clone()),
            None => (inp.curve.ed_x0.clone(), inp.curve.ed_y0.clone()),
        };
        if n_ops == 0 {
            let rx_n = mod_pos(&sx0, ring_mod);
            let ry_n = mod_pos(&sy0, ring_mod);
            let qx_int = mod_pos(&(Integer::from(1) + &ry_n), ring_mod);
            let qz_int = mod_pos(&(Integer::from(1) + ring_mod - &ry_n), ring_mod);
            let mut rep = Stage1Report {
                q: Point {
                    x: qx_int,
                    z: qz_int,
                },
                ed_point: Some((mod_pos(&rx_n, n_mod), mod_pos(&ry_n, n_mod))),
                extra_powers: plan.extra_powers.clone(),
                fft_desc: format!(
                    "CurveBatch-M{}-{}-{}x({})",
                    target.p, init_shape.n, lanes, isa_name
                ),
                fft_len: init_shape.n,
                primes_processed: plan.prime_count,
                last_prime: opt.b1,
                ..Default::default()
            };
            rep.elapsed_sec = t0.elapsed().as_secs_f64();
            outcomes[lane] = Some(SimdCurveOutcome::Report(Box::new(rep)));
            continue;
        }

        p1_init[lane] = Some((mod_pos(&sx0, ring_mod), mod_pos(&sy0, ring_mod)));
        lane_active[lane] = true;
    }

    let first_active = lane_active.iter().position(|&a| a);
    let Some(mut donor) = first_active else {
        return outcomes.into_iter().map(|o| o.unwrap()).collect();
    };

    let build_lane_arrays = |lane_active: &[bool], donor: usize| -> (Vec<(Integer, Integer)>, Vec<Integer>) {
        let donor_p1 = p1_init[donor].as_ref().unwrap();
        let p1_lanes: Vec<(Integer, Integer)> = (0..lanes)
            .map(|l| {
                if lane_active[l] {
                    p1_init[l].as_ref().unwrap().clone()
                } else {
                    donor_p1.clone()
                }
            })
            .collect();
        let d_lanes: Vec<Integer> = (0..lanes)
            .map(|l| {
                if lane_active[l] {
                    inputs[l].curve.ed_d.clone()
                } else {
                    inputs[donor].curve.ed_d.clone()
                }
            })
            .collect();
        (p1_lanes, d_lanes)
    };

    let (mut p1_lanes, mut d_lanes) = build_lane_arrays(&lane_active, donor);

    let level = Level::new();
    let p_usize = target.p as usize;
    let mut used_shape = init_shape;
    let mut final_exec = ExecResult::Roundoff(0, "init", f64::INFINITY);
    let mut final_roundoff = vec![0.0_f64; lanes];
    let mut final_exported = None;

    for retry in 0..4_usize {
        let Some(shape) = select_simd_dwt_shape(target.p, safety_margin, base_step + retry) else {
            break;
        };
        used_shape = shape;
        let (exec_res, roundoff, exported) = dispatch!(level, simd => {
            run_batch_with_simd(
                simd,
                shape,
                p_usize,
                &p1_lanes,
                None,
                &lane_active,
                donor,
                &d_lanes,
                ring_mod,
                plan,
                opt.stop_flag,
            )
        });
        final_exec = exec_res;
        final_roundoff = roundoff;
        final_exported = exported;
        if !matches!(final_exec, ExecResult::Roundoff(..)) {
            break;
        }
    }

    // Rare fallback: a non-unit occurred during SIMD batch inversion (either a Stage-1 setup factor
    // hit or a known-factor clash mod M_p / n). Fall back cleanly to per-lane GMP table setup.
    if matches!(final_exec, ExecResult::SetupNonUnit) {
        let mut lane_pts: Vec<Vec<(Integer, Integer)>> = (0..lanes).map(|_| Vec::new()).collect();
        for lane in 0..count {
            if !lane_active[lane] {
                continue;
            }
            let p1 = p1_init[lane].as_ref().unwrap().clone();
            match build_odd_multiples_batch_gmp(p1, npts, &inputs[lane].curve.ed_d, ring_mod, n_mod) {
                Ok(pts) => {
                    lane_pts[lane] = pts;
                }
                Err(g) => {
                    lane_active[lane] = false;
                    if verify_proper_divisor(&g, n_mod) {
                        let rep = Stage1Report {
                            result: FactorResult {
                                found: true,
                                factor: g,
                                stage: "stage1".to_string(),
                                attribution: "stage1".to_string(),
                                detail: "Stage 1 factor found during SIMD Edwards table setup"
                                    .to_string(),
                                ..Default::default()
                            },
                            extra_powers: plan.extra_powers.clone(),
                            fft_desc: format!(
                                "CurveBatch-M{}-{}-{}x({})",
                                target.p, used_shape.n, lanes, isa_name
                            ),
                            fft_len: used_shape.n,
                            primes_processed: plan.prime_count,
                            last_prime: opt.b1,
                            elapsed_sec: t0.elapsed().as_secs_f64(),
                            ..Default::default()
                        };
                        outcomes[lane] = Some(SimdCurveOutcome::Report(Box::new(rep)));
                    } else {
                        outcomes[lane] = Some(SimdCurveOutcome::Fallback(
                            "non-proper gcd during SIMD Edwards table setup".to_string(),
                        ));
                    }
                }
            }
        }
        let Some(new_donor) = lane_active.iter().position(|&a| a) else {
            return outcomes.into_iter().map(|o| o.unwrap()).collect();
        };
        donor = new_donor;
        let rebuilt = build_lane_arrays(&lane_active, donor);
        p1_lanes = rebuilt.0;
        d_lanes = rebuilt.1;
        for retry in 0..4_usize {
            let Some(shape) = select_simd_dwt_shape(target.p, safety_margin, base_step + retry) else {
                break;
            };
            used_shape = shape;
            let (exec_res, roundoff, exported) = dispatch!(level, simd => {
                run_batch_with_simd(
                    simd,
                    shape,
                    p_usize,
                    &p1_lanes,
                    Some(&lane_pts),
                    &lane_active,
                    donor,
                    &d_lanes,
                    ring_mod,
                    plan,
                    opt.stop_flag,
                )
            });
            final_exec = exec_res;
            final_roundoff = roundoff;
            final_exported = exported;
            if !matches!(final_exec, ExecResult::Roundoff(..)) {
                break;
            }
        }
    }

    let active_count = lane_active.iter().filter(|&&a| a).count().max(1);
    let batch_dt = t0.elapsed().as_secs_f64();
    let per_curve_dt = batch_dt / (active_count as f64);
    let fft_desc = format!(
        "CurveBatch-M{}-{}-{}x({})",
        target.p, used_shape.n, lanes, isa_name
    );

    match final_exec {
        ExecResult::SetupNonUnit => unreachable!("SetupNonUnit handled above"),
        ExecResult::Interrupted => {
            for (l, slot) in outcomes.iter_mut().enumerate() {
                if slot.is_some() {
                    continue;
                }
                let mut rep = Stage1Report {
                    extra_powers: plan.extra_powers.clone(),
                    fft_desc: fft_desc.clone(),
                    fft_len: used_shape.n,
                    primes_processed: plan.prime_count,
                    last_prime: opt.resume_from_prime,
                    elapsed_sec: per_curve_dt,
                    maxerr: final_roundoff[l],
                    ..Default::default()
                };
                rep.result.interrupted = true;
                rep.result.stage = "stage1".to_string();
                rep.result.detail = "Stage 1 interrupted".to_string();
                *slot = Some(SimdCurveOutcome::Report(Box::new(rep)));
            }
        }
        ExecResult::Roundoff(op_i, step, err) => {
            for slot in &mut outcomes {
                if slot.is_none() {
                    *slot = Some(SimdCurveOutcome::Fallback(format!(
                        "{fft_desc} roundoff threshold reached at op {op_i} ({step}, {err:.4}); retrying with wider FFT"
                    )));
                }
            }
        }
        ExecResult::Ok { dbls, madds } => {
            let (xs, ys, zs) = final_exported.expect("exported values present on Ok");
            let ffts_per_curve = dbls * 14 + madds * 13;

            for (l, slot) in outcomes.iter_mut().enumerate() {
                if slot.is_some() {
                    continue;
                }
                let rx_int = &xs[l];
                let ry_int = &ys[l];
                let rz_int = &zs[l];
                let qx_int = mod_pos(&Integer::from(rz_int + ry_int), ring_mod);
                let qz_int = mod_pos(&(Integer::from(rz_int + ring_mod) - ry_int), ring_mod);

                let mut rep = Stage1Report {
                    q: Point {
                        x: qx_int,
                        z: qz_int.clone(),
                    },
                    extra_powers: plan.extra_powers.clone(),
                    fft_desc: fft_desc.clone(),
                    fft_len: used_shape.n,
                    ffts: ffts_per_curve,
                    maxerr: final_roundoff[l],
                    primes_processed: plan.prime_count,
                    last_prime: opt.b1,
                    elapsed_sec: per_curve_dt,
                    ..Default::default()
                };

                let qz_n = mod_pos(&qz_int, n_mod);
                let gz = gcd_val(&qz_n, n_mod);
                if verify_proper_divisor(&gz, n_mod) {
                    rep.result = FactorResult {
                        found: true,
                        factor: gz,
                        stage: "stage1".to_string(),
                        attribution: "stage1".to_string(),
                        detail: format!("Stage 1 SIMD Edwards w-NAF found factor (B1={})", opt.b1),
                        ..Default::default()
                    };
                }

                let rz_n = mod_pos(rz_int, n_mod);
                match invert_mod_n(&rz_n, n_mod) {
                    Ok(inv_rz) => {
                        let ed_x = mod_pos(&(mod_pos(rx_int, n_mod) * &inv_rz), n_mod);
                        let ed_y = mod_pos(&(mod_pos(ry_int, n_mod) * &inv_rz), n_mod);
                        rep.ed_point = Some((ed_x, ed_y));
                    }
                    Err(grz) => {
                        if !rep.result.found && verify_proper_divisor(&grz, n_mod) {
                            rep.result = FactorResult {
                                found: true,
                                factor: grz,
                                stage: "stage1".to_string(),
                                attribution: "stage1".to_string(),
                                detail: format!(
                                    "Stage 1 SIMD Edwards w-NAF Z normalization found factor (B1={})",
                                    opt.b1
                                ),
                                ..Default::default()
                            };
                        }
                    }
                }
                *slot = Some(SimdCurveOutcome::Report(Box::new(rep)));
            }
        }
    }

    outcomes.into_iter().map(|o| o.unwrap()).collect()
}

