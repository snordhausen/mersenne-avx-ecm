// ================================================================================================
// Portable SIMD Butterflies & Zero-Spill FFT Kernels (single source for AVX-512/AVX2/NEON/SSE/WASM)
// ================================================================================================

const C1_16: f64 = 0.9238795325112867; // cos(pi/8)
const S1_16: f64 = 0.3826834323650898; // sin(pi/8)
const SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const SQRT3_2: f64 = 0.8660254037844386; // sqrt(3)/2

// Radix-5 Winograd constants:
const R5_C1: f64 = -0.25;
const R5_C2: f64 = 0.5590169943749475; // sqrt(5)/4
const R5_S1: f64 = 0.9510565162951535; // sin(2pi/5)
const R5_S2: f64 = 0.5877852522924731; // sin(4pi/5)

#[inline(always)]
fn real_product<S: Simd>(x: ComplexV<S>, y: ComplexV<S>, four: S::f64s) -> ComplexV<S> {
    ComplexV {
        re: x.re.mul_add(y.re, x.im * y.im) * four,
        im: x.re.mul_add(y.im, x.im * y.re) * four,
    }
}

#[inline(always)]
fn emit_folded<S: Simd>(f: ComplexV<S>, h: ComplexV<S>) -> (ComplexV<S>, ComplexV<S>) {
    (
        f.add(h),
        ComplexV {
            re: f.re - h.re,
            im: h.im - f.im,
        },
    )
}

#[inline(always)]
fn radix3<S: Simd, const INVERSE: bool>(
    x0: ComplexV<S>,
    x1: ComplexV<S>,
    x2: ComplexV<S>,
    neg_half: S::f64s,
    s3_2: S::f64s,
) -> [ComplexV<S>; 3] {
    let sum = x1.add(x2);
    let diff = x1.sub(x2).scale(s3_2);
    let mid = ComplexV::<S> {
        re: sum.re.mul_add(neg_half, x0.re),
        im: sum.im.mul_add(neg_half, x0.im),
    };
    let y0 = x0.add(sum);
    let (y1, y2) = if INVERSE {
        (
            ComplexV {
                re: mid.re - diff.im,
                im: mid.im + diff.re,
            },
            ComplexV {
                re: mid.re + diff.im,
                im: mid.im - diff.re,
            },
        )
    } else {
        (
            ComplexV {
                re: mid.re + diff.im,
                im: mid.im - diff.re,
            },
            ComplexV {
                re: mid.re - diff.im,
                im: mid.im + diff.re,
            },
        )
    };
    [y0, y1, y2]
}

#[inline(always)]
fn radix4<S: Simd, const INVERSE: bool>(
    x0: ComplexV<S>,
    x1: ComplexV<S>,
    x2: ComplexV<S>,
    x3: ComplexV<S>,
) -> [ComplexV<S>; 4] {
    let e_sum = x0.add(x2);
    let e_diff = x0.sub(x2);
    let o_sum = x1.add(x3);
    let o_diff = x1.sub(x3);
    let y0 = e_sum.add(o_sum);
    let y2 = e_sum.sub(o_sum);
    let (y1, y3) = if INVERSE {
        (
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
        )
    } else {
        (
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
        )
    };
    [y0, y1, y2, y3]
}

#[inline(always)]
fn radix4_neg3<S: Simd, const INVERSE: bool>(
    x0: ComplexV<S>,
    x1: ComplexV<S>,
    x2: ComplexV<S>,
    neg_x3: ComplexV<S>,
) -> [ComplexV<S>; 4] {
    let e_sum = x0.add(x2);
    let e_diff = x0.sub(x2);
    let o_sum = x1.sub(neg_x3);
    let o_diff = x1.add(neg_x3);
    let y0 = e_sum.add(o_sum);
    let y2 = e_sum.sub(o_sum);
    let (y1, y3) = if INVERSE {
        (
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
        )
    } else {
        (
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
        )
    };
    [y0, y1, y2, y3]
}

#[inline(always)]
fn radix5<S: Simd, const INVERSE: bool>(simd: S, x: [ComplexV<S>; 5]) -> [ComplexV<S>; 5] {
    let t1 = x[1].add(x[4]);
    let t2 = x[2].add(x[3]);
    let t3 = x[1].sub(x[4]);
    let t4 = x[2].sub(x[3]);
    let t5 = t1.add(t2);
    let y0 = x[0].add(t5);

    let c1 = S::f64s::splat(simd, R5_C1);
    let c2 = S::f64s::splat(simd, R5_C2);
    let s1 = S::f64s::splat(simd, R5_S1);
    let s2 = S::f64s::splat(simd, R5_S2);

    let m1 = ComplexV::<S> {
        re: t5.re.mul_add(c1, x[0].re),
        im: t5.im.mul_add(c1, x[0].im),
    };
    let m2 = t1.sub(t2).scale(c2);
    let r1 = m1.add(m2);
    let r2 = m1.sub(m2);

    let u1 = ComplexV::<S> {
        re: t3.re.mul_add(s1, t4.re * s2),
        im: t3.im.mul_add(s1, t4.im * s2),
    };
    let u2 = ComplexV::<S> {
        re: t3.re.mul_sub(s2, t4.re * s1),
        im: t3.im.mul_sub(s2, t4.im * s1),
    };

    let (y1, y4, y2, y3) = if INVERSE {
        (
            ComplexV {
                re: r1.re - u1.im,
                im: r1.im + u1.re,
            },
            ComplexV {
                re: r1.re + u1.im,
                im: r1.im - u1.re,
            },
            ComplexV {
                re: r2.re - u2.im,
                im: r2.im + u2.re,
            },
            ComplexV {
                re: r2.re + u2.im,
                im: r2.im - u2.re,
            },
        )
    } else {
        (
            ComplexV {
                re: r1.re + u1.im,
                im: r1.im - u1.re,
            },
            ComplexV {
                re: r1.re - u1.im,
                im: r1.im + u1.re,
            },
            ComplexV {
                re: r2.re + u2.im,
                im: r2.im - u2.re,
            },
            ComplexV {
                re: r2.re - u2.im,
                im: r2.im + u2.re,
            },
        )
    };
    [y0, y1, y2, y3, y4]
}

#[inline(always)]
fn rot1<S: Simd, const INVERSE: bool>(
    v: ComplexV<S>,
    c1: S::f64s,
    s1: S::f64s,
) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: v.re.mul_sub(c1, v.im * s1),
            im: v.im.mul_add(c1, v.re * s1),
        }
    } else {
        ComplexV {
            re: v.re.mul_add(c1, v.im * s1),
            im: v.im.mul_sub(c1, v.re * s1),
        }
    }
}

#[inline(always)]
fn rot2<S: Simd, const INVERSE: bool>(v: ComplexV<S>, s2: S::f64s) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: (v.re - v.im) * s2,
            im: (v.re + v.im) * s2,
        }
    } else {
        ComplexV {
            re: (v.re + v.im) * s2,
            im: (v.im - v.re) * s2,
        }
    }
}

#[inline(always)]
fn rot3<S: Simd, const INVERSE: bool>(
    v: ComplexV<S>,
    c1: S::f64s,
    s1: S::f64s,
) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: v.re.mul_sub(s1, v.im * c1),
            im: v.im.mul_add(s1, v.re * c1),
        }
    } else {
        ComplexV {
            re: v.re.mul_add(s1, v.im * c1),
            im: v.im.mul_sub(s1, v.re * c1),
        }
    }
}

#[inline(always)]
fn rot6<S: Simd, const INVERSE: bool>(
    v: ComplexV<S>,
    s2: S::f64s,
    neg_s2: S::f64s,
) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: (v.re + v.im) * neg_s2,
            im: (v.re - v.im) * s2,
        }
    } else {
        ComplexV {
            re: (v.re - v.im) * neg_s2,
            im: (v.re + v.im) * neg_s2,
        }
    }
}

#[inline(always)]
fn fft4<S: Simd, const INVERSE: bool>(row: &mut [ComplexV<S>]) {
    unsafe {
        let [y0, y1, y2, y3] = radix4::<S, INVERSE>(
            *row.get_unchecked(0),
            *row.get_unchecked(1),
            *row.get_unchecked(2),
            *row.get_unchecked(3),
        );
        *row.get_unchecked_mut(0) = y0;
        *row.get_unchecked_mut(1) = y1;
        *row.get_unchecked_mut(2) = y2;
        *row.get_unchecked_mut(3) = y3;
    }
}

#[inline(always)]
fn fft8<S: Simd, const INVERSE: bool>(simd: S, row: &mut [ComplexV<S>]) {
    let s2 = S::f64s::splat(simd, SQRT1_2);
    let neg_s2 = S::f64s::splat(simd, -SQRT1_2);
    unsafe {
        let e = radix4::<S, INVERSE>(
            *row.get_unchecked(0),
            *row.get_unchecked(2),
            *row.get_unchecked(4),
            *row.get_unchecked(6),
        );
        let o = radix4::<S, INVERSE>(
            *row.get_unchecked(1),
            *row.get_unchecked(3),
            *row.get_unchecked(5),
            *row.get_unchecked(7),
        );
        let o1 = rot2::<S, INVERSE>(o[1], s2);
        let o3 = rot6::<S, INVERSE>(o[3], s2, neg_s2);
        *row.get_unchecked_mut(0) = e[0].add(o[0]);
        *row.get_unchecked_mut(4) = e[0].sub(o[0]);
        *row.get_unchecked_mut(1) = e[1].add(o1);
        *row.get_unchecked_mut(5) = e[1].sub(o1);
        if INVERSE {
            *row.get_unchecked_mut(2) = ComplexV {
                re: e[2].re - o[2].im,
                im: e[2].im + o[2].re,
            };
            *row.get_unchecked_mut(6) = ComplexV {
                re: e[2].re + o[2].im,
                im: e[2].im - o[2].re,
            };
        } else {
            *row.get_unchecked_mut(2) = ComplexV {
                re: e[2].re + o[2].im,
                im: e[2].im - o[2].re,
            };
            *row.get_unchecked_mut(6) = ComplexV {
                re: e[2].re - o[2].im,
                im: e[2].im + o[2].re,
            };
        }
        *row.get_unchecked_mut(3) = e[3].add(o3);
        *row.get_unchecked_mut(7) = e[3].sub(o3);
    }
}

#[repr(C, align(64))]
struct ForceAlign64(u8);

/// Two-pass natural-order length-16 complex FFT with guaranteed 64-byte stack alignment
/// (`vmovapd`, zero `vmovupd` cache-line splits regardless of caller `%rsp`), while still
/// allowing LLVM to keep hot Pass-1 outputs in SIMD registers across Pass 2.
#[inline(never)]
#[simd]
fn fft16<S: Simd, const INVERSE: bool>(simd: S, row: &mut [ComplexV<S>; 16]) {
    // 1-byte 64B-aligned stack anchor forces LLVM to emit `and $-64, %rsp` in the prologue,
    // guaranteeing every register-allocator spill in this function is 32B/64B-aligned (zero
    // Zen 3 STLF / cache-line-split penalties) without forcing `tmp` out of SSA registers.
    let align_anchor = ForceAlign64(0);
    std::hint::black_box(&align_anchor);
    let mut tmp = [ComplexV::zero(simd); 16];

    unsafe {
        for j in 0..4 {
            let [y0, y1, y2, y3] = radix4::<S, INVERSE>(
                *row.get_unchecked(j),
                *row.get_unchecked(j + 4),
                *row.get_unchecked(j + 8),
                *row.get_unchecked(j + 12),
            );
            *tmp.get_unchecked_mut(j) = y0;
            *tmp.get_unchecked_mut(4 + j) = y1;
            *tmp.get_unchecked_mut(8 + j) = y2;
            *tmp.get_unchecked_mut(12 + j) = y3;
        }

        let c1 = S::f64s::splat(simd, C1_16);
        let s1 = S::f64s::splat(simd, S1_16);
        let s2 = S::f64s::splat(simd, SQRT1_2);
        let neg_s2 = S::f64s::splat(simd, -SQRT1_2);

        {
            let [y0, y1, y2, y3] = radix4::<S, INVERSE>(
                *tmp.get_unchecked(0),
                *tmp.get_unchecked(1),
                *tmp.get_unchecked(2),
                *tmp.get_unchecked(3),
            );
            *row.get_unchecked_mut(0) = y0;
            *row.get_unchecked_mut(4) = y1;
            *row.get_unchecked_mut(8) = y2;
            *row.get_unchecked_mut(12) = y3;
        }

        {
            let a = *tmp.get_unchecked(4);
            let b = rot1::<S, INVERSE>(*tmp.get_unchecked(5), c1, s1);
            let c = rot2::<S, INVERSE>(*tmp.get_unchecked(6), s2);
            let d = rot3::<S, INVERSE>(*tmp.get_unchecked(7), c1, s1);
            let [y0, y1, y2, y3] = radix4::<S, INVERSE>(a, b, c, d);
            *row.get_unchecked_mut(1) = y0;
            *row.get_unchecked_mut(5) = y1;
            *row.get_unchecked_mut(9) = y2;
            *row.get_unchecked_mut(13) = y3;
        }

        {
            let a = *tmp.get_unchecked(8);
            let b = rot2::<S, INVERSE>(*tmp.get_unchecked(9), s2);
            let c_raw = *tmp.get_unchecked(10);
            let d = rot6::<S, INVERSE>(*tmp.get_unchecked(11), s2, neg_s2);
            let (e_sum, e_diff): (ComplexV<S>, ComplexV<S>) = if INVERSE {
                (
                    ComplexV {
                        re: a.re - c_raw.im,
                        im: a.im + c_raw.re,
                    },
                    ComplexV {
                        re: a.re + c_raw.im,
                        im: a.im - c_raw.re,
                    },
                )
            } else {
                (
                    ComplexV {
                        re: a.re + c_raw.im,
                        im: a.im - c_raw.re,
                    },
                    ComplexV {
                        re: a.re - c_raw.im,
                        im: a.im + c_raw.re,
                    },
                )
            };
            let o_sum = b.add(d);
            let o_diff = b.sub(d);
            let y0 = e_sum.add(o_sum);
            let y2 = e_sum.sub(o_sum);
            let (y1, y3) = if INVERSE {
                (
                    ComplexV {
                        re: e_diff.re - o_diff.im,
                        im: e_diff.im + o_diff.re,
                    },
                    ComplexV {
                        re: e_diff.re + o_diff.im,
                        im: e_diff.im - o_diff.re,
                    },
                )
            } else {
                (
                    ComplexV {
                        re: e_diff.re + o_diff.im,
                        im: e_diff.im - o_diff.re,
                    },
                    ComplexV {
                        re: e_diff.re - o_diff.im,
                        im: e_diff.im + o_diff.re,
                    },
                )
            };
            *row.get_unchecked_mut(2) = y0;
            *row.get_unchecked_mut(6) = y1;
            *row.get_unchecked_mut(10) = y2;
            *row.get_unchecked_mut(14) = y3;
        }

        {
            let a = *tmp.get_unchecked(12);
            let b = rot3::<S, INVERSE>(*tmp.get_unchecked(13), c1, s1);
            let c = rot6::<S, INVERSE>(*tmp.get_unchecked(14), s2, neg_s2);
            let d = rot1::<S, INVERSE>(*tmp.get_unchecked(15), c1, s1);
            let [y0, y1, y2, y3] = radix4_neg3::<S, INVERSE>(a, b, c, d);
            *row.get_unchecked_mut(3) = y0;
            *row.get_unchecked_mut(7) = y1;
            *row.get_unchecked_mut(11) = y2;
            *row.get_unchecked_mut(15) = y3;
        }
    }
}

/// Zero-spill radix-4 + 4x `fft8` length-32 complex FFT (no `fft16` calls or stack spills).
#[inline(never)]
#[simd]
fn fft32<S: Simd, const INVERSE: bool>(
    simd: S,
    row: &mut [ComplexV<S>],
    tw32: &[[(f64, f64); 3]; 8],
) {
    debug_assert_eq!(row.len(), 32);
    unsafe {
        if INVERSE {
            fft8::<S, true>(simd, row.get_unchecked_mut(0..8));
            fft8::<S, true>(simd, row.get_unchecked_mut(8..16));
            fft8::<S, true>(simd, row.get_unchecked_mut(16..24));
            fft8::<S, true>(simd, row.get_unchecked_mut(24..32));
            // j = 0: twiddles are all (1, 0)
            {
                let [y0, y1, y2, y3] = radix4::<S, true>(
                    *row.get_unchecked(0),
                    *row.get_unchecked(8),
                    *row.get_unchecked(16),
                    *row.get_unchecked(24),
                );
                *row.get_unchecked_mut(0) = y0;
                *row.get_unchecked_mut(8) = y1;
                *row.get_unchecked_mut(16) = y2;
                *row.get_unchecked_mut(24) = y3;
            }
            for j in 1..8 {
                let tw = *tw32.get_unchecked(j);
                let a0 = *row.get_unchecked(j);
                let a1 = row.get_unchecked(j + 8).mul_tw::<true>(simd, tw[0]);
                let a2 = row.get_unchecked(j + 16).mul_tw::<true>(simd, tw[1]);
                let a3 = row.get_unchecked(j + 24).mul_tw::<true>(simd, tw[2]);
                let [y0, y1, y2, y3] = radix4::<S, true>(a0, a1, a2, a3);
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + 8) = y1;
                *row.get_unchecked_mut(j + 16) = y2;
                *row.get_unchecked_mut(j + 24) = y3;
            }
        } else {
            // j = 0: twiddles are all (1, 0)
            {
                let [y0, y1, y2, y3] = radix4::<S, false>(
                    *row.get_unchecked(0),
                    *row.get_unchecked(8),
                    *row.get_unchecked(16),
                    *row.get_unchecked(24),
                );
                *row.get_unchecked_mut(0) = y0;
                *row.get_unchecked_mut(8) = y1;
                *row.get_unchecked_mut(16) = y2;
                *row.get_unchecked_mut(24) = y3;
            }
            for j in 1..8 {
                let tw = *tw32.get_unchecked(j);
                let [y0, y1, y2, y3] = radix4::<S, false>(
                    *row.get_unchecked(j),
                    *row.get_unchecked(j + 8),
                    *row.get_unchecked(j + 16),
                    *row.get_unchecked(j + 24),
                );
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + 8) = y1.mul_tw::<false>(simd, tw[0]);
                *row.get_unchecked_mut(j + 16) = y2.mul_tw::<false>(simd, tw[1]);
                *row.get_unchecked_mut(j + 24) = y3.mul_tw::<false>(simd, tw[2]);
            }
            fft8::<S, false>(simd, row.get_unchecked_mut(0..8));
            fft8::<S, false>(simd, row.get_unchecked_mut(8..16));
            fft8::<S, false>(simd, row.get_unchecked_mut(16..24));
            fft8::<S, false>(simd, row.get_unchecked_mut(24..32));
        }
    }
}

#[inline(always)]
fn radix4_stage_inline<S: Simd, const INVERSE: bool>(
    simd: S,
    row: &mut [ComplexV<S>],
    stage_tw: &[[(f64, f64); 3]],
) {
    let q = stage_tw.len();
    debug_assert_eq!(row.len(), 4 * q);
    unsafe {
        if INVERSE {
            for j in 0..q {
                let tw = *stage_tw.get_unchecked(j);
                let a0 = *row.get_unchecked(j);
                let a1 = row.get_unchecked(j + q).mul_tw::<true>(simd, tw[0]);
                let a2 = row.get_unchecked(j + 2 * q).mul_tw::<true>(simd, tw[1]);
                let a3 = row.get_unchecked(j + 3 * q).mul_tw::<true>(simd, tw[2]);
                let [y0, y1, y2, y3] = radix4::<S, true>(a0, a1, a2, a3);
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + q) = y1;
                *row.get_unchecked_mut(j + 2 * q) = y2;
                *row.get_unchecked_mut(j + 3 * q) = y3;
            }
        } else {
            for j in 0..q {
                let tw = *stage_tw.get_unchecked(j);
                let [y0, y1, y2, y3] = radix4::<S, false>(
                    *row.get_unchecked(j),
                    *row.get_unchecked(j + q),
                    *row.get_unchecked(j + 2 * q),
                    *row.get_unchecked(j + 3 * q),
                );
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + q) = y1.mul_tw::<false>(simd, tw[0]);
                *row.get_unchecked_mut(j + 2 * q) = y2.mul_tw::<false>(simd, tw[1]);
                *row.get_unchecked_mut(j + 3 * q) = y3.mul_tw::<false>(simd, tw[2]);
            }
        }
    }
}

#[inline(never)]
#[simd]
fn fft_pow2_rec<S: Simd, const INVERSE: bool>(
    simd: S,
    row: &mut [ComplexV<S>],
    stage_idx: usize,
    plan: &DwtPlan<S>,
) {
    let len = row.len();
    match len {
        4 => fft4::<S, INVERSE>(row),
        8 => fft8::<S, INVERSE>(simd, row),
        16 => {
            let row16 = unsafe { &mut *(row.as_mut_ptr() as *mut [ComplexV<S>; 16]) };
            fft16::<S, INVERSE>(simd, row16);
        }
        32 => fft32::<S, INVERSE>(simd, row, &plan.tw_r4_32),
        64 => {
            let tw = &plan.tw_r4_stages[stage_idx];
            if !INVERSE {
                radix4_stage_inline::<S, false>(simd, row, tw);
            }
            for sub in row.as_chunks_mut::<16>().0 {
                fft16::<S, INVERSE>(simd, sub);
            }
            if INVERSE {
                radix4_stage_inline::<S, true>(simd, row, tw);
            }
        }
        128 => {
            let tw = &plan.tw_r4_stages[stage_idx];
            if !INVERSE {
                radix4_stage_inline::<S, false>(simd, row, tw);
            }
            for sub in row.as_chunks_mut::<32>().0 {
                fft32::<S, INVERSE>(simd, sub, &plan.tw_r4_32);
            }
            if INVERSE {
                radix4_stage_inline::<S, true>(simd, row, tw);
            }
        }
        _ => {
            let q = len >> 2;
            let tw = &plan.tw_r4_stages[stage_idx];
            if !INVERSE {
                radix4_stage_inline::<S, false>(simd, row, tw);
            }
            for sub in row.chunks_exact_mut(q) {
                fft_pow2_rec::<S, INVERSE>(simd, sub, stage_idx + 1, plan);
            }
            if INVERSE {
                radix4_stage_inline::<S, true>(simd, row, tw);
            }
        }
    }
}

// ================================================================================================
// Inline Good-Thomas PFA odd-radix passes (specialized over ODD_M in {1, 3, 5})
// ================================================================================================

#[inline(always)]
fn weighted_radix4_forward<S: Simd>(
    simd: S,
    input: &[ComplexV<S>],
    weights: &[(f64, f64)],
    stage_tw: &[[(f64, f64); 3]],
    spectrum: &mut [ComplexV<S>],
) {
    let q = stage_tw.len();
    debug_assert_eq!(spectrum.len(), 4 * q);
    unsafe {
        for j in 0..q {
            let tw = *stage_tw.get_unchecked(j);
            let d0 = *input.get_unchecked(j);
            let w0 = *weights.get_unchecked(j);
            let x0 = ComplexV {
                re: d0.re * S::f64s::splat(simd, w0.0),
                im: d0.im * S::f64s::splat(simd, w0.1),
            };
            let d1 = *input.get_unchecked(j + q);
            let w1 = *weights.get_unchecked(j + q);
            let x1 = ComplexV {
                re: d1.re * S::f64s::splat(simd, w1.0),
                im: d1.im * S::f64s::splat(simd, w1.1),
            };
            let d2 = *input.get_unchecked(j + 2 * q);
            let w2 = *weights.get_unchecked(j + 2 * q);
            let x2 = ComplexV {
                re: d2.re * S::f64s::splat(simd, w2.0),
                im: d2.im * S::f64s::splat(simd, w2.1),
            };
            let d3 = *input.get_unchecked(j + 3 * q);
            let w3 = *weights.get_unchecked(j + 3 * q);
            let x3 = ComplexV {
                re: d3.re * S::f64s::splat(simd, w3.0),
                im: d3.im * S::f64s::splat(simd, w3.1),
            };
            let [y0, y1, y2, y3] = radix4::<S, false>(x0, x1, x2, x3);
            *spectrum.get_unchecked_mut(j) = y0;
            *spectrum.get_unchecked_mut(j + q) = y1.mul_tw::<false>(simd, tw[0]);
            *spectrum.get_unchecked_mut(j + 2 * q) = y2.mul_tw::<false>(simd, tw[1]);
            *spectrum.get_unchecked_mut(j + 3 * q) = y3.mul_tw::<false>(simd, tw[2]);
        }
    }
}

#[inline(always)]
unsafe fn forward_inline<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    in_ptr: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
) {
    let pow2_m = plan.shape.pow2_m;
    unsafe {
        if ODD_M == 1 {
            let input = std::slice::from_raw_parts(in_ptr, pow2_m);
            let spectrum = std::slice::from_raw_parts_mut(sp, pow2_m);
            match pow2_m {
                4 => {
                    let mut x = [ComplexV::zero(simd); 4];
                    for (i, slot) in x.iter_mut().enumerate() {
                        let d = *input.get_unchecked(i);
                        let w = *plan.weights_col.get_unchecked(i);
                        *slot = ComplexV {
                            re: d.re * S::f64s::splat(simd, w.0),
                            im: d.im * S::f64s::splat(simd, w.1),
                        };
                    }
                    let [y0, y1, y2, y3] = radix4::<S, false>(x[0], x[1], x[2], x[3]);
                    *spectrum.get_unchecked_mut(0) = y0;
                    *spectrum.get_unchecked_mut(1) = y1;
                    *spectrum.get_unchecked_mut(2) = y2;
                    *spectrum.get_unchecked_mut(3) = y3;
                }
                8 => {
                    for i in 0..8 {
                        let d = *input.get_unchecked(i);
                        let w = *plan.weights_col.get_unchecked(i);
                        *spectrum.get_unchecked_mut(i) = ComplexV {
                            re: d.re * S::f64s::splat(simd, w.0),
                            im: d.im * S::f64s::splat(simd, w.1),
                        };
                    }
                    fft8::<S, false>(simd, spectrum);
                }
                16 => {
                    for i in 0..16 {
                        let d = *input.get_unchecked(i);
                        let w = *plan.weights_col.get_unchecked(i);
                        *spectrum.get_unchecked_mut(i) = ComplexV {
                            re: d.re * S::f64s::splat(simd, w.0),
                            im: d.im * S::f64s::splat(simd, w.1),
                        };
                    }
                    let s16 = &mut *(sp as *mut [ComplexV<S>; 16]);
                    fft16::<S, false>(simd, s16);
                }
                32 => {
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        &plan.tw_r4_32,
                        spectrum,
                    );
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(0..8));
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(8..16));
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(16..24));
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(24..32));
                }
                64 => {
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        plan.tw_r4_stages.get_unchecked(0),
                        spectrum,
                    );
                    fft16::<S, false>(simd, &mut *(sp as *mut [ComplexV<S>; 16]));
                    fft16::<S, false>(simd, &mut *(sp.add(16) as *mut [ComplexV<S>; 16]));
                    fft16::<S, false>(simd, &mut *(sp.add(32) as *mut [ComplexV<S>; 16]));
                    fft16::<S, false>(simd, &mut *(sp.add(48) as *mut [ComplexV<S>; 16]));
                }
                128 => {
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        plan.tw_r4_stages.get_unchecked(0),
                        spectrum,
                    );
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(0..32), &plan.tw_r4_32);
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(32..64), &plan.tw_r4_32);
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(64..96), &plan.tw_r4_32);
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(96..128), &plan.tw_r4_32);
                }
                _ => {
                    let q = pow2_m >> 2;
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        plan.tw_r4_stages.get_unchecked(0),
                        spectrum,
                    );
                    fft_pow2_rec::<S, false>(simd, spectrum.get_unchecked_mut(0..q), 1, plan);
                    fft_pow2_rec::<S, false>(simd, spectrum.get_unchecked_mut(q..2 * q), 1, plan);
                    fft_pow2_rec::<S, false>(
                        simd,
                        spectrum.get_unchecked_mut(2 * q..3 * q),
                        1,
                        plan,
                    );
                    fft_pow2_rec::<S, false>(
                        simd,
                        spectrum.get_unchecked_mut(3 * q..4 * q),
                        1,
                        plan,
                    );
                }
            }
            return;
        } else if ODD_M == 3 {
            let neg_half = S::f64s::splat(simd, -0.5);
            let s3_2 = S::f64s::splat(simd, SQRT3_2);
            let r0 = sp;
            let r1 = r0.add(pow2_m);
            let r2 = r1.add(pow2_m);
            let taps = plan.col_taps3.as_ptr();
            for col in 0..pow2_m {
                let tap = &*taps.add(col);
                let d0 = load_off(in_ptr, tap.offs[0] as usize);
                let d1 = load_off(in_ptr, tap.offs[1] as usize);
                let d2 = load_off(in_ptr, tap.offs[2] as usize);
                let x0 = ComplexV {
                    re: d0.re * S::f64s::splat(simd, tap.w[0].0),
                    im: d0.im * S::f64s::splat(simd, tap.w[0].1),
                };
                let x1 = ComplexV {
                    re: d1.re * S::f64s::splat(simd, tap.w[1].0),
                    im: d1.im * S::f64s::splat(simd, tap.w[1].1),
                };
                let x2 = ComplexV {
                    re: d2.re * S::f64s::splat(simd, tap.w[2].0),
                    im: d2.im * S::f64s::splat(simd, tap.w[2].1),
                };
                let [y0, y1, y2] = radix3::<S, false>(x0, x1, x2, neg_half, s3_2);
                *r0.add(col) = y0;
                *r1.add(col) = y1;
                *r2.add(col) = y2;
            }
        } else if ODD_M == 5 {
            let taps = plan.col_taps5.as_ptr();
            let r0 = sp;
            let r1 = r0.add(pow2_m);
            let r2 = r1.add(pow2_m);
            let r3 = r2.add(pow2_m);
            let r4 = r3.add(pow2_m);
            for col in 0..pow2_m {
                let tap = &*taps.add(col);
                let x: [ComplexV<S>; 5] = std::array::from_fn(|r| {
                    let d = load_off(in_ptr, tap.offs[r] as usize);
                    let w = tap.w[r];
                    ComplexV {
                        re: d.re * S::f64s::splat(simd, w.0),
                        im: d.im * S::f64s::splat(simd, w.1),
                    }
                });
                let y = radix5::<S, false>(simd, x);
                *r0.add(col) = y[0];
                *r1.add(col) = y[1];
                *r2.add(col) = y[2];
                *r3.add(col) = y[3];
                *r4.add(col) = y[4];
            }
        } else {
            unreachable!("unsupported ODD_M={ODD_M}");
        }

        if pow2_m == 16 {
            for r in 0..ODD_M {
                fft16::<S, false>(simd, &mut *(sp.add(r * 16) as *mut [ComplexV<S>; 16]));
            }
        } else if pow2_m == 32 {
            for r in 0..ODD_M {
                let row = std::slice::from_raw_parts_mut(sp.add(r * 32), 32);
                fft32::<S, false>(simd, row, &plan.tw_r4_32);
            }
        } else {
            for r in 0..ODD_M {
                let row = std::slice::from_raw_parts_mut(sp.add(r * pow2_m), pow2_m);
                fft_pow2_rec::<S, false>(simd, row, 0, plan);
            }
        }
    }
}

#[inline(never)]
#[simd]
unsafe fn forward<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    input: *const ComplexV<S>,
    spectrum: *mut ComplexV<S>,
) {
    unsafe { forward_inline::<S, ODD_M>(simd, plan, input, spectrum) };
}

/// Forward FFT + fold into flat spectrum slice `prepared` (`[dc, mid, s0, d0, s1, d1, ...]`).
