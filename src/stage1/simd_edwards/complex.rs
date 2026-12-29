const CACHE_LINE_ALIGN: usize = 64;

struct AlignedBuf<T: Copy> {
    data: NonNull<T>,
    layout: Layout,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for AlignedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    fn new_filled(len: usize, val: T) -> Self {
        let elem_size = std::mem::size_of::<T>();
        let align = CACHE_LINE_ALIGN.max(std::mem::align_of::<T>());
        if len == 0 || elem_size == 0 {
            return Self {
                data: NonNull::dangling(),
                layout: Layout::from_size_align(0, align).unwrap(),
                len,
            };
        }
        let total_bytes = len.checked_mul(elem_size).expect("AlignedBuf size overflow");
        let layout = Layout::from_size_align(total_bytes, align).expect("AlignedBuf layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        let Some(raw) = NonNull::new(ptr) else {
            handle_alloc_error(layout);
        };
        let data = raw.cast::<T>();
        for i in 0..len {
            unsafe {
                data.as_ptr().add(i).write(val);
            }
        }
        Self { data, layout, len }
    }
}

impl<T: Copy> Deref for AlignedBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for AlignedBuf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            unsafe {
                dealloc(self.data.as_ptr() as *mut u8, self.layout);
            }
        }
    }
}

// ================================================================================================
// Portable complex vector arithmetic and flat arena layouts generic over `<S: Simd>`
// ================================================================================================

/// Complex SIMD register holding `S::f64s::LEN` independent curves in split real/imaginary layout.
/// 32-byte alignment adds ZERO padding on NEON/SSE (32B), AVX2 (64B), and AVX-512 (128B) while
/// guaranteeing aligned stack spills (`vmovapd`) with zero 64-byte cache-line splits in `fft16`.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct ComplexV<S: Simd> {
    re: S::f64s,
    im: S::f64s,
}

#[inline(always)]
unsafe fn load_off<S: Simd>(base: *const ComplexV<S>, byte_off: usize) -> ComplexV<S> {
    unsafe { *((base as *const u8).add(byte_off) as *const ComplexV<S>) }
}

#[inline(always)]
unsafe fn store_off<S: Simd>(base: *mut ComplexV<S>, byte_off: usize, val: ComplexV<S>) {
    unsafe {
        *((base as *mut u8).add(byte_off) as *mut ComplexV<S>) = val;
    }
}

#[inline(always)]
unsafe fn load_f64s_off<S: Simd>(base: *const S::f64s, byte_off: usize) -> S::f64s {
    unsafe { *((base as *const u8).add(byte_off) as *const S::f64s) }
}

impl<S: Simd> ComplexV<S> {
    #[inline(always)]
    fn zero(simd: S) -> Self {
        let z = S::f64s::splat(simd, 0.0);
        Self { re: z, im: z }
    }

    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }

    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }

    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let ii = self.im * b.im;
        let ir = self.im * b.re;
        Self {
            re: self.re.mul_sub(b.re, ii),
            im: self.re.mul_add(b.im, ir),
        }
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        let r = self.re.mul_add(b.re, c.re);
        let i = self.re.mul_add(b.im, c.im);
        Self {
            re: (-self.im).mul_add(b.im, r),
            im: self.im.mul_add(b.re, i),
        }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        let r = (-self.re).mul_add(b.re, c.re);
        let i = (-self.re).mul_add(b.im, c.im);
        Self {
            re: self.im.mul_add(b.im, r),
            im: (-self.im).mul_add(b.re, i),
        }
    }

    #[inline(always)]
    fn square(self) -> Self {
        Self {
            re: self.re.mul_sub(self.re, self.im * self.im),
            im: (self.re + self.re) * self.im,
        }
    }

    #[inline(always)]
    fn scale(self, s: S::f64s) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline(always)]
    fn mul_tw<const INVERSE: bool>(self, simd: S, tw: (f64, f64)) -> Self {
        let wr = S::f64s::splat(simd, tw.0);
        let wi = S::f64s::splat(simd, tw.1);
        if INVERSE {
            Self {
                re: self.re.mul_add(wr, self.im * wi),
                im: self.im.mul_sub(wr, self.re * wi),
            }
        } else {
            Self {
                re: self.re.mul_sub(wr, self.im * wi),
                im: self.re.mul_add(wi, self.im * wr),
            }
        }
    }

    #[inline(always)]
    fn fmadd_scalar(self, simd: S, tw_re: f64, tw_im: f64, c: Self) -> Self {
        let wr = S::f64s::splat(simd, tw_re);
        let wi = S::f64s::splat(simd, tw_im);
        let r = self.re.mul_add(wr, c.re);
        let i = self.re.mul_add(wi, c.im);
        Self {
            re: (-self.im).mul_add(wi, r),
            im: self.im.mul_add(wr, i),
        }
    }
}

/// Single-cache-line (64B, power-of-2) PFA radix-3 column tap: 3 byte offsets + 6 DWT weights.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ColTap3 {
    offs: [u32; 3],
    _pad: u32,
    w: [(f64, f64); 3],
}

/// Contiguous PFA radix-5 column tap: 5 byte offsets + 10 DWT weights.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ColTap5 {
    offs: [u32; 5],
    _pad: u32,
    w: [(f64, f64); 5],
}

