use std::arch::aarch64::*;
use rayon::prelude::*;
use crate::tensor::kernels::Kernel;

pub struct NeonF16;

#[derive(Copy, Clone)]
struct UnsafePtrBox {
    ptr: *mut f16
}

unsafe impl Send for UnsafePtrBox {}
unsafe impl Sync for UnsafePtrBox {}

impl Kernel<f16> for NeonF16 {
    fn gemm(
        a: &[f16], b: &[f16], c: &mut [f16],
        m: usize, k: usize, n: usize
    ) {        
        // Tile size (must be a multiple of 8)
        let tile_size = 64; // TODO: Tune

        let unsafe_c = UnsafePtrBox { ptr: c.as_mut_ptr() };

        let m8 = m - (m % 8);
        let n8 = n - (n % 8);

        (0..m8).into_par_iter()
            .step_by(tile_size)
            .for_each(|m_start| {
                let m_end = (m_start + tile_size).min(m8);
                for n_start in (0..n8).step_by(tile_size) {
                    let n_end = (n_start + tile_size).min(n8);
                    for k_start in (0..k).step_by(tile_size) {
                        let k_end = (k_start + tile_size).min(k);

                        // Inner panel loop
                        for mi in (m_start..m_end).step_by(8) {
                            for ni in (n_start..n_end).step_by(8) {

                                unsafe {
                                    gemm_8x8_accumulate(
                                        mi, ni,
                                        k_start, k_end,
                                        a.as_ptr(), b.as_ptr(), unsafe_c,
                                        k, n, n
                                    );
                                }
                            }
                        }
                    }
                }    
            });

            (0..n8).into_par_iter()
                .step_by(tile_size)
                .for_each(|n_start| {
                    let n_end = (n_start + tile_size).min(n8);

                    for mi in m8..m {
                        for ni in (n_start..n_end).step_by(8) {
                            unsafe {
                                gemm_1x8_accumulate(
                                    mi, ni,
                                    0, k,
                                    a.as_ptr(), b.as_ptr(), unsafe_c,
                                    k, n, n
                                );
                            }
                        }
                    }
                });

        if n8 == n { return; } // Early exit if no remaining N
        for mi in 0..m {
            for ni in n8..n {
                let mut sum = 0.0;
                for ki in 0..k {
                    sum += (a[mi * k + ki]) * (b[ki * n + ni]);
                }
                c[mi * n + ni] = sum;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_8x8_accumulate(
    m0: usize, n0: usize,
    k_start: usize, k_end: usize,
    a_ptr: *const f16, b_ptr: *const f16, c_box: UnsafePtrBox,
    a_stride: usize, b_stride: usize, c_stride: usize
) {
    unsafe {
        // Load C tile in rows
        let c_ptr = c_box.ptr.add(m0 * c_stride + n0);

        let mut c0 = vld1q_f16(c_ptr);
        let mut c1 = vld1q_f16(c_ptr.add(c_stride));
        let mut c2 = vld1q_f16(c_ptr.add(2 * c_stride));
        let mut c3 = vld1q_f16(c_ptr.add(3 * c_stride));
        let mut c4 = vld1q_f16(c_ptr.add(4 * c_stride));
        let mut c5 = vld1q_f16(c_ptr.add(5 * c_stride));
        let mut c6 = vld1q_f16(c_ptr.add(6 * c_stride));
        let mut c7 = vld1q_f16(c_ptr.add(7 * c_stride));

        // Compute outer products and accumulate
        for ki in k_start..k_end {
            let a_ptr = a_ptr.add(m0 * a_stride + ki);
            let b_ptr = b_ptr.add(ki * b_stride + n0);

            // Load B row as a vector
            let b = vld1q_f16(b_ptr);

            // Broadcast A(mi, ki) and FMA into each C row
            let a0 = *a_ptr.add(0 * a_stride);
            let a1 = *a_ptr.add(1 * a_stride);
            let a2 = *a_ptr.add(2 * a_stride);
            let a3 = *a_ptr.add(3 * a_stride);
            let a4 = *a_ptr.add(4 * a_stride);
            let a5 = *a_ptr.add(5 * a_stride);
            let a6 = *a_ptr.add(6 * a_stride);
            let a7 = *a_ptr.add(7 * a_stride);

            c0 = vfmaq_f16(c0, b, vdupq_n_f16(a0));
            c1 = vfmaq_f16(c1, b, vdupq_n_f16(a1));
            c2 = vfmaq_f16(c2, b, vdupq_n_f16(a2));
            c3 = vfmaq_f16(c3, b, vdupq_n_f16(a3));
            c4 = vfmaq_f16(c4, b, vdupq_n_f16(a4));
            c5 = vfmaq_f16(c5, b, vdupq_n_f16(a5));
            c6 = vfmaq_f16(c6, b, vdupq_n_f16(a6));
            c7 = vfmaq_f16(c7, b, vdupq_n_f16(a7));
        }

        // Store results back to C tile
        vst1q_f16(c_ptr, c0);
        vst1q_f16(c_ptr.add(c_stride), c1);
        vst1q_f16(c_ptr.add(2 * c_stride), c2);
        vst1q_f16(c_ptr.add(3 * c_stride), c3);
        vst1q_f16(c_ptr.add(4 * c_stride), c4);
        vst1q_f16(c_ptr.add(5 * c_stride), c5);
        vst1q_f16(c_ptr.add(6 * c_stride), c6);
        vst1q_f16(c_ptr.add(7 * c_stride), c7);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_1x8_accumulate(
    m0: usize, n0: usize,
    k_start: usize, k_end: usize,
    a_ptr: *const f16, b_ptr: *const f16, c_box: UnsafePtrBox,
    a_stride: usize, b_stride: usize, c_stride: usize
) {
    unsafe {
        // Load C row
        let c_ptr = c_box.ptr.add(m0 * c_stride + n0);
        let mut c = vld1q_f16(c_ptr);

        // Compute outer products and accumulate
        for ki in k_start..k_end {
            let a_ptr = a_ptr.add(m0 * a_stride + ki);
            let b_ptr = b_ptr.add(ki * b_stride + n0);

            // Load B row as a vector
            let b = vld1q_f16(b_ptr);

            // Broadcast A(mi, ki) and FMA into C row
            let a = *a_ptr;

            c = vfmaq_f16(c, b, vdupq_n_f16(a));
        }

        // Store results back to C row
        vst1q_f16(c_ptr, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::*;

    fn run_gemm_test(
        m: usize, k: usize, n: usize
    ) {
        let a: Vec<f32> = generate_vec!(m * k, 0, f32);
        let a_f16 : Vec<f16> = a.iter().map(|&x| x as f16).collect();

        let b: Vec<f32> = generate_vec!(k * n, 1, f32);
        let b_f16 : Vec<f16> = b.iter().map(|&x| x as f16).collect();
        let mut c = vec![0.0; m * n];
    
        NeonF16::gemm(
            &a_f16, &b_f16, &mut c, 
            m, k, n
        );

        let c_expected = naive_matmul(&a_f16, &b_f16, m, k, n);
        assert_approx_eq(&c, &c_expected);
    }

    #[test]
    fn test_gemm_3x3x3() {
        run_gemm_test(3, 3, 3);
    }

    #[test]
    fn test_gemm_8x8x8() {
        run_gemm_test(8, 8, 8);
    }

    #[test]
    fn test_gemm_16x32x48() {
        run_gemm_test(16, 32, 48);
    }

    #[test]
    fn test_gemm_256x384x192() {
        run_gemm_test(256, 384, 192);
    }

    #[test]
    fn test_gemm_255x383x191() {
        // Non-multiple of tile size case
        run_gemm_test(255, 383, 191);
    }
}