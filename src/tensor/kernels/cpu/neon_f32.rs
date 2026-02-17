use std::arch::aarch64::*;
use rayon::prelude::*;
use crate::tensor::kernels::Kernel;

pub struct NeonF32;

#[derive(Copy, Clone)]
struct UnsafePtrBox {
    ptr: *mut f32
}

unsafe impl Send for UnsafePtrBox {}
unsafe impl Sync for UnsafePtrBox {}

impl Kernel<f32> for NeonF32 {
    fn gemm(
        a: &[f32], b: &[f32], c: &mut [f32],
        m: usize, k: usize, n: usize
    ) {        
        // Tile size (must be a multiple of 4)
        let tile_size = 32; // TODO: Tune

        let unsafe_c = UnsafePtrBox { ptr: c.as_mut_ptr() };

        let m4 = m - (m % 4);
        let n4 = n - (n % 4);
        
        (0..m4).into_par_iter()
            .step_by(tile_size)
            .for_each(|m_start| {
                let m_end = (m_start + tile_size).min(m4);
                for n_start in (0..n4).step_by(tile_size) {
                    let n_end = (n_start + tile_size).min(n4);
                    for k_start in (0..k).step_by(tile_size) {
                        let k_end = (k_start + tile_size).min(k);

                        // Inner panel loop
                        for mi in (m_start..m_end).step_by(4) {
                            for ni in (n_start..n_end).step_by(4) {
                                unsafe {
                                    gemm_4x4_accumulate(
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

            (0..n4).into_par_iter()
                .step_by(tile_size)
                .for_each(|n_start| {
                    let n_end = (n_start + tile_size).min(n4);

                    for mi in m4..m {
                        for ni in (n_start..n_end).step_by(4) {
                            unsafe {
                                gemm_1x4_accumulate(
                                    mi, ni,
                                    0, k,
                                    a.as_ptr(), b.as_ptr(), unsafe_c,
                                    k, n, n
                                );
                            }
                        }
                    }
                });

            if n4 == n { return; } // Early exit if no remaining N
            for mi in 0..m {
                for ni in n4..n {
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
unsafe fn gemm_4x4_accumulate(
    m0: usize, n0: usize,
    k_start: usize, k_end: usize,
    a_ptr: *const f32, b_ptr: *const f32, c_box: UnsafePtrBox,
    a_stride: usize, b_stride: usize, c_stride: usize
) {
    unsafe {
        // Load C tile in rows
        let c_ptr = c_box.ptr.add(m0 * c_stride + n0);

        let mut c0 = vld1q_f32(c_ptr);
        let mut c1 = vld1q_f32(c_ptr.add(c_stride));
        let mut c2 = vld1q_f32(c_ptr.add(2 * c_stride));
        let mut c3 = vld1q_f32(c_ptr.add(3 * c_stride));

        // Compute outer products and accumulate
        for ki in k_start..k_end {
            let a_ptr = a_ptr.add(m0 * a_stride + ki);
            let b_ptr = b_ptr.add(ki * b_stride + n0);

            // Load B row p as a vector: [B(p,0), B(p,1), B(p,2), B(p,3)]
            let b = vld1q_f32(b_ptr);

            // Broadcast A(mi, ki) and FMA into each C row
            let a0 = *a_ptr.add(0 * a_stride);
            let a1 = *a_ptr.add(1 * a_stride);
            let a2 = *a_ptr.add(2 * a_stride);
            let a3 = *a_ptr.add(3 * a_stride);

            c0 = vfmaq_f32(c0, b, vdupq_n_f32(a0));
            c1 = vfmaq_f32(c1, b, vdupq_n_f32(a1));
            c2 = vfmaq_f32(c2, b, vdupq_n_f32(a2));
            c3 = vfmaq_f32(c3, b, vdupq_n_f32(a3));
        }

        // Store results back to C tile
        vst1q_f32(c_ptr, c0);
        vst1q_f32(c_ptr.add(c_stride), c1);
        vst1q_f32(c_ptr.add(2 * c_stride), c2);
        vst1q_f32(c_ptr.add(3 * c_stride), c3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_1x4_accumulate(
    m0: usize, n0: usize,
    k_start: usize, k_end: usize,
    a_ptr: *const f32, b_ptr: *const f32, c_box: UnsafePtrBox,
    a_stride: usize, b_stride: usize, c_stride: usize
) {
    unsafe {
        // Load C row
        let c_ptr = c_box.ptr.add(m0 * c_stride + n0);
        let mut c = vld1q_f32(c_ptr);

        // Compute outer products and accumulate
        for ki in k_start..k_end {
            let a_ptr = a_ptr.add(m0 * a_stride + ki);
            let b_ptr = b_ptr.add(ki * b_stride + n0);

            // Load B row p as a vector: [B(p,0), B(p,1), B(p,2), B(p,3)]
            let b = vld1q_f32(b_ptr);

            // Broadcast A(mi, ki) and FMA into C row
            let a = *a_ptr;

            c = vfmaq_f32(c, b, vdupq_n_f32(a));
        }

        // Store results back to C row
        vst1q_f32(c_ptr, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::*;

    fn run_gemm_test(
        m: usize, k: usize, n: usize
    ) {
        let a = generate_vec!(m * k, 0, f32);
        let b = generate_vec!(k * n, 1, f32);
        let mut c = vec![0.0; m * n];
    
        NeonF32::gemm(
            &a, &b, &mut c, 
            m, k, n
        );

        let c_expected = naive_matmul(&a, &b, m, k, n);

        assert_approx_eq(&c, &c_expected);
    }

    #[test]
    fn test_gemm_4x4x4() {
        run_gemm_test(4, 4, 4);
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