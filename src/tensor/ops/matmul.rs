use crate::dtypes::Dtype;
use crate::tensor::Tensor;
use crate::tensor::kernels::Kernel;

impl<T> Tensor<T> where T: Dtype {
    pub fn matmul<K: Kernel<T>>(&self, other: &Self) -> Self {
        let shape_len = self.shape.len();

        assert!(shape_len >= 2);
        assert_eq!(shape_len, other.shape.len());
        assert_eq!(self.shape[0..shape_len - 2], other.shape[0..shape_len - 2]);
        assert_eq!(self.shape[shape_len - 1], other.shape[shape_len - 2]);

        let m = self.shape[shape_len - 2];
        let k = self.shape[shape_len - 1];
        let n = other.shape[shape_len - 1];

        let mut out_shape = self.shape[..shape_len - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);

        let mut out_data = vec![T::zero(); out_shape.iter().product()];

        let a_stride = m * k;
        let b_stride = k * n;
        let c_stride = m * n;
        let num_batches: usize = self.data.len() / a_stride;

        for bi in 0..num_batches {
            let a = &self.data[bi * a_stride..(bi + 1) * a_stride];
            let b = &other.data[bi * b_stride..(bi + 1) * b_stride];
            let c = &mut out_data[bi * c_stride..(bi + 1) * c_stride];

            K::gemm(a, b, c, m, k, n);
        }

        Tensor::from_vec(out_data, out_shape)
    }
    
    pub fn matmul_broadcast<K: Kernel<T>>(&self, other: &Self) -> Self {
        let shape_len = self.shape.len();

        assert!(shape_len >= 2);
        assert_eq!(other.shape.len(), 2);
        assert_eq!(self.shape[shape_len - 1], other.shape[0]);

        let m = self.shape[shape_len - 2];
        let k = self.shape[shape_len - 1];
        let n = other.shape[1];

        let mut out_shape = self.shape[..shape_len - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);

        let mut out_data = vec![T::zero(); out_shape.iter().product()];

        let a_stride = m * k;
        let c_stride = m * n;
        let num_batches: usize = self.data.len() / a_stride;

        for bi in 0..num_batches {
            let a = &self.data[bi * a_stride..(bi + 1) * a_stride];
            let b = &other.data;
            let c = &mut out_data[bi * c_stride..(bi + 1) * c_stride];

            K::gemm(a, b, c, m, k, n);
        }

        Tensor::from_vec(out_data, out_shape)
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::kernels::cpu::neon_f32::NeonF32;
    use crate::test_utils::*;

    use super::*;

    #[test]
    fn test_matmul_2d() {
        let a = Tensor::from_vec(
            generate_vec!(32, 0, f32),
            vec![4, 8]
        );
        let b = Tensor::from_vec(
            generate_vec!(32, 1, f32), 
            vec![8, 4]
        );
        let c = a.matmul::<NeonF32>(&b);

        let c_expected = Tensor::from_vec(
            naive_matmul(&a.data, &b.data, 4, 8, 4),
            vec![4, 4]
        );

        assert_eq!(c_expected.shape, c.shape);
        assert_approx_eq(&c.data, &c.data);
    }

    #[test]
    fn test_matmul_3d() {
        let a_vec = generate_vec!(192, 0, f32);
        let a = Tensor::from_vec(
            a_vec.clone(),
            vec![2, 3, 4, 8]
        );

        let b_vec = generate_vec!(192, 1, f32);
        let b = Tensor::from_vec(
            b_vec.clone(),
            vec![2, 3, 8, 4]
        );

        let c = a.matmul::<NeonF32>(&b);

        assert_eq!(c.shape, vec![2, 3, 4, 4]);
        for i in 0..6 {
            let a_offset = i * 32;
            let b_offset = i * 32; 
            let expected = naive_matmul(
                &a.data[a_offset..a_offset + 32],
                &b.data[b_offset..b_offset + 32], 
                4, 8, 4
            );

            let c_offset = i * 16;
            assert_approx_eq(
                &c.data[c_offset..c_offset + 16], 
                &expected
            );
        }
    }
}
