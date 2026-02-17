use crate::tensor::Tensor;

pub struct RMSNorm {
    weight: Tensor<f32>,
    epsilon: f32,
}

impl RMSNorm {
    pub fn new(mut weight: Tensor<f32>, epsilon: f32, n_dims: usize) -> Self {
        for _ in 0..n_dims - 1 {
            weight.unsqueeze(0); // Broadcast to match input shape
        }
        Self { weight, epsilon }
    }

    pub fn forward(&self, input: &Tensor<f16>) -> Tensor<f16> {
        // Upcast to f32 for numerical stability
        let mut states_f32 = input.map(|x| *x as f32);

        let rms_reduce = |row: &[f32]| {
            let mean_square: f32 = row.iter()
                .map(|&x| x * x).sum::<f32>() / (row.len() as f32);
            1.0 / (mean_square + self.epsilon).sqrt()
        };

        states_f32.row_reduce_apply(
            rms_reduce, 
            |x, rms| x * rms
        );

        states_f32.mul_broadcast(&self.weight).map(|x| *x as f16)
    }
}

#[cfg(test)]
mod tests {
    use crate::test_utils::*;

    use super::*;

    #[test]
    fn test_rmsnorm_forward() {
        let batch_size = 2;
        let seq_len = 4;
        let hidden_size = 32;

        let rms_norm = RMSNorm::new(
            generate_tensor!(vec![hidden_size], 42, f32),
            1e-6,
            3
        );

        let input = Tensor::from_vec(
            generate_vec!(batch_size * seq_len * hidden_size, 100, f16),
            vec![batch_size, seq_len, hidden_size]
        );

        let output = rms_norm.forward(&input);

        assert_eq!(output.shape(), &[batch_size, seq_len, hidden_size]);

        // Check first 10 values for sanity
        assert_approx_eq(
            &output.data()[..10], 
            &vec![0.59, 0.31, 0.12, 0.0, -0.04, 0.0, 0.12, 0.31, 0.59, 0.94]
        );

        // Roughly check rows via mean
        assert_approx_eq(
            output.mean(1).data(),
            &vec![1.77, 2.81, 1.76, 0.85, 0.096, -0.50, -0.95, -1.23]
        );
    }
}