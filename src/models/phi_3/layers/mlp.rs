use crate::{models::phi_3::layers::linear::Linear, tensor::Tensor, metal::buffer_pool::BufferPool};

pub struct MLP {
    gu: Linear,
    d: Linear,
}

impl MLP {
    pub fn new(
        gu_proj_weights: Tensor<f16>,
        d_proj_weights: Tensor<f16>
    ) -> Self {
        let gu = Linear::new(gu_proj_weights);
        let d = Linear::new(d_proj_weights);
        Self { gu, d }
    }

    pub fn forward(
        &self,
        input: Tensor<f16>,
        buffer_pool: &mut BufferPool
    ) -> Tensor<f16> {
        let gu = self.gu.forward(input, buffer_pool);

        let row_width = gu.shape().last().unwrap();
        let [g, u] = gu.split(
            vec![row_width / 2, row_width / 2]
        ).try_into().unwrap();

        let gated_u = u.mul(&silu(g));

        self.d.forward(gated_u, buffer_pool)
    }
}

fn silu(input: Tensor<f16>) -> Tensor<f16> {
    input.map(|x| {
        let sigmoid = 1.0 / (1.0 + (-x).exp());
        x * sigmoid
    })
}

#[cfg(test)]
mod tests {
    use crate::tensor::Tensor;
    use crate::test_utils::*;
    
    use super::*;

    #[test]
    fn test_mlp_forward() {
        let batch_size = 2;
        let seq_len = 8;
        let hidden_size = 16;
        let intermediate_size = 2 * hidden_size;

        let gu_proj_weights = generate_tensor!(
            vec![hidden_size, 2 * intermediate_size], 0, f16
        );

        let d_proj_weights = generate_tensor!(
            vec![intermediate_size, hidden_size], 1, f16
        );

        let mlp = MLP::new(gu_proj_weights, d_proj_weights);

        let input = generate_tensor!(
            vec![batch_size, seq_len, hidden_size], 2, f16
        );

        let mut buffer_pool = BufferPool::new();

        let output = mlp.forward(input, &mut buffer_pool);
        assert_eq!(output.shape(), &[batch_size, seq_len, hidden_size]);

        // Check first 8 values for sanity
        assert_approx_eq(
            &output.data()[..8],
            &vec![
                -9.78e3, -1.52e4, -1.28e4, -1.53e4, -1.29e4, -1.12e4, -8.78e3, -5.70e3
            ]
        );

        // Roughly check rows via mean
        // Upcast to f32 to avoid underflow issues with f16
        assert_approx_eq(
            &output.map(|&x| x as f32).mean(1).map(|&x| x as f16).data(),
            &vec![
                -7.02e3, -8.22e3, -4.24e3, -732.0, -2.02e3, -95.1, -338.0, -3910.0,
                918.0, 2402.0, 1774.0, 375.0, 2198.0, -10264.0, -4108.0, -7015.0
            ]
        );
    }
}
