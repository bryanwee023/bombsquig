use crate::models::phi_3::layers::rope::RopeRotations;
use crate::models::phi_3::layers::{
    attention::Attention,
    mlp::MLP,
    rms_norm::RMSNorm
};
use crate::metal::buffer_pool::BufferPool;
use crate::tensor::{Tensor, kernels::Kernel};

pub struct Decoder {
    in_norm: RMSNorm,
    attention: Attention,
    out_norm: RMSNorm,
    mlp: MLP,
}

pub struct DecoderConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub qkv_weights: Tensor<f16>,
    pub o_proj_weights: Tensor<f16>,
    pub mlp_gu_weights: Tensor<f16>,
    pub mlp_d_weights: Tensor<f16>,
    pub in_norm_weights: Tensor<f32>,
    pub in_norm_eps: f32,
    pub out_norm_weights: Tensor<f32>,
    pub out_norm_eps: f32,
}

impl Decoder {
    pub fn new(config: DecoderConfig) -> Self {
        let in_norm = RMSNorm::new(
            config.in_norm_weights, 
            config.in_norm_eps,
            3
        );

        let attention = Attention::new(
            config.num_heads,
            config.num_kv_heads,
            config.qkv_weights,
            config.o_proj_weights
        );

        let out_norm = RMSNorm::new(
            config.out_norm_weights, 
            config.out_norm_eps,
            3
        );

        let mlp = MLP::new(
            config.mlp_gu_weights, 
            config.mlp_d_weights
        );

        Self { in_norm, attention, out_norm, mlp }
    }

    pub fn forward<K: Kernel<f16>>(
        &self,
        input: &Tensor<f16>,
        attn_mask: &Tensor<f16>,
        rotations: &RopeRotations,
        buffer_pool: &mut BufferPool
    ) -> Tensor<f16> {
        let attn_input = self.in_norm.forward(input);

        let attn_output = self.attention.forward::<K>(
            attn_input,
            attn_mask,
            rotations,
            buffer_pool
        );

        let hidden_states = input.add(&attn_output);

        let mlp_input = self.out_norm.forward(&hidden_states);
        let mlp_output = self.mlp.forward(mlp_input, buffer_pool);
        hidden_states.add(&mlp_output)
    }
}

#[cfg(test)]
mod tests {
    use crate::models::phi_3::layers::rope::Rope;
    use crate::tensor::Tensor;
    use crate::models::phi_3::layers::decoder::{Decoder, DecoderConfig};
    use crate::metal::buffer_pool::BufferPool;
    use crate::tensor::kernels::cpu::neon_f16::NeonF16;
    use crate::test_utils::*;

    #[test]
    fn test_decoder_forward() {
        let batch_size = 2;
        let seq_len = 4;
        let hidden_size = 16;
        let intermediate_size = 32;
        let num_attention_heads = 2;
        let num_kv_heads = 1;
        let head_dim = hidden_size / num_attention_heads;

        let config = DecoderConfig {
            num_heads: num_attention_heads,
            num_kv_heads,
            qkv_weights: generate_tensor!(vec![hidden_size, 4 * head_dim], 0, f16),
            o_proj_weights: generate_tensor!(vec![hidden_size, hidden_size], 1, f16),
            mlp_gu_weights: generate_tensor!(vec![hidden_size, 2 * intermediate_size], 2, f16),
            mlp_d_weights: generate_tensor!(vec![intermediate_size, hidden_size], 3, f16),
            in_norm_weights: generate_tensor!(vec![hidden_size], 4, f32),
            in_norm_eps: 1e-6,
            out_norm_weights: generate_tensor!(vec![hidden_size], 5, f32),
            out_norm_eps: 1e-6,
        };

        let decoder = Decoder::new(config);

        let input = generate_tensor!(vec![batch_size, seq_len, hidden_size], 6, f16);
        let attn_mask = Tensor::from_vec(
            vec![0.0; 32],
            vec![batch_size, 1, seq_len, seq_len]
        );

        let rotations = Rope::rotations::<NeonF16>(
            10_000.0,
            vec![1, 11],
            seq_len,
            head_dim
        );

        let buffer_pool = &mut BufferPool::new();

        let output = decoder.forward::<NeonF16>(
            &input,
            &attn_mask,
            &rotations,
            buffer_pool
        );

        assert_eq!(output.shape(), &[batch_size, seq_len, hidden_size]);
        // Check first 8 values for sanity
        assert_approx_eq(
            &output.data()[..8],
            &[3.14e3, 1.35e3,  1.74e3, -1.44e3, -1.05e3, -2.36e3, -1.97e3, -2.77e3]
        );

        // Rough check rows via mean
        assert_approx_eq(
            &output.mean(1).data(),
            &[-6.87e2,  -5.56e2,  -9.19e2, -3.99e3, -1.35e3, -1.98e3,  -3.98e2, -1.46e3]
        );
    }
}