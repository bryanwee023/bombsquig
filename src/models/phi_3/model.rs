use crate::{
    models::phi_3::layers::{ 
        decoder::{Decoder, DecoderConfig},
        rms_norm::RMSNorm,
        rope::RopeRotations
    },
    metal::buffer_pool::BufferPool
};
use crate::tensor::Tensor;
use crate::tensor::kernels::Kernel;

pub struct Phi3Model {
    decoders: Vec<Decoder>,
    norm: RMSNorm,
}

impl Phi3Model {
    pub fn new(
        decoder_configs: Vec<DecoderConfig>,
        norm_weights: Tensor<f32>,
        norm_eps: f32
    ) -> Self {
        let decoders = decoder_configs.into_iter()
            .map(|config| Decoder::new(config))
            .collect();

        let norm = RMSNorm::new(norm_weights,norm_eps, 2);
        
        Phi3Model { decoders, norm }
    }

    pub fn forward<K>(
        &self,
        input: Tensor<f16>,
        attn_mask: &Tensor<f16>,
        rotations: &RopeRotations,
        buffer_pool: &mut BufferPool
    ) -> Tensor<f16> where K: Kernel<f16> {
        let mut hidden_states = input;

        // Pass through decoders
        for decoder in &self.decoders {
            hidden_states = decoder.forward::<K>(
                &hidden_states,
                &attn_mask,
                &rotations,
                buffer_pool
            );
        }

        // Extract last token from each batch
        hidden_states = hidden_states.narrow(1, hidden_states.shape()[1] - 1);

        self.norm.forward(&hidden_states)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        models::{phi_3::layers::rope::Rope, utils::causal_mask},
        tensor::kernels::cpu::neon_f16::NeonF16,
        test_utils::*
    };
    use super::*;

    fn random_decoder_config(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        seed: usize
    ) -> super::DecoderConfig {
        let head_dim = hidden_size / num_heads;
        let intermediate_size = 2 * hidden_size;
        super::DecoderConfig {
            num_heads,
            num_kv_heads,
            qkv_weights: generate_little_tensor!(
                vec![hidden_size, 4 * head_dim], seed * 1, f16
            ),
            o_proj_weights: generate_little_tensor!(
                vec![hidden_size, hidden_size], seed * 2, f16
            ),
            mlp_gu_weights: generate_little_tensor!(
                vec![hidden_size, 2 * intermediate_size], seed * 3, f16
            ),
            mlp_d_weights: generate_little_tensor!(
                vec![intermediate_size, hidden_size], seed * 4, f16
            ),
            in_norm_weights: generate_little_tensor!(
                vec![hidden_size], seed * 5, f32
            ),
            in_norm_eps: 1e-6,
            out_norm_weights: generate_little_tensor!(
                vec![hidden_size], seed * 6, f32
            ),
            out_norm_eps: 1e-6,
        }
    }

    #[test]
    fn test_phi3_model_forward() {
        let batch_size = 2;
        let seq_len = 4;
        let hidden_size = 16;
        let num_attention_heads = 2;
        let num_kv_heads = 1;
        let num_layers = 4;
        let head_dim = hidden_size / num_attention_heads;

        let mut decoder_configs = Vec::new();
        for i in 0..num_layers {
            let config = random_decoder_config(
                hidden_size, num_attention_heads, num_kv_heads, i
            );

            decoder_configs.push(config);
        }

        // Create attention mask
        let mut attn_mask = causal_mask::<f16>(
            batch_size, 
            seq_len, 
            seq_len
        );

        attn_mask.unsqueeze(1); // [batch_size, 1, seq_len, seq_len] for broadcasting

        let model = Phi3Model::new(
            decoder_configs,
            generate_little_tensor!(vec![hidden_size], 999, f32),
            1e-6
        );

        let input = generate_tensor!(
            vec![batch_size, seq_len, hidden_size], 1, f16
        );

        let rotations = Rope::rotations::<NeonF16>(
            10_000.0,
            vec![1, 11],
            seq_len,
            head_dim
        );

        let buffer_pool = &mut BufferPool::new();

        let output = model.forward::<NeonF16>(input, &attn_mask, &rotations, buffer_pool);

        assert_eq!(output.shape(), &[batch_size, hidden_size]);

        // Check first 8 values for sanity
        assert_approx_eq(
            &output.data()[..8],
            &[-0.0984, -0.0943, -0.0726, -0.0619, -0.0414, -0.0232, 0.0, 0.0297]
        );
        // Roughly check rows via mean
        assert_approx_eq(
            &output.mean(1).data(),
            &[-0.0843, -0.119]
        );
    }
}