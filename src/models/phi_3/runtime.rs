use crate::{
    errors::Result,
    models::{phi_3::{
        embedder::Embedder, generator::Generator, layers::{decoder::DecoderConfig, rope::Rope}, model::Phi3Model, tokenizer::Phi3Tokenizer
    }, utils::causal_mask},
    parser::gguf_reader::GgufReader,
    tensor::kernels::Kernel,
    metal::buffer_pool::BufferPool
};

pub struct Phi3Runtime {
    embedder: Embedder,
    tokenizer: Phi3Tokenizer,
    model: Phi3Model,
    generator: Generator,
}

impl Phi3Runtime {
    /// WARNING: Assumes 32 decoders and specific tensor names in GGUF.
    /// Only tested with phi 3 mini model for now.
    pub fn from_gguf(
        gguf: &GgufReader,
        tokenizer_path: &str // TODO: Extract from GGUF too
    ) -> Result<Self> {
        let mut decoder_configs = Vec::new();

        let num_heads = gguf.get_metadata::<u32>("phi3.attention.head_count")?;
        let num_kv_heads = gguf.get_metadata::<u32>("phi3.attention.head_count_kv")?;
        let rms_epsilon = gguf.get_metadata::<f32>("phi3.attention.layer_norm_rms_epsilon")?;

        for i in 0..32 {
            let config = DecoderConfig {
                num_heads: num_heads as usize,
                num_kv_heads: num_kv_heads as usize,
                qkv_weights: gguf.get_tensor(&format!("blk.{i}.attn_qkv.weight"))?,
                o_proj_weights: gguf.get_tensor(&format!("blk.{i}.attn_output.weight"))?,
                mlp_gu_weights: gguf.get_tensor(&format!("blk.{i}.ffn_up.weight"))?,
                mlp_d_weights: gguf.get_tensor(&format!("blk.{i}.ffn_down.weight"))?,
                in_norm_weights: gguf.get_tensor(&format!("blk.{i}.attn_norm.weight"))?,
                in_norm_eps: rms_epsilon,
                out_norm_weights: gguf.get_tensor(&format!("blk.{i}.ffn_norm.weight"))?,
                out_norm_eps: rms_epsilon
            };

            decoder_configs.push(config);
        }

        let norm_weights = gguf.get_tensor("output_norm.weight")?;
        let norm_eps = rms_epsilon;

        let embed_weights = gguf.get_tensor("token_embd.weight")?;
        let embedder = Embedder::new(embed_weights);

        let lm_head_weights = gguf.get_tensor("output.weight")?;
        let generator = Generator::new(lm_head_weights);

        let model = Phi3Model::new(decoder_configs, norm_weights, norm_eps);
        let tokenizer = Phi3Tokenizer::from_json_file(tokenizer_path)?;

        Ok(Self { embedder, model, tokenizer, generator })
    }

    // TODO: Support batching
    pub fn execute<K>(&self, input: String) -> String where K: Kernel<f16> {
        let token_ids = vec![self.tokenizer.encode(input)];
        let seq_len = token_ids[0].len();
        let embed = self.embedder.forward(token_ids);

        let mut attn_mask = causal_mask(1, seq_len, seq_len); // TODO: Support batching
        attn_mask.unsqueeze(1); // [batch_size, 1, seq_len, seq_len] for broadcasting

        let rotations = Rope::rotations::<K>(
            10_000.0,
            vec![0], // TODO: Support batching
            seq_len,
            96 // TODO: Don't hardcode
        );

        let mut buffer_pool = BufferPool::new();
        let output = self.model.forward::<K>(embed, &attn_mask, &rotations, &mut buffer_pool);

        let next_token_ids = self.generator.forward::<K>(output);

        let next_token_id = next_token_ids[0]; // TODO: Support batching

        self.tokenizer.decode(next_token_id)
    }

}

#[cfg(test)]
mod tests {
}