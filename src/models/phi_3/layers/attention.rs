use crate::models::phi_3::layers::linear::Linear;
use crate::models::phi_3::layers::rope::{Rope, RopeRotations};
use crate::metal::buffer_pool::BufferPool;
use crate::tensor::{Tensor, kernels::Kernel};

pub struct Attention {
    rope: Rope,
    num_heads: usize,
    num_kv_heads: usize,
    qkv: Linear,
    o: Linear,
}

impl Attention {
    pub fn new(
        num_heads: usize,
        num_kv_heads: usize,    
        qkv_weights: Tensor<f16>,
        o_proj_weights: Tensor<f16>,
    ) -> Self {
        Attention {
            rope: Rope::new(),
            num_heads,
            num_kv_heads,
            qkv: Linear::new(qkv_weights),
            o: Linear::new(o_proj_weights),
        }
    }

    pub fn forward<K: Kernel<f16>>(
        &self,
        input: Tensor<f16>,
        attn_mask: &Tensor<f16>,
        rotations: &RopeRotations,
        buffer_pool: &mut BufferPool
    ) -> Tensor<f16> {
        let [num_batches, seq_len, embed_dim] = 
            input.shape().as_slice().try_into().unwrap();

        // Project hidden_states into qkv
        let qkv = self.qkv.forward(input, buffer_pool);

        // Split qkv into q, k, v tensors
        let head_dim = embed_dim / self.num_heads;
        let total_kv_dim = self.num_kv_heads * head_dim;
        let total_q_dim = self.num_heads * head_dim;

        let [mut q, mut k, mut v] = qkv.split(
            vec![total_q_dim, total_kv_dim, total_kv_dim]
        ).try_into().unwrap();

        // Reshape q, k, v for multi-head attention
        q.reshape(vec![num_batches, seq_len, self.num_heads, head_dim]);
        q = q.transpose(1, 2);
        k.reshape(vec![num_batches, seq_len, self.num_kv_heads, head_dim]);
        k = k.transpose(1, 2);
        v.reshape(vec![num_batches, seq_len, self.num_kv_heads, head_dim]);
        v = v.transpose(1, 2);

        // Apply rope to q, k
        let (q, mut k) = self.rope.forward(q, k, rotations);

        // Append cache to k, v
        // let (mut k, mut v) = kv_cache.update(k, v);

        // Repeat k, v to match q heads
        duplicate_heads(&mut k, self.num_heads / self.num_kv_heads);
        duplicate_heads(&mut v, self.num_heads / self.num_kv_heads);

        // Compute attention scores
        let head_dim = q.shape()[3] as f16;
        let mut attn_scores = q
            .matmul::<K>(&k.transpose(2, 3))
            .scale(1.0 / head_dim.sqrt());

        // Apply attention mask
        attn_scores = attn_scores.add_broadcast(&attn_mask);

        // Apply softmax
        softmax(&mut attn_scores);

        let attn_output = attn_scores.matmul::<K>(&v);

        let mut output = attn_output.transpose(1, 2);
        output.reshape(vec![num_batches, seq_len, embed_dim]);

        self.o.forward(output, buffer_pool)
    }
}

fn duplicate_heads(vectors: &mut Tensor<f16>, count: usize) {
    if count == 1 { return; }
    let old_shape = vectors.shape().clone();

    vectors.unsqueeze(1);

    let mut expanded_shape = old_shape.clone();
    expanded_shape.insert(1, count);
    vectors.expand(expanded_shape);

    let mut new_shape = old_shape.clone();
    new_shape[1] *= count;
    vectors.reshape(new_shape);
}

fn softmax(vectors: &mut Tensor<f16>) {
    // In stable softmax, subtract the max from each row before exponentiating
    let max = |r: &[f16]| r.iter().cloned().fold(f16::NEG_INFINITY, f16::max);
    let sub = |x: f16, max: f16| x - max;

    vectors.row_reduce_apply(max, sub);

    let exp_and_sum = |r: &[f16]| {
        r.iter()
            .map(|x| (*x as f32).exp())
            .sum::<f32>()
    };

    let exp_and_divide = |x: f16, norm: f32| {
        ((x as f32).exp() / norm) as f16
    };

    vectors.row_reduce_apply(exp_and_sum, exp_and_divide);
}

#[cfg(test)]
mod tests {
    use crate::{tensor::{Tensor, kernels::cpu::neon_f16::NeonF16}, test_utils::*};
    use super::*;

    #[test]
    fn test_attention_forward() {
        let batch_size = 2;
        let seq_len = 4;
        let hidden_size = 16;
        let num_heads = 2;
        let num_kv_heads = 1;
        let head_dim = hidden_size / num_heads;

        let o_proj_weights = generate_tensor!(
            vec![hidden_size, hidden_size], 1, f16
        );

        let qkv_weights = generate_tensor!(
            vec![hidden_size, 4 * head_dim], 2, f16
        );

        let attention = Attention::new(
            num_heads,
            num_kv_heads,
            qkv_weights,
            o_proj_weights
        );

        let input = generate_tensor!(
            vec![batch_size, seq_len, hidden_size], 0, f16
        );

        let rotations = Rope::rotations::<NeonF16>(
            10_000.0,
            vec![1, 11],
            seq_len,
            head_dim
        );

        let empty_mask = Tensor::from_vec(
            vec![0.0; batch_size * seq_len * seq_len],
            vec![batch_size, 1, seq_len, seq_len]
        );

        let mut buffer_pool = BufferPool::new();

        let output = attention.forward::<NeonF16>(
            input,
            &empty_mask,
            &rotations,
            &mut buffer_pool
        );

        assert_eq!(output.shape(), &[batch_size, seq_len, hidden_size]);
        // Check first 8 values for sanity
        assert_approx_eq(
            &output.data()[..8],
            &[243.0, -213.0, -295.0, -148.0, -230.0, 19.2, -62.9, -294.0]
        );

        // Roughly check rows via mean
        assert_approx_eq(
            &output.mean(1).data(),
            &[112.0, -118.0,  -91.1, -153.0, 410.0, 22.8, 429.0, 242.0]
        );
    }

    #[test]
    fn test_attention_forward_with_cache() {
    }
/*
    #[test]
    fn test_attention_forward_with_mask() {
        let batch_size = 2;
        let seq_len = 4;
        let hidden_size = 16;
        let num_heads = 2;
        let num_kv_heads = 1;
        let head_dim = hidden_size / num_heads;

        let o_proj_weights = generate_tensor!(
            vec![hidden_size, hidden_size], 1, f16
        );

        let qkv_weights = generate_tensor!(
            vec![hidden_size, 4 * head_dim], 2, f16
        );

        let attention = Attention::new(
            num_heads, num_kv_heads, qkv_weights, o_proj_weights
        );

        let input = generate_tensor!(
            vec![batch_size, seq_len, hidden_size], 0, f16
        );

        let rotations = Rope::rotations::<NeonF16>(
            10_000.0,
            vec![1, 11],
            seq_len,
            head_dim
        );

        let mut attn_mask = causal_mask(
            batch_size, seq_len, seq_len
        );

        attn_mask.unsqueeze(1); // [batch, 1, seq_len, seq_len]
        
        let output = attention.forward::<NeonF16>(
            input,
            &attn_mask,
            &rotations
        );

        assert_eq!(output.shape(), &[batch_size, seq_len, hidden_size]);
        // Check first 8 values for sanity
        assert_approx_eq(
            &output.data()[..8],
            &[-315.0, -690.0, -443.0, -584.0, -337.0, -278.0, -30.3, -172.0]
        );
        // Roughly check rows via mean
        assert_approx_eq(
            &output.mean(1).data(),
            &[-169.0, -239.0, -239.0, -153.0, -178.0, -178.0,  410.0,  242.0]
        );
    }
*/
    #[test]
    fn test_duplicate_heads() {
    }

    #[test]
    fn test_softmax() {
    }
}
