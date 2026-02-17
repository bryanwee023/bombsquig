
use crate::tensor::{Tensor, kernels::Kernel};

pub struct Rope;

pub struct RopeRotations {
    cos: Tensor<f16>,
    sin: Tensor<f16>
}

impl Rope {
    pub fn new() -> Self {
        Rope {}
    }

    pub fn forward(
        &self,
        q: Tensor<f16>,
        k: Tensor<f16>,
        rotations: &RopeRotations
    ) -> (Tensor<f16>, Tensor<f16>) {
        assert_eq!(q.shape().len(), 4); // [batch, num_heads, seq_len, head_dim]
        assert_eq!(k.shape().len(), 4); // [batch, num_heads, seq_len, head_dim]

        let q_out = (q.mul_broadcast(&rotations.cos))
            .add(&q.half_rotation().mul_broadcast(&rotations.sin));
        let k_out = k.mul_broadcast(&rotations.cos)
            .add(&k.half_rotation().mul_broadcast(&rotations.sin));

        (q_out, k_out)
    }

    // TODO: Move outside of Rope layer
    pub fn rotations<K: Kernel<f16>>(
        theta: f16,
        start_positions: Vec<usize>,
        seq_len: usize,
        head_dim: usize
    ) -> RopeRotations {
        debug_assert_eq!(head_dim % 2, 0);

        // Compute inverse frequencies: ω_i = base^{-2i/d}
        let mut inv_freqs = Vec::with_capacity(head_dim);
        unsafe { inv_freqs.set_len(head_dim); }

        for i in 0..(head_dim / 2) {
            let exp = -2.0 * (i as f16) / (head_dim as f16);
            let inv_freq = theta.powf(exp);

            inv_freqs[i] = inv_freq;
            inv_freqs[(head_dim / 2) + i] = inv_freq;
        }

        let inv_freqs = Tensor::from_vec(
            inv_freqs, 
            vec![1, head_dim]
        );

        let mut pos_sequences = position_sequences(start_positions, seq_len);
        pos_sequences.unsqueeze(2); // [batch, seq_len, 1]

        let scaled_freqs = pos_sequences.matmul_broadcast::<K>(&inv_freqs);

        let mut cos = scaled_freqs.map(|x| x.cos());
        let mut sin = scaled_freqs.map(|x| x.sin());

        // Reshape cos, sin for broadcasting: [batch, 1, seq_len, head_dim]
        cos.unsqueeze(1);
        sin.unsqueeze(1);

        RopeRotations { cos, sin }
    }
}

fn position_sequences(start_positions: Vec<usize>, len: usize) -> Tensor<f16> {
    let batch_size = start_positions.len();
    let out_shape = vec![batch_size, len];
    let mut out_data = Vec::with_capacity(batch_size * len);

    for position in start_positions {
        for i in position..position + len {
            out_data.push(i as f16);
        }
    };

    Tensor::from_vec(out_data, out_shape)
}

#[cfg(test)]
mod tests {
    use crate::{tensor::kernels::cpu::neon_f16::NeonF16, test_utils::*};

    use super::*;

    #[test]
    fn test_rope_forward() {
        let rope = Rope::new();
        let rotations = Rope::rotations::<NeonF16>(
            10_000.0,
            vec![1, 11],
            4,
            8
        );

        let q = generate_tensor!(
            vec![2, 2, 4, 8], 0, f16
        );
        let k = generate_tensor!(
            vec![2, 1, 4, 8], 1, f16
        );

        let (q, k) = rope.forward(q, k, &rotations);

        assert_eq!(q.shape(), &[2, 2, 4, 8]);
        assert_eq!(k.shape(), &[2, 1, 4, 8]);
        // Check first 8 values for sanity
        assert_approx_eq(
            &q.data()[..8],
            &[0.38, -4.31, -4.3, -4.0, -6.19, -3.79, -3.04, -2.67]
        );
        assert_approx_eq(
            &k.data()[..8],
            &[0.28, -4.01, -3.97, -3.66, -5.73, -3.42, -2.71, -2.34]
        );

        // Roughly check rows via mean
        assert_approx_eq(
            &q.mean(1).data(),
            &[
                -3.49, -0.76,  0.91,  0.18, -2.9, -0.33,  1.24, -0.23,
                -1.39,  0.09,  2.03,  0.06, -0.98,  0.62,  2.56, -2.41
            ]
        );
        assert_approx_eq(
            &k.mean(1).data(),
            &[-3.2, -0.54,  1.07, -0.3, -1.6, -0.18,  1.77,  1.28]
        );
    }

    #[test]
    fn test_rotations() {
        let RopeRotations { cos, sin } = Rope::rotations::<NeonF16>(
            10_000.0,
            vec![1, 11],
            4,
            8
        );

        assert_eq!(cos.shape(), &[2, 1, 4, 8]);
        assert_eq!(sin.shape(), &[2, 1, 4, 8]);
        // Check first 8 values for sanity
        assert_approx_eq(
            &cos.data()[..8],
            &[0.54, 1.0, 1.0, 1.0, 0.54, 1.0, 1.0, 1.0]
        );
        assert_approx_eq(
            &sin.data()[..8],
            &[0.84, 0.1, 0.01, 0.0, 0.84, 0.1, 0.01, 0.0]
        );

        // Roughly check rows via mean
        assert_approx_eq(
            &cos.mean(1).data(),
            &[0.88, 0.64, 0.49, 0.57, 0.61, 0.80, 0.79, 0.57]
        );
        assert_approx_eq(
            &sin.mean(1).data(),
            &[0.24, 0.28, 0.12, -0.08, 0.00, 0.13, 0.38, 0.53]
        );
    }

    #[test]
    fn test_position_sequences() {
        let start_positions = vec![1, 11, 21];
        let pos_seqs = position_sequences(start_positions, 3);

        assert_eq!(pos_seqs.shape(), &[3, 3]);
        assert_eq!(
            pos_seqs.data(), 
            &[1.0, 2.0, 3.0, 11.0, 12.0, 13.0, 21.0, 22.0, 23.0]
        );
    }
}
