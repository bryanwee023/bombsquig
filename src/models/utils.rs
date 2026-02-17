use crate::{dtypes::Float, tensor::Tensor};

pub fn causal_mask<T>(
    batch_size: usize,
    q_len: usize,
    k_len: usize
) -> Tensor<T> where T: Float {
    let numel = batch_size * q_len * k_len;
    let mut data = Vec::with_capacity(numel);
    unsafe { data.set_len(numel); }

    for b in 0..batch_size {
        for i in 0..q_len {
            for j in 0..k_len {
                data[b * q_len * k_len + i * k_len + j] = if j <= i { T::zero() } else { T::neg_inf() };
            }
        }
    }

    Tensor::from_vec(data, vec![batch_size, q_len, k_len])
}