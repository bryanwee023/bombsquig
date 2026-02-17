use crate::tensor::Tensor;

pub struct KVCache<T> {
    batch_size: usize,
    num_heads: usize,
    head_dim: usize,
    keys: Vec<Vec<Tensor<T>>>, // [batch, num_heads, seq_len, head_dim]
    values: Vec<Vec<Tensor<T>>>, // [batch, num_heads, seq_len, head_dim]
}

impl <T> KVCache<T> where T: Copy {
    pub fn new(batch_size: usize, num_heads: usize, head_dim: usize) -> Self {
        let mut keys = Vec::with_capacity(batch_size);
        let mut values = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            keys.push(Vec::with_capacity(num_heads));
            values.push(Vec::with_capacity(num_heads));
            for _ in 0..num_heads {
                keys[i].push(Tensor::with_shape(vec![0, head_dim]));
                values[i].push(Tensor::with_shape(vec![0, head_dim]));
            }
        }

        KVCache { batch_size, num_heads, head_dim, keys, values }
    }

    pub fn update(
        &mut self,
        k: Tensor<T>, // [batch, num_heads, seq_len, head_dim]
        v: Tensor<T>, // [batch, num_heads, seq_len, head_dim]
    ) -> (Tensor<T>, Tensor<T>) {
        // TODO: Assert shapes, batch size, num heads, head dim, etc.
        assert_eq!(k.shape().len(), 4);
        assert_eq!(v.shape().len(), 4);

        let seq_len = self.keys[0][0].shape()[0] + k.shape()[2];
        let seq_size = self.num_heads * seq_len * self.head_dim;

        let mut out_k_data = Vec::with_capacity(self.batch_size * seq_size);

        for i in 0..self.keys.len() {
            for j in 0..self.keys[i].len() {
                self.keys[i][j].extend_from(&k, vec![i, j]);
                out_k_data.extend_from_slice(self.keys[i][j].data());
            }
        }

        let out_k = Tensor::from_vec(
            out_k_data, 
            vec![self.batch_size, self.num_heads, seq_len, self.head_dim]
        );

        let mut out_v_data = Vec::with_capacity(self.batch_size * seq_size);

        for i in 0..self.values.len() {
            for j in 0..self.values[i].len() {
                self.values[i][j].extend_from(&v, vec![i, j]);
                out_v_data.extend_from_slice(self.values[i][j].data());
            }
        }

        let out_v = Tensor::from_vec(
            out_v_data, 
            vec![self.batch_size, self.num_heads, seq_len, self.head_dim]
        );

        (out_k, out_v)
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::Tensor;
    use crate::test_utils::*;

    use super::*;

    /// Interleaves two slices by a specified chunk size
    /// For example, interleave([a, a, b, b], [x, x, y, y], 2) -> [a, a, x, x, b, b, y, y]
    fn interleave<T>(a: &[T], b: &[T], by: usize) -> Vec<T> where T: Copy {
        a.chunks(by).zip(b.chunks(by))
            .flat_map(|(ca, cb)| ca.iter().chain(cb.iter()))
            .cloned()
            .collect()
    }

    #[test]
    fn test_update_one() {
        let k_data = generate_vec!(12, 0, f16);
        let k = Tensor::from_vec(k_data.clone(), vec![2, 2, 1, 3]);

        let v_data = generate_vec!(12, 20, f16);
        let v = Tensor::from_vec(v_data.clone(), vec![2, 2, 1, 3]);

        let mut cache = KVCache::new(2, 2, 3);

        let (out_k, out_v) = cache.update(k, v);

        assert_eq!(out_k.shape(), &[2, 2, 1, 3]);
        assert_eq!(out_v.shape(), &[2, 2, 1, 3]);

        assert_eq!(out_k.data(), k_data.as_slice());
        assert_eq!(out_v.data(), v_data.as_slice());
    }

    #[test]
    fn test_update_one_again() {
        let k1_data = generate_vec!(12, 0, f16);
        let k1 = Tensor::from_vec(k1_data.clone(),vec![2, 2, 1, 3]);

        let v1_data = generate_vec!(12, 100, f16);
        let v1 = Tensor::from_vec(v1_data.clone(), vec![2, 2, 1, 3]);

        let k2_data = generate_vec!(12, 200, f16);
        let k2 = Tensor::from_vec(k2_data.clone(), vec![2, 2, 1, 3]);

        let v2_data = generate_vec!(12, 300, f16);
        let v2 = Tensor::from_vec(v2_data.clone(), vec![2, 2, 1, 3]);

        let mut cache = KVCache::new(2, 2, 3);

        cache.update(k1, v1);

        let (out_k, out_v) = cache.update(k2, v2);

        assert_eq!(out_k.shape(), &[2, 2, 2, 3]);
        assert_eq!(out_v.shape(), &[2, 2, 2, 3]);

        assert_eq!(
            out_k.data(),
            interleave(k1_data.as_slice(), k2_data.as_slice(), 3).as_slice()
        );
        assert_eq!(
            out_v.data(),
            interleave(v1_data.as_slice(), v2_data.as_slice(), 3).as_slice()
        );
    }

    #[test]
    fn test_update_multiple() {
        let k_data = generate_vec!(24, 0, f16);
        let k = Tensor::from_vec(k_data.clone(), vec![2, 2, 2, 3]);

        let v_data = generate_vec!(24, 20, f16);
        let v = Tensor::from_vec(v_data.clone(), vec![2, 2, 2, 3]);
        let mut cache = KVCache::new(2, 2, 3);

        let (out_k, out_v) = cache.update(k, v);

        assert_eq!(out_k.shape(), &[2, 2, 2, 3]);
        assert_eq!(out_v.shape(), &[2, 2, 2, 3]);

        assert_eq!(out_k.data(), k_data.as_slice());
        assert_eq!(out_v.data(), v_data.as_slice());
    }

    #[test]
    fn test_update_multiple_again() {
        let k1_data = generate_vec!(24, 0, f16);
        let k1 = Tensor::from_vec(k1_data.clone(), vec![2, 2, 2, 3]);

        let v1_data = generate_vec!(24, 20, f16);
        let v1 = Tensor::from_vec(v1_data.clone(), vec![2, 2, 2, 3]);

        let k2_data = generate_vec!(24, 0, f16);
        let k2 = Tensor::from_vec(k2_data.clone(), vec![2, 2, 2, 3]);

        let v2_data = generate_vec!(24, 20, f16);
        let v2 = Tensor::from_vec(v2_data.clone(), vec![2, 2, 2, 3]);

        let mut cache = KVCache::new(2, 2, 3);

        cache.update(k1, v1);
        let (out_k, out_v) = cache.update(k2, v2);

        assert_eq!(out_k.shape(), &[2, 2, 4, 3]);
        assert_eq!(out_v.shape(), &[2, 2, 4, 3]);

        assert_eq!(
            out_k.data(),
            interleave(k1_data.as_slice(), k2_data.as_slice(), 6).as_slice()
        );
        assert_eq!(
            out_v.data(),
            interleave(v1_data.as_slice(), v2_data.as_slice(), 6).as_slice()
        );
    }
}