use crate::{
    dtypes::{Dtype, Float},
    tensor::Tensor
};
use rayon::prelude::*;

impl <T> Tensor<T> where T: Dtype {
    pub fn row_reduce_apply<U>(
        &mut self, 
        r: impl Fn(&[T]) -> U + Sync,
        a: impl Fn(T, U) -> T + Sync
    ) where U: Copy {
        assert!(self.shape.len() > 0);

        let row_size = self.shape[self.shape.len() - 1];

        self.data.par_chunks_mut(row_size)
            .for_each(|row| {
                let reduced = r(row);
                for i in 0..row.len() {
                    row[i] = a(row[i], reduced);
                }
            });
    }

    pub fn row_reduce<U>(
        &self, 
        r: impl Fn(&[T]) -> U + Sync
    ) -> Tensor<U> where U: Dtype {
        assert!(self.shape.len() > 0);

        let row_size = self.shape[self.shape.len() - 1];
        let out_shape = self.shape[..self.shape.len() - 1].to_vec();
        let out_numel = out_shape.iter().product();

        let mut out_data = Vec::with_capacity(out_numel);
        unsafe { out_data.set_len(out_numel); }

        self.data.par_chunks(row_size)
            .map(|row| r(row))
            .collect_into_vec(&mut out_data);

        Tensor {
            data: out_data,
            shape: out_shape,
        }
    }

    pub fn half_rotation(&self) -> Self {
        assert!(self.shape.len() > 0);

        let row_size = self.shape[self.shape.len() - 1];
        assert_eq!(row_size % 2, 0);

        let mut out_data = Vec::with_capacity(self.data.len());
        unsafe { out_data.set_len(self.data.len()); }

        out_data.par_chunks_mut(row_size)
            .enumerate()
            .for_each(|(idx, out_row)| {
                let in_row = &self.data[idx * row_size..(idx + 1) * row_size];

                out_row[row_size / 2..].copy_from_slice(&in_row[0..row_size / 2]);

                for j in 0..row_size / 2 {
                    out_row[j] = -in_row[(row_size / 2) + j];
                }
            });

        Tensor {
            data: out_data,
            shape: self.shape.clone(),
        }
    }

    // TODO: Move out of rowwise ops
    pub fn mean(&self, n_dim: usize) -> Self {
        assert!(n_dim <= self.shape.len());
        let out_shape = self.shape[..self.shape.len() - n_dim].to_vec();
        let out_numel = out_shape.iter().product();

        let mut out_data = Vec::with_capacity(out_numel);
        unsafe { out_data.set_len(out_numel); }
        
        let reducing_size = self.shape[self.shape.len() - n_dim..].iter().product::<usize>();
        self.data.par_chunks(reducing_size)
            .map(|chunk| {
                // TODO: Make prettier
                let mut sum = T::zero();
                let mut count = T::zero();
                for x in chunk {
                    sum = sum + *x;
                    count = count + T::one()
                }
                sum / count
            })
            .collect_into_vec(&mut out_data);

        Tensor {
            data: out_data,
            shape: out_shape,
        }
    }
}

impl <T> Tensor<T> where T: Float {
    // TODO: replace with generic row_reduce_apply?
    pub fn softmax(&self) -> Self {
        let mut out_data = Vec::with_capacity(self.data.len());
        unsafe { out_data.set_len(self.data.len()); }

        let last_dim = self.shape[self.shape.len() - 1];
        let batch_size = self.data.len() / last_dim;

        for i in 0..batch_size {
            // TODO: Parallelize?
            let offset = i * last_dim;
            let mut sum = T::zero();
            for j in 0..last_dim {
                sum = sum + self.data[offset + j].exp();
            }

            for j in 0..last_dim {
                out_data[offset + j] = self.data[offset + j].exp() / sum;
            }
        }

        Tensor {
            data: out_data,
            shape: self.shape.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_utils::generate_vec;

    use super::*;

    #[test]
    fn test_row_reduce_apply_mean() {
        let mut t: Tensor<i8> = Tensor {
            data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            shape: vec![2, 2, 3],
        };

        t.row_reduce_apply(
            |row| row.iter().sum::<i8>(),
            |x, sum| x / sum
        );

        assert_eq!(t.data, vec![
            1 / 6, 2 / 6, 3 / 6,
            4 / 15, 5 / 15, 6 / 15,
            7 / 24, 8 / 24, 9 / 24,
            10 / 33, 11 / 33, 12 / 33
        ]);
        assert_eq!(t.shape, vec![2, 2, 3]);
    }

    #[test]
    fn test_row_reduce_sum() {
        let t: Tensor<i8> = Tensor {
            data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            shape: vec![2, 2, 3],
        };

        let reduced = t.row_reduce(|row| row.iter().sum::<i8>());

        assert_eq!(reduced.data, vec![6, 15, 24, 33]);
        assert_eq!(reduced.shape, vec![2, 2]);
    }

    #[test]
    fn test_half_rotation() {
        let t_vec: Vec<f32> = generate_vec!(36, 0, f32);
        let t = Tensor::from_vec(t_vec.clone(), vec![2, 3, 6]);

        let t_rot = t.half_rotation();

        assert_eq!(t_rot.shape, vec![2, 3, 6]);
        for i in 0..6 {
            let offset = i * 6;
            for j in 0..3 {
                assert_eq!(t_rot.data[offset + j], -t_vec[offset + j + 3]);
                assert_eq!(t_rot.data[offset + j + 3], t_vec[offset + j]);
            }
        }
    }

    #[test]
    fn test_mean() {
        // TODO: Implement
    }
}