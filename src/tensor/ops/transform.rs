use crate::tensor::Tensor;

impl <T> Tensor<T> where T: Copy {
    pub fn unsqueeze(&mut self, dim: usize) {
        assert!(dim <= self.shape.len());
        self.shape.insert(dim, 1);
    }

    pub fn reshape(&mut self, new_shape: Vec<usize>) {
        let new_numel: usize = new_shape.iter().product();
        let old_numel: usize = self.shape.iter().product();
        assert_eq!(new_numel, old_numel);

        self.shape = new_shape;
    }

    // TODO: Optimize
    pub fn expand(&mut self, out_shape: Vec<usize>) {
        assert!(out_shape.len() == self.shape.len());
        for i in 0..out_shape.len() {
            assert!(out_shape[i] == self.shape[i] || self.shape[i] == 1);
        }

        let out_numel = out_shape.iter().product();

        let mut out_data = Vec::with_capacity(out_numel);
        unsafe { out_data.set_len(out_numel); }

        let in_strides = Self::row_major_strides(&self.shape);
        let out_strides = Self::row_major_strides(&out_shape);

        for out_linear in 0..out_data.len() {
            let mut rem = out_linear;
            let mut in_linear = 0;

            for j in 0..self.shape.len() {
                let idx = rem / out_strides[j];
                in_linear += (idx % self.shape[j]) * in_strides[j];

                rem %= out_strides[j];
            }

            out_data[out_linear] = self.data[in_linear];
        }

        self.data = out_data;
        self.shape = out_shape;
    }

    pub fn narrow(&self, dim: usize, at: usize) -> Tensor<T> {
        assert!(dim < self.shape.len());
        assert!(at < self.shape[dim]);

        let mut out_shape = self.shape.clone();
        out_shape.remove(dim);

        let mut out_data = Vec::with_capacity(self.data.len() / self.shape[dim]);

        let chunk_size = self.shape[dim + 1..].iter().product::<usize>();
        let offset_stride = chunk_size * self.shape[dim];

        let start = at * chunk_size;
        for offset in (start..self.data.len()).step_by(offset_stride) {
            out_data.extend_from_slice(&self.data[offset..offset + chunk_size]);
        }

        Tensor {
            data: out_data,
            shape: out_shape,
        }
    }

    // TODO: Move to rowwise ops?
    pub fn split(&self, widths: Vec<usize>) -> Vec<Tensor<T>> {
        assert_eq!(widths.iter().sum::<usize>(), self.shape[self.shape.len() - 1]);

        let last_dim = self.shape.len() - 1;
        let mut outputs: Vec<Tensor<T>> = widths.iter().map(
            |&width| {
                let mut shape = self.shape.clone();
                shape[last_dim] = width;

                Tensor { data: Vec::new(), shape }
            }
        ).collect();

        let mut i = 0;
        while i < self.data.len() {
            for j in 0..widths.len() {
                let width = widths[j];
                let output = &mut outputs[j];

                output.data.extend_from_slice(&self.data[i..i + width]);
                i += width;
            }
        }

        outputs
    }

    pub fn extend_from(&mut self, other: &Tensor<T>, at: Vec<usize>) {
        assert!(at.len() < other.shape.len());
        assert_eq!(self.shape[1..], other.shape[(at.len() + 1)..]);

        let strides = Self::row_major_strides(&other.shape);
        let mut start = 0;
        for (i, &idx) in at.iter().enumerate() {
            assert!(idx < other.shape[i]);
            start += idx * strides[i];
        }
        let end = start + strides[at.len() - 1];

        self.data.extend_from_slice(&other.data[start..end]);
        self.shape[0] += other.shape[at.len()];
    }

    pub fn append_from(&mut self, _other: &Tensor<T>, _at: Vec<usize>) {
        unimplemented!() // TODO
    }

    pub fn append(&mut self, other: &Tensor<T>) {
        assert_eq!(self.shape[1..], other.shape);

        self.data.extend_from_slice(&other.data);
        self.shape[0] += 1;
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        assert!(dim0 < self.shape.len() && dim1 < self.shape.len());

        let mut out_shape = self.shape.clone();
        out_shape[dim0] = self.shape[dim1];
        out_shape[dim1] = self.shape[dim0];

        let mut out_data = Vec::with_capacity(self.data.len());
        unsafe { out_data.set_len(self.data.len()); }

        let in_strides = Self::row_major_strides(&self.shape);
        let out_strides = Self::row_major_strides(&out_shape);

        for in_linear in 0..self.data.len() {
            let mut out_linear = 0;
            let mut rem = in_linear;

            for i in 0..self.shape.len() {
                let idx = rem / in_strides[i];

                let out_stride = match i {
                    _ if i == dim0 => out_strides[dim1],
                    _ if i == dim1 => out_strides[dim0],
                    _ => out_strides[i],
                };

                out_linear += idx * out_stride;
                rem %= in_strides[i];
            }

            out_data[out_linear] = self.data[in_linear];
        }

        Tensor {
            data: out_data,
            shape: out_shape,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_utils::generate_vec;

    use super::*;

    #[test]
    fn test_unsqueeze() {
        let mut t = Tensor::from_vec(
            vec![1, 2, 3, 4], 
            vec![2, 2]
        );

        t.unsqueeze(0);
        assert_eq!(t.shape(), &vec![1, 2, 2]);
        assert_eq!(t.data, vec![1, 2, 3, 4]);

        t.unsqueeze(2);
        assert_eq!(t.shape(), &vec![1, 2, 1, 2]);
        assert_eq!(t.data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_reshape() {
        let mut t = Tensor::from_vec(vec![1, 2, 3, 4], vec![4]);
        t.reshape(vec![2, 2]);

        assert_eq!(t.shape(), &vec![2, 2]);
        assert_eq!(t.data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_expand_1d() {
        let t_data = generate_vec!(16, 0, f32);
        let mut t = Tensor::from_vec(t_data.clone(), vec![2, 2, 1, 4]);

        t.expand(vec![2, 2, 3, 4]);

        assert_eq!(t.shape(), &vec![2, 2, 3, 4]);
        for i in 0..2 {
            for j in 0..2 {
                let old_offset = i * 8 + j * 4;
                let expected = &t_data[old_offset..old_offset + 4];
                for k in 0..3 {
                    let new_offset = i * 24 + j * 12 + k * 4;
                    assert_eq!(
                        &t.data[new_offset..new_offset + 4],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn test_expand_2d() {
        let t_data = generate_vec!(8, 0, f32);
        let mut t = Tensor::from_vec(t_data.clone(), vec![1, 2, 1, 4]);

        t.expand(vec![2, 2, 3, 4]);

        assert_eq!(t.shape(), &vec![2, 2, 3, 4]);

        for i in 0..2 {
            for j in 0..2 {
                let old_offset = j * 4;
                let expected = &t_data[old_offset..old_offset + 4];
                for k in 0..3 {
                    let new_offset = i * 24 + j * 12 + k * 4;
                    assert_eq!(
                        &t.data[new_offset..new_offset + 4],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn test_narrow_outer() {
        let t_data = generate_vec!(64, 0, f32);
        let t = Tensor::from_vec(t_data.clone(), vec![4, 4, 4]);

        let out = t.narrow(0, 1);
        assert_eq!(out.shape(), &vec![4, 4]);

        assert_eq!(out.data, &t_data[16..32]);
    }

    #[test]
    fn test_narrow_inner() {
        let t_data = generate_vec!(64, 0, f32);
        let t = Tensor::from_vec(t_data.clone(), vec![4, 4, 4]);

        let out = t.narrow(1, 1);
        assert_eq!(out.shape(), &vec![4, 4]);

        assert_eq!(out.data[0..4], t_data[4..8]);
        assert_eq!(out.data[4..8], t_data[20..24]);
        assert_eq!(out.data[8..12], t_data[36..40]);
        assert_eq!(out.data[12..16], t_data[52..56]);
    }


    #[test]
    fn test_split() {
        let t_data = generate_vec!(40, 0, f32);
        let t = Tensor::from_vec(t_data.clone(), vec![2, 2, 10]);

        let widths = vec![4, 3, 3];
        let outputs = t.split(widths.clone());
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].shape(), &vec![2, 2, 4]);
        assert_eq!(outputs[1].shape(), &vec![2, 2, 3]);
        assert_eq!(outputs[2].shape(), &vec![2, 2, 3]);

        // For each original row, check that the splits match the original data
        for i in 0..4 {
            let old_row = &t_data[i * 10..(i + 1) * 10];
            let mut old_offset = 0;
            for (idx, w) in widths.iter().enumerate() {
                let new_subrow = &outputs[idx].data[i * w..(i + 1) * w];
                assert_eq!(
                    new_subrow,
                    &old_row[old_offset..old_offset + w]
                );

                old_offset += w;
            }
        }
    }

    #[test]
    fn test_extend_from() {
        let a_vec = generate_vec!(24, 0, f32);
        let mut a = Tensor::from_vec(a_vec.clone(), vec![2, 3, 4]);

        let b_vec = generate_vec!(288, 1, f32);
        let b = Tensor::from_vec(b_vec.clone(), vec![2, 3, 4, 3, 4]);

        a.extend_from(&b, vec![1, 1]);

        assert_eq!(a.shape, vec![6, 3, 4]);
        assert_eq!(a.data[0..24], a_vec);
        assert_eq!(a.data[24..], b_vec[192..240]);
    }

    #[test]
    fn test_append_from() {
        // TODO: Implement
    }

    #[test]
    fn test_append() {
        let a_vec = generate_vec!(24, 0, f32);
        let mut a = Tensor::from_vec(a_vec.clone(), vec![2, 3, 4]);

        let b_vec = generate_vec!(12, 1, f32);
        let b = Tensor::from_vec(b_vec.clone(), vec![3, 4]);

        a.append(&b);

        assert_eq!(a.shape, vec![3, 3, 4]);
        assert_eq!(a.data[0..24], a_vec);
        assert_eq!(a.data[24..], b_vec);
    }

    #[test]
    fn test_transpose() {
        // TODO: Implement
    }
}