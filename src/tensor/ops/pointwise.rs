use crate::{
    dtypes::Dtype,
    tensor::Tensor
};

impl <T> Tensor<T> where T: Copy {
    pub fn map<U>(&self, f: impl Fn(&T) -> U) -> Tensor<U> {
        let out_data: Vec<U> = self.data.iter().map(|x| f(x)).collect();
        Tensor {
            data: out_data,
            shape: self.shape.clone(),
        }
    }
}

impl <T> Tensor<T> where T: Dtype {
    pub fn scale(&self, factor: T) -> Self {
        // TODO: Rayon + Neon?
        let out_data: Vec<T> = self.data.iter()
            .map(|&x| x * factor).collect();

        Tensor {
            data: out_data,
            shape: self.shape.clone(),
        }
    }

    pub fn add(&self, rhs: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape, rhs.shape);

        let mut res = Tensor {
            data: Vec::with_capacity(self.data.len()),
            shape: self.shape.clone(),
        };

        unsafe { res.data.set_len(self.data.len()); }

        // TODO: Rayon + Neon?
        for i in 0..self.data.len() {
            res.data[i] = self.data[i] + rhs.data[i];
        }

        res
    }

    // TODO: Make in-place?
    pub fn add_broadcast(&self, rhs: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.len(), rhs.shape.len());

        let mut batch_size = 1;
        for i in 0..rhs.shape.len() {
            assert!(self.shape[i] == rhs.shape[i] || rhs.shape[i] == 1);
            batch_size = if self.shape[i] == rhs.shape[i] {
                batch_size * self.shape[i]
            } else {
                1
            }
        }

        let out_shape = self.shape.clone();
        let mut out_data = Vec::with_capacity(self.data.len());
        unsafe { out_data.set_len(self.data.len()); }

        let in_strides = Self::row_major_strides(&self.shape);
        let rhs_strides = Self::row_major_strides(&rhs.shape);

        // TODO: Rayon?
        for i in (0..self.data.len()).step_by(batch_size) {
            let mut r_linear = 0;
            let mut rem = i;

            for j in 0..rhs.shape.len() {
                let idx = rem / in_strides[j];
                r_linear += (idx % rhs.shape[j]) * rhs_strides[j];
                rem %= in_strides[j];
            }

            // TODO: Neon?
            for b in 0..batch_size {
                out_data[i + b] = self.data[i + b] + rhs.data[r_linear + b];
            }
        }


        Tensor { data: out_data, shape: out_shape }
    }

    pub fn mul(&self, rhs: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape, rhs.shape);

        let mut res = Tensor {
            data: Vec::with_capacity(self.data.len()),
            shape: self.shape.clone(),
        };

        unsafe { res.data.set_len(self.data.len()); }

        // TODO: Rayon + Neon?
        for i in 0..self.data.len() {
            res.data[i] = self.data[i] * rhs.data[i];
        }

        res
    }

    // TODO: Make in-place?
    pub fn mul_broadcast(&self, rhs: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.len(), rhs.shape.len());

        let mut batch_size = 1;
        for i in 0..rhs.shape.len() {
            assert!(self.shape[i] == rhs.shape[i] || rhs.shape[i] == 1);
            batch_size = if self.shape[i] == rhs.shape[i] {
                batch_size * self.shape[i]
            } else {
                1
            }
        }

        let out_shape = self.shape.clone();
        let mut out_data = Vec::with_capacity(self.data.len());
        unsafe { out_data.set_len(self.data.len()); }

        let in_strides = Self::row_major_strides(&self.shape);
        let rhs_strides = Self::row_major_strides(&rhs.shape);

        // TODO: Rayon?
        for i in (0..self.data.len()).step_by(batch_size) {
            let mut r_linear = 0;
            let mut rem = i;

            for j in 0..rhs.shape.len() {
                let idx = rem / in_strides[j];
                r_linear += (idx % rhs.shape[j]) * rhs_strides[j];
                rem %= in_strides[j];
            }

            // TODO: Neon?
            for b in 0..batch_size {
                out_data[i + b] = self.data[i + b] * rhs.data[r_linear + b];
            }
        }

        Tensor { data: out_data, shape: out_shape }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_utils::generate_vec;

    #[test]
    fn test_add_broadcast() {
        let a = Tensor::from_vec(
            generate_vec!(48, 0, f32),
            vec![2, 2, 3, 4]
        );

        let b = Tensor::from_vec(
            generate_vec!(8, 1, f32),
            vec![1, 2, 1, 4]
        );

        let c = a.add_broadcast(&b);

        assert_eq!(c.shape, vec![2, 2, 3, 4]);
        for idx in 0..a.data.len() {
            let i = (idx / 12) % 2;
            let j = idx % 4;

            let r_linear = i * 4 + j;

            assert_eq!(c.data[idx], a.data[idx] + b.data[r_linear]);
        }
    }

    #[test]
    fn test_mul_broadcast() {
        let a = Tensor::from_vec(
            generate_vec!(48, 0, f32),
            vec![2, 2, 3, 4]
        );

        let b = Tensor::from_vec(
            generate_vec!(8, 1, f32),
            vec![1, 2, 1, 4]
        );

        let c = a.mul_broadcast(&b);

        assert_eq!(c.shape, vec![2, 2, 3, 4]);
        for idx in 0..a.data.len() {
            let i = (idx / 12) % 2;
            let j = idx % 4;

            let r_linear = i * 4 + j;

            assert_eq!(c.data[idx], a.data[idx] * b.data[r_linear]);
        }
    }
}