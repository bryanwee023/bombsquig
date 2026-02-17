use std::fmt::Display;

#[derive(Debug)]
pub struct Tensor<T> {
    pub(super) data: Vec<T>,
    pub(super) shape: Vec<usize>,
}

/// A tensor is a multi-dimensional array with elements of type `T`.
impl <T> Tensor<T> {
    pub fn with_shape(shape: Vec<usize>) -> Self {
        let numel = shape.iter().product();
        let mut data = Vec::with_capacity(numel);
        unsafe { data.set_len(numel); }

        Self { data, shape }
    }

    pub fn from_vec(data: Vec<T>, shape: Vec<usize>) -> Self {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        Self { data, shape }
    }

    pub fn shape(&self) -> &Vec<usize> {
        &self.shape
    }

    pub fn data(&self) -> &Vec<T> {
        &self.data
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub(super) fn row_major_strides(shape: &Vec<usize>) -> Vec<usize> {
        let mut strides = vec![0; shape.len()];
        let mut stride = 1;
        for i in (0..shape.len()).rev() {
            strides[i] = stride;
            stride *= shape[i];
        }
        strides
    }
}

impl <T> Display for Tensor<T> where T: Display {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor(shape={:?}, data=[", self.shape)?;

        let numel = self.numel();
        let display_len = std::cmp::min(numel, 4);

        for i in 0..display_len {
            write!(f, "{:.2}", self.data[i])?;
            if i != display_len - 1 {
                write!(f, ", ")?;
            }
        }

        if display_len < numel {
            write!(f, ", ...")?;
        }

        write!(f, "])")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_with_shape() {
        let t: Tensor<f32> = Tensor::with_shape(vec![1, 2, 3, 4]);
        assert_eq!(t.shape(), &vec![1, 2, 3, 4]);
        assert_eq!(t.data.len(), 24);
    }

    #[test]
    fn test_from_vec() {
        let data = vec![1.0f32; 24];
        let t = Tensor::from_vec(data, vec![1, 2, 3, 4]);
        assert_eq!(t.shape(), &vec![1, 2, 3, 4]);
        assert_eq!(t.data.len(), 24);
    }
}