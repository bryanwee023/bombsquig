// TODO: Visibility
pub mod tensor;

mod ops {
    mod pointwise;
    mod rowwise;
    mod transform;
    mod matmul;
}

pub mod kernels;
pub use tensor::Tensor;
