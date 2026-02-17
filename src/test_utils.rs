use std::fmt::Display;
use crate::dtypes::Float;

/// Generate a vector of length `len` with values determined by `seed`.
/// Values are in the range [-10.0, 10.0], and generated deterministically based on the seed.
/// 
/// # Example
/// ```ignore
/// let vec: Vec<f32> = generate_vec!(10, 42, f32);
/// ```
macro_rules! generate_vec {
    ($len:expr, $seed:expr, $type:ty) => {{
        ($seed..($seed + $len as usize))
            .map(|i| ((i as i32 % 30) - 15) as $type / 3.0)
            .collect::<Vec<$type>>()
    }};
}

/// Generate a vector of length `len` with values determined by `seed`.
/// Values are in the range [-1.0, 1.0], and generated deterministically based on the seed.
/// 
/// # Example
/// ```ignore
/// let vec: Vec<f32> = generate_little_vec!(10, 42, f32);
/// ```
macro_rules! generate_little_vec {
    ($len:expr, $seed:expr, $type:ty) => {{
        ($seed..($seed + $len as usize))
            .map(|i| ((i as i32 % 30) - 15) as $type / 30.0)
            .collect::<Vec<$type>>()
    }};
}

/// Generate a tensor of shape `shape` with values determined by `seed`.
/// Values are in the range [-10.0, 10.0], and generated deterministically based on the seed.
/// 
/// # Example
/// ```ignore
/// let tensor: Tensor<f32> = generate_tensor!(vec![2, 3], 42, f32);
/// ```
macro_rules! generate_tensor {
    ($shape:expr, $seed:expr, $type:ty) => {{
        // TODO: Remove the needed vec! expression in shape
        // e.g., Support generate_tenso!([1, 2, 3], 42, f16) directly
        Tensor::from_vec(
            generate_vec!($shape.iter().product::<usize>(), $seed, $type),
            $shape
        )
    }};
}

/// Generate a tensor of shape `shape` with values determined by `seed`.
/// Values are in the range [-1.0, 1.0], and generated deterministically based on the seed.
/// 
/// # Example
/// ```ignore
/// let tensor: Tensor<f32> = generate_little_tensor!(vec![2, 3], 42, f32);
/// ```
macro_rules! generate_little_tensor {
    ($shape:expr, $seed:expr, $type:ty) => {{
        // TODO: Remove the needed vec! expression in shape
        // e.g., Support generate_tenso!([1, 2, 3], 42, f16) directly
        Tensor::from_vec(
            generate_little_vec!($shape.iter().product::<usize>(), $seed, $type),
            $shape
        )
    }};
}

pub(crate) use generate_vec;
pub(crate) use generate_little_vec;
pub(crate) use generate_tensor;
pub(crate) use generate_little_tensor;

/// Naive implementation of matrix multiplication for testing purposes.
pub fn naive_matmul<T: Float>(
    a: &[T], b: &[T],
    m: usize, k: usize, n: usize
) -> Vec<T> {
    let mut expected = vec![T::zero(); m * n];

    for m0 in 0..m {
        for n0 in 0..n {
            let mut sum = T::zero();
            for p in 0..k {
                sum = sum + (a[m0 * k + p] * b[p * n + n0]);
            }
            expected[m0 * n + n0] = sum;
        }
    }

    expected
}

/// Trait to provide relative and absolute tolerances for approximate equality checks.
pub trait Tol {
    fn rtol() -> Self;
    fn atol() -> Self;
}

macro_rules! impl_tol {
    ($type:ty, $rtol:expr, $atol:expr) => {
        impl Tol for $type {
            fn rtol() -> Self { $rtol }
            fn atol() -> Self { $atol }
        }
    };
}

impl_tol!(f16, 5e-2, 1e-1);
impl_tol!(f32, 1e-3, 1e-5);

/// Assert that two slices are approximately equal within given tolerances.
/// Tolerances are defined by the `Tol` trait implemented for the type `T`.
pub fn assert_approx_eq<T>(actual: &[T], expected: &[T]) -> bool
where 
    T: Float + Display + Tol
{
    assert_eq!(actual.len(), expected.len(), "unequal lengths");

    for i in 0..actual.len() {
        let diff = (actual[i] - expected[i]).abs();

        if diff > T::atol() + T::rtol() * expected[i].abs() {
            panic!(
                "left ~= right failed\n  left: {:}\n  right: {:}\n",
                actual[i], expected[i]
            );
        }
    }

    true
}