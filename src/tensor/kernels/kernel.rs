pub trait Kernel<T> {
    fn gemm(
        a: &[T], b: &[T], c: &mut [T],
        m: usize, k: usize, n: usize
    );
}