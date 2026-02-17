pub type TensorType = u32;

pub const TENSOR_TYPE_F32: TensorType = 0;
pub const TENSOR_TYPE_F16: TensorType = 1;

#[inline(always)]
pub fn is_tensor_type(ty: TensorType) -> bool {
    ty <= TENSOR_TYPE_F16
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub shape: Vec<usize>,
    pub ty: TensorType,
    pub offset: u64,
}

pub trait TensorSerializable where Self: Sized {
    fn size() -> usize;
    fn as_code() -> TensorType;
}

macro_rules! impl_tensor_serializable {
    ($type:ty, $size:expr, $code:expr) => {
        impl TensorSerializable for $type {
            fn size() -> usize { $size }
            fn as_code() -> TensorType { $code }
        }
    };
}

impl_tensor_serializable!(f32, 4, TENSOR_TYPE_F32);
impl_tensor_serializable!(f16, 2, TENSOR_TYPE_F16);