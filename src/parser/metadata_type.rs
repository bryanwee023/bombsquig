use crate::errors::{ModelError, Result};

pub type MetadataType = u32;

pub const METADATA_TYPE_U8: MetadataType = 0;
pub const METADATA_TYPE_I8: MetadataType = 1;
pub const METADATA_TYPE_U16: MetadataType = 2;
pub const METADATA_TYPE_I16: MetadataType = 3;
pub const METADATA_TYPE_U32: MetadataType = 4;
pub const METADATA_TYPE_I32: MetadataType = 5;
pub const METADATA_TYPE_F32: MetadataType = 6;
pub const METADATA_TYPE_BOOL: MetadataType = 7;
pub const METADATA_TYPE_STRING: MetadataType = 8;
pub const METADATA_TYPE_ARRAY: MetadataType = 9;
pub const METADATA_TYPE_U64: MetadataType = 10;
pub const METADATA_TYPE_I64: MetadataType = 11;
pub const METADATA_TYPE_F64: MetadataType = 12;

#[inline(always)]
pub fn is_metadata_type(ty: MetadataType) -> bool {
    ty <= METADATA_TYPE_F64
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array { elem_type: MetadataType, items: Vec<MetadataValue> },
}

pub trait MetadataSerializable {
    fn unwrap(value: MetadataValue) -> Result<Self> where Self: Sized;
    fn as_code() -> MetadataType;
}

macro_rules! impl_unwrap {
    ($type:ty, $variant:ident, $code:expr) => {
        impl MetadataSerializable for $type {
            fn unwrap(value: MetadataValue) -> Result<Self> {
                match value {
                    MetadataValue::$variant(v) => Ok(v),
                    _ => Err(ModelError::GGUFError("type mismatch".into()))
                }
            }

            fn as_code() -> MetadataType { $code }
        }
    };
}

impl_unwrap!(i8, I8, METADATA_TYPE_I8);
impl_unwrap!(u8, U8, METADATA_TYPE_U8);
impl_unwrap!(u16, U16, METADATA_TYPE_U16);
impl_unwrap!(i16, I16, METADATA_TYPE_I16);
impl_unwrap!(u32, U32, METADATA_TYPE_U32);
impl_unwrap!(i32, I32, METADATA_TYPE_I32);
impl_unwrap!(u64, U64, METADATA_TYPE_U64);
impl_unwrap!(i64, I64, METADATA_TYPE_I64);
impl_unwrap!(f32, F32, METADATA_TYPE_F32);
impl_unwrap!(f64, F64, METADATA_TYPE_F64);
impl_unwrap!(bool, Bool, METADATA_TYPE_BOOL);
impl_unwrap!(String, String, METADATA_TYPE_STRING);

impl<T> MetadataSerializable for Vec<T> where T: MetadataSerializable {
    fn unwrap(value: MetadataValue) -> Result<Self> {
        // Panic if not an array
        let (elem_type, items) = match value {
            MetadataValue::Array { elem_type, items } => (elem_type, items),
            _ => return Err(ModelError::GGUFError("type mismatch".into()))
        };

        if elem_type != T::as_code() {
            return Err(ModelError::GGUFError("type mismatch".into()));
        }

        let mut result = Vec::with_capacity(items.len());
        for item in items {
            result.push(T::unwrap(item)?);
        }
        Ok(result)
    }

    fn as_code() -> MetadataType { METADATA_TYPE_ARRAY }
}