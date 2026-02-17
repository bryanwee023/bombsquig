use objc2_metal::MTLResourceOptions;
use objc2_metal_performance_shaders::MPSDataType;

use crate::dtypes::Dtype;

pub trait MetalDType: Dtype {
    const MPS_DATA_TYPE: MPSDataType;
}

macro_rules! impl_metal_dtype {
    ($type: ty, $mps_type:expr) => {
        impl MetalDType for $type {
            const MPS_DATA_TYPE: MPSDataType = $mps_type;
        }
    };
}

impl_metal_dtype!(f16, MPSDataType::Float16);
impl_metal_dtype!(f32, MPSDataType::Float32);



#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
pub enum BufferStorageType {
    Upload,
    Readback,
    Private,
}

impl BufferStorageType {
    pub fn as_options(&self) -> MTLResourceOptions {
        match self {
            BufferStorageType::Upload => {
                MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeWriteCombined
            }
            BufferStorageType::Readback => {
                MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeDefaultCache
            }
            BufferStorageType::Private => {
                MTLResourceOptions::StorageModePrivate
            }
        }
    }

    pub fn from_options(options: MTLResourceOptions) -> Self {
        if options.contains(MTLResourceOptions::StorageModePrivate) {
            return BufferStorageType::Private;
        }

        if !options.contains(MTLResourceOptions::StorageModeShared) {
            panic!("Unsupported MTLResourceOptions: {:?}", options);
        }

        if options.contains(MTLResourceOptions::CPUCacheModeWriteCombined) {
            BufferStorageType::Upload
        } else if options.contains(MTLResourceOptions::CPUCacheModeDefaultCache) {
            BufferStorageType::Readback
        } else {
            panic!("Unsupported MTLResourceOptions: {:?}", options);
        }
    }
}