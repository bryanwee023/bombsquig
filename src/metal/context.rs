use std::sync::OnceLock;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

use crate::metal::types::BufferStorageType;


pub struct Context {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

static DEFAULT_CONTEXT: OnceLock<Context> = OnceLock::new();

impl Context {
    pub fn default() -> &'static Self {
        DEFAULT_CONTEXT.get_or_init(|| {
            let device: Retained<ProtocolObject<dyn MTLDevice>> =
                MTLCreateSystemDefaultDevice().expect("Failed to get Metal device");
            let command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>> =
                device.newCommandQueue().expect("Failed to create command queue");

            Context { device, command_queue }
        })
    }

    pub fn make_buffer(
        &self,
        num_bytes: usize,
        storage_type: BufferStorageType
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let options = storage_type.as_options();

        self.device.newBufferWithLength_options(num_bytes, options)
            .expect("Failed to create buffer")
    }
}