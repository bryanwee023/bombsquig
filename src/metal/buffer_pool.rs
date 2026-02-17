use std::collections::HashMap;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLResource};

use crate::metal::{context::Context, types::BufferStorageType};

pub struct BufferPool {
    buffers: HashMap<
        (usize, BufferStorageType),
        Vec<Retained<ProtocolObject<dyn MTLBuffer>>>
    >,
}

impl BufferPool {
    pub fn new() -> Self {
        BufferPool { buffers: HashMap::new() }
    }

    pub fn get(
        &mut self,
        num_bytes: usize,
        storage_type: BufferStorageType
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let buffer_key = (num_bytes, storage_type);
        let buffer_vec = self.buffers.entry(buffer_key).or_insert_with(Vec::new);

        buffer_vec.pop().unwrap_or_else(|| {
            let context = Context::default();
            context.make_buffer(num_bytes, storage_type)
    })
    }

    pub fn put(
        &mut self,
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    ) {
        let num_bytes = buffer.length();
        let storage_type = BufferStorageType::from_options(buffer.resourceOptions());

        let buffer_key = (num_bytes, storage_type);
        let buffer_vec = self.buffers.entry(buffer_key).or_insert_with(Vec::new);

        buffer_vec.push(buffer);
    }

    pub fn clear(&mut self) {
        self.buffers.clear();
    }
}