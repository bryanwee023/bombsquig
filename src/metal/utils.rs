use objc2::{AnyThread, rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder};
use objc2_metal_performance_shaders::{MPSMatrix, MPSMatrixDescriptor, MPSMatrixMultiplication};

use crate::metal::{
    context::Context,
    types::MetalDType
};

pub fn make_matrix<T>(
    buffer: &Retained<ProtocolObject<dyn MTLBuffer>>,
    rows: usize,
    columns: usize
) -> Retained<MPSMatrix> where T: MetalDType {
    let descriptor = unsafe {
        MPSMatrixDescriptor::matrixDescriptorWithRows_columns_rowBytes_dataType(
            rows,
            columns,
            size_of::<T>() * columns,
            T::MPS_DATA_TYPE,
        )
    };

    unsafe {
        MPSMatrix::initWithBuffer_descriptor(
            MPSMatrix::alloc(),
            buffer,
            &descriptor,
        )
    }
}

pub fn encode_buffer_copy(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLBuffer>,
    dest: &ProtocolObject<dyn MTLBuffer>,
) {
    unsafe {
        let blit = command_buffer.blitCommandEncoder()
            .expect("Failed to create blit encoder");
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            src,
            0,
            dest,
            0,
            src.length(),
        );
        blit.endEncoding();
    }
}

pub fn encode_matmul(
    context: &Context,
    cmd_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    lhs: &Retained<MPSMatrix>,
    rhs: &Retained<MPSMatrix>,
    out: &Retained<MPSMatrix>,
    m: usize, k: usize, n: usize
) {
    let alloc = MPSMatrixMultiplication::alloc();
    unsafe {
        let mm = MPSMatrixMultiplication::initWithDevice_resultRows_resultColumns_interiorColumns(
            alloc,
            &context.device,
            m,
            n,
            k,
        );

        mm.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix(
            cmd_buffer, 
            lhs,
            rhs,
            out
        );
    }
}
