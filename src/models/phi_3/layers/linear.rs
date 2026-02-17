use objc2::rc::Retained;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};
use objc2_metal_performance_shaders::MPSMatrix;

use crate::tensor::Tensor;
use crate::metal::{
    buffer_pool::BufferPool,
    context::Context,
    types::BufferStorageType,
    utils::{encode_buffer_copy, encode_matmul, make_matrix}
};

pub struct Linear {
    weights: Retained<MPSMatrix>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    pub fn new(
        weights: Tensor<f16>
    ) -> Self {
        assert_eq!(weights.shape().len(), 2);

        let rows = weights.shape()[0];
        let columns = weights.shape()[1];

        let context = Context::default();
        let num_bytes = size_of::<f16>() * weights.data().len();
        let stage = context.make_buffer(
            num_bytes,
            BufferStorageType::Upload
        );

        let private = context.make_buffer(
            num_bytes,
            BufferStorageType::Private
        );

        let dst = stage.contents().as_ptr() as *mut f16;
        unsafe {
            dst.copy_from_nonoverlapping(weights.data().as_ptr(), weights.data().len());
        }

        let cmd_buffer = context.command_queue.commandBuffer()
            .expect("Failed to create command buffer");

        encode_buffer_copy(&cmd_buffer, &stage, &private);
        cmd_buffer.commit();
        cmd_buffer.waitUntilCompleted();

        let weights = make_matrix::<f16>(
            &private,
            rows,
            columns,
        );

        Self { weights, in_features: rows, out_features: columns }
    }

    pub fn forward(
        &self,
        input: Tensor<f16>,
        buffer_pool: &mut BufferPool,
    ) -> Tensor<f16> {
        let shape = input.shape();

        assert!(shape.len() >= 2);
        assert_eq!(shape[shape.len() - 1], self.in_features);

        let mut out_shape = shape[..shape.len() - 1].to_vec();
        out_shape.push(self.out_features);

        let mut out_data = vec![0.0f16; out_shape.iter().product()];

        let rows = shape[shape.len() - 2];
        let in_stride = rows * self.in_features;
        let out_stride = rows * self.out_features;
        let num_batches: usize = input.numel() / in_stride;

        for bi in 0..num_batches {
            let in_slice = &input.data()[bi * in_stride..(bi + 1) * in_stride];
            let out_slice = &mut out_data[bi * out_stride..(bi + 1) * out_stride];

            self.project(in_slice, out_slice, buffer_pool);
        }

        Tensor::from_vec(out_data, out_shape)
    }

    fn project(
        &self,
        input: &[f16],
        output: &mut [f16],
        buffer_pool: &mut BufferPool
    ) {
        debug_assert_eq!(input.len() % self.in_features, 0);

        let rows = input.len() / self.in_features;
        let in_stage = buffer_pool.get(
            size_of::<f16>() * input.len(),
            BufferStorageType::Upload
        );

        let in_private = buffer_pool.get(
            size_of::<f16>() * input.len(),
            BufferStorageType::Private
        );

        let out_stage = buffer_pool.get(
            size_of::<f16>() * output.len(),
            BufferStorageType::Readback
        );

        let out_private = buffer_pool.get(
            size_of::<f16>() * output.len(),
            BufferStorageType::Private
        );

        let in_mat = make_matrix::<f16>(
            &in_private,
            rows,
            self.in_features
        );

        let out_mat = make_matrix::<f16>(
            &out_private,
            rows,
            self.out_features
        );

        let dst = in_stage.contents().as_ptr() as *mut f16;
        unsafe {
            dst.copy_from_nonoverlapping(input.as_ptr(), input.len());
        }

        let context = Context::default();
        let cmd_buffer = context.command_queue.commandBuffer()
            .expect("Failed to create command buffer");

        encode_buffer_copy(&cmd_buffer, &in_stage, &in_private);
        encode_matmul(
            &context,
            &cmd_buffer,
            &in_mat,
            &self.weights,
            &out_mat,
            rows, self.in_features, self.out_features
        );
        encode_buffer_copy(&cmd_buffer, &out_private, &out_stage);

        cmd_buffer.commit();
        cmd_buffer.waitUntilCompleted();

        let out_ptr = out_stage.contents().as_ptr() as *const f16;
        unsafe {
            output.copy_from_slice(std::slice::from_raw_parts(out_ptr, output.len()));
        }

        buffer_pool.put(in_stage);
        buffer_pool.put(in_private);
        buffer_pool.put(out_stage);
        buffer_pool.put(out_private);
    }
}

#[cfg(test)]
mod tests {
    use crate::test_utils::{
        assert_approx_eq,
        generate_vec,
        naive_matmul
    };
    use super::*;
    #[test]
    fn test_linear_forward_f16() {
        let rows = 256;
        let in_features = 128;
        let out_features = 512;

        let w_data = generate_vec!(in_features * out_features, 0, f16);
        let w = Tensor::from_vec(w_data.clone(), vec![in_features, out_features]);

        let linear = Linear::new(w);

        let input_data = generate_vec!(4 * rows * in_features, 1, f16);
        let input = Tensor::from_vec(input_data.clone(), vec![2, 2, rows, in_features]);

        let mut buffer_pool = BufferPool::new();
        let output = linear.forward(input, &mut buffer_pool);

        assert_eq!(output.shape(), &[2, 2, rows, out_features]);

        let in_stride = rows * in_features;
        let out_stride = rows * out_features;

        for bi in 0..4 {
            let input_slice = &input_data[bi * in_stride..(bi + 1) * in_stride];
            let output_slice = &output.data()[bi * out_stride..(bi + 1) * out_stride];

            let expected = naive_matmul(
                input_slice,
                &w_data,
                rows,
                in_features,
                out_features
            );

            assert_approx_eq(output_slice, &expected);
        }
    }
}