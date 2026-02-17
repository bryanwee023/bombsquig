use crate::tensor::{Tensor, kernels::Kernel};

pub struct Generator {
    weights: Tensor<f16>,
}

impl Generator {
    pub fn new(weights: Tensor<f16>) -> Self {
        Self { weights }
    }

    pub fn forward<K>(&self, input: Tensor<f16>) -> Vec<u32> where K: Kernel<f16> {
        let logits = input.matmul_broadcast::<K>(&self.weights);

        // Greedy sampling
        let greedy_max = |row: &[f16]| {
            let mut max_index = 0;
            let mut max_value = row[0];

            for (i, &value) in row.iter().enumerate().skip(1) {
                if value > max_value {
                    max_value = value;
                    max_index = i;
                }
            }

            max_index as f32
        };

        let sampled = logits.row_reduce(greedy_max);
        
        sampled.data()
            .iter()
            .map(|&x| x as u32)
            .collect()
    }
}

#[cfg(test)]
mod tests {

}
