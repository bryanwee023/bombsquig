use crate::tensor::Tensor;

pub struct Embedder {
    embeddings: Tensor<f16>,
}

impl Embedder {
    pub fn new(embeddings: Tensor<f16>) -> Self {
        Self { embeddings }
    }

    pub fn forward(&self, input: Vec<Vec<u32>>) -> Tensor<f16> {
        let embed_len = self.embeddings.shape()[1];
        let batch_size = input.len();
        let seq_len = input[0].len();
        let mut embeddings = Vec::with_capacity(batch_size * seq_len * embed_len);

        for batch in input {
            for token_id in batch {
                let start = token_id as usize * embed_len;
                let end = start + embed_len;
                embeddings.extend_from_slice(&self.embeddings.data()[start..end]);
            }
        }

        Tensor::from_vec(embeddings, vec![batch_size, seq_len, embed_len])
    }
}

#[cfg(test)]
mod tests {

}
