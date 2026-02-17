use tokenizers::Tokenizer;

use crate::{
    errors::{ModelError, Result},
    parser::gguf_reader::GgufReader
};

pub struct Phi3Tokenizer {
    tok: Tokenizer
}

impl Phi3Tokenizer {
    pub fn from_json_file(path: &str) -> Result<Self> {
        let tok = Tokenizer::from_file(path)
            .map_err(|_| ModelError::JSONError("failed to load json".into()))?;

        Ok(Self { tok })
    }

    pub fn _from(_gguf: &GgufReader) -> Result<Self> {
        // TODO: Implement
        unimplemented!()
    }

    pub fn encode(&self, input: String) -> Vec<u32> {
        self.tok.encode(input, true).unwrap().get_ids().to_vec()
    }

    pub fn decode(&self, token: u32) -> String {
        self.tok.id_to_token(token).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer_from_json() {
        let path = "models/Phi-3-mini-4k-instruct-tokenizer.json";
        let tokenizer = Phi3Tokenizer::from_json_file(path).unwrap();

        let input = "Hello, world!";
        let encoding = tokenizer.tok.encode(input, true).unwrap();

        assert_eq!(encoding.get_tokens(), vec!["▁Hello", ",", "▁world", "!"]);
        assert_eq!(encoding.get_ids(), vec![15043, 29892, 3186, 29991]);
    }
}