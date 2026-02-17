use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::io::Seek;
use std::os::unix::fs::FileExt;
use std::slice::from_raw_parts_mut;

use crate::errors::ModelError;
use crate::errors::Result;
use crate::tensor::Tensor;
use crate::parser::metadata_type::*;
use crate::parser::tensor_type::*;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

pub struct GgufReader {
    file: File,
    version: u32,
    n_tensors: u64,
    n_kv: u64,
    metadata: HashMap<String, MetadataValue>,
    tensors: HashMap<String, TensorInfo>,
    tensor_table: u64,
    tensor_data_base: u64,
}

impl GgufReader {
    pub fn new(file_path: &str) -> Result<Self> {
        let file = File::open(file_path)
            .map_err(|_| ModelError::GGUFError("failed to open gguf".into()))?;

        let mut gguf = Self {
            file: file,
            version: 0,
            n_tensors: 0,
            n_kv: 0,
            metadata: HashMap::new(),
            tensors: HashMap::new(),
            tensor_table: 0,
            tensor_data_base: 0,
        };

        gguf.initialize()?;

        Ok(gguf)
    }

    fn initialize(&mut self) -> Result<()> {
        let magic = self.read_bytes(4);
        if magic != GGUF_MAGIC {
            return Err(ModelError::GGUFError("invalid file".into()));
        }

        self.version = self.read_u32();
        self.n_tensors = self.read_u64();
        self.n_kv = self.read_u64();

        // Read KV metadata table
        for _ in 0..self.n_kv {
            let k = self.read_string();

            let ty = self.read_u32();
            let v = self.read_value(ty);

            self.metadata.insert(k, v);
        }

        // Read tensor table
        self.tensor_table = self.file.stream_position().unwrap();
        for _ in 0..self.n_tensors {
            let name = self.read_string();
            let n_dims = self.read_u32() as usize;
            let mut shape = Vec::with_capacity(n_dims);
            unsafe { shape.set_len(n_dims); }
            for i in (0..n_dims).rev() {
                shape[i] = self.read_u64() as usize;
            }
            let ty = self.read_u32();
            let offset = self.read_u64();

            self.tensors.insert(name, TensorInfo { shape, ty, offset });
        }

        let mut pos = self.file.stream_position().unwrap();
        if pos % GGUF_DEFAULT_ALIGNMENT != 0 {
            pos += GGUF_DEFAULT_ALIGNMENT - (pos % GGUF_DEFAULT_ALIGNMENT);
        }

        self.tensor_data_base = pos;

        Ok(())
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn n_tensors(&self) -> u64 {
        self.n_tensors
    }

    pub fn n_kv(&self) -> u64 {
        self.n_kv
    }

    pub fn metadata_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.metadata.keys()
            .cloned()
            .collect();
        keys.sort();
        
        keys
    }

    pub fn get_metadata<T>(&self, key: &str) -> Result<T> where T: MetadataSerializable {
        let value = self.metadata.get(key).ok_or_else(|| {
            ModelError::GGUFError(format!("metadata not found {}", key))
        })?;

        let value_unwrapped = T::unwrap(value.clone())?;
        Ok(value_unwrapped)
    }

    pub fn tensor_infos(&self) -> Vec<(String, TensorInfo)> {
        let mut infos: Vec<(String, TensorInfo)> =  self.tensors.iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        infos.sort_by(|a, b| a.0.cmp(&b.0));
        infos
    }

    pub fn get_tensor<T>(&self, name: &str) -> Result<Tensor<T>> where T: TensorSerializable {
        let tensor_info = self.tensors.get(name).ok_or_else(
            || ModelError::GGUFError(format!("tensor not found {}", name))
        )?;

        if tensor_info.ty != T::as_code() {
            return Err(ModelError::GGUFError(format!("tensor type mismatch {}", name)));
        }

        let data_offset = self.tensor_data_base + tensor_info.offset;
        let shape = tensor_info.shape.clone();
        let numel: usize = tensor_info.shape.iter().product();

        let mut data = Vec::with_capacity(numel);
        unsafe { data.set_len( numel ); }

        let dst = unsafe {
            from_raw_parts_mut(data.as_mut_ptr() as *mut u8, numel * T::size())
        };
    
        self.file.read_exact_at(dst, data_offset)
            .map_err(|_| ModelError::GGUFError(format!("failed to read tensor data {}", name)))?;

        Ok(Tensor::from_vec(data, shape))
    }

    pub fn tensor_table(&self) -> u64 {
        self.tensor_table
    }

    pub fn tensor_data_base(&self) -> u64 {
        self.tensor_data_base
    }

    pub fn repack_tensor<T>(
        &self,
        name: &str,
        r: impl Fn(Tensor<T>) -> Tensor<T>
    ) -> Result<()> where T: TensorSerializable {

        // TODO: Remove
        let out_file = std::fs::OpenOptions::new()
            .write(true)
            .open("models/Phi-3-mini-4k-instruct-fp16-transposed.gguf")
            .map_err(|e| ModelError::GGUFError(format!("failed to open gguf for writing: {}", e)))?;

        let tensor_info = self.tensors.get(name).ok_or_else(
            || ModelError::GGUFError(format!("tensor not found {}", name))
        )?;
        let data_offset = self.tensor_data_base + tensor_info.offset;

        let tensor = self.get_tensor::<T>(name)?;
        let numel = tensor.numel();
        let repacked = r(tensor);

        assert_eq!(repacked.numel(), numel);

        let buf = unsafe {
            from_raw_parts_mut(repacked.data().as_ptr() as *mut u8, numel * T::size())
        };

        out_file.write_all_at(buf, data_offset)
            .map_err(|e| ModelError::GGUFError(format!("failed to write tensor data {} : {}", name, e)))?;

        Ok(())
    }

    ////////////////////////////////////////////////////
    /// READ HELPER FUNCTIONS
    /// Functions to read various data types from the .gguf file
    ////////////////////////////////////////////////////

    fn read_string(&mut self) -> String {
        let len = self.read_u64() as usize;
        let bytes = self.read_bytes(len);
        String::from_utf8(bytes).unwrap()
    }

    fn read_value(&mut self, ty: MetadataType) -> MetadataValue {
        match ty {
            METADATA_TYPE_U8 => MetadataValue::U8(self.read_u8()),
            METADATA_TYPE_I8 => MetadataValue::I8(self.read_u8() as i8),
            METADATA_TYPE_U16 => MetadataValue::U16(self.read_u16()),
            METADATA_TYPE_I16 => MetadataValue::I16(self.read_u16() as i16),
            METADATA_TYPE_U32 => MetadataValue::U32(self.read_u32()),
            METADATA_TYPE_I32 => MetadataValue::I32(self.read_u32() as i32),
            METADATA_TYPE_F32 => MetadataValue::F32(f32::from_bits(self.read_u32())),
            METADATA_TYPE_BOOL => MetadataValue::Bool(self.read_u8() != 0),
            METADATA_TYPE_STRING => MetadataValue::String(self.read_string()),
            METADATA_TYPE_ARRAY => {
                let elem_type = self.read_u32();
                let len = self.read_u64() as usize;
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_value(elem_type));
                }
                MetadataValue::Array { elem_type, items }
            },
            METADATA_TYPE_U64 => MetadataValue::U64(self.read_u64()),
            METADATA_TYPE_I64 => MetadataValue::I64(self.read_u64() as i64),
            METADATA_TYPE_F64 => MetadataValue::F64(f64::from_bits(self.read_u64())),
            _ => panic!("invalid type"),
        }
    }

    fn read_bytes(&mut self, n: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(n);
        unsafe { buf.set_len(n); }

        self.file.read_exact(&mut buf).unwrap();

        buf
    }

    fn read_u8(&mut self) -> u8 {
        let mut buf = [0u8; 1];
        self.file.read_exact(&mut buf).unwrap();

        buf[0]
    }

    fn read_u16(&mut self) -> u16 {
        let mut buf = [0u8; 2];
        self.file.read_exact(&mut buf).unwrap();

        u16::from_le_bytes(buf)
    }

    fn read_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.file.read_exact(&mut buf).unwrap();

        u32::from_le_bytes(buf)
    }

    fn read_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.file.read_exact(&mut buf).unwrap();

        u64::from_le_bytes(buf)
    }
} 

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf() {
        let file_path = "models/Phi-3-mini-4k-instruct-fp16.gguf";
        let _ = GgufReader::new(file_path).unwrap();

        // let tokens = gguf.get_metadata::<Vec<String>>("tokenizer.ggml.tokens").unwrap();
        // let scores = gguf.get_metadata::<Vec<f32>>("tokenizer.ggml.scores").unwrap();
    }

    #[test]
    fn test_get_tensor() {
        let file_path = "models/Phi-3-mini-4k-instruct-fp16.gguf";
        let _ = GgufReader::new(file_path).unwrap();
    }

    #[test]
    fn test_tensor_infos() {
    }
}
