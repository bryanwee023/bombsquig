#![feature(f16)]

use bombsquig::{
    models::phi_3::Phi3Runtime,
    parser::gguf_reader::GgufReader,
    tensor::kernels::cpu::neon_f16::NeonF16
};

#[test]
#[ignore]
fn test_phi_3_runtime() {
    let model_path = "models/Phi-3-mini-4k-instruct-fp16-out.gguf";
    let tokenizer_path = "models/Phi-3-mini-4k-instruct-tokenizer.json";

    let start_time = std::time::Instant::now();
    let reader = GgufReader::new(model_path).unwrap();
    let runtime = Phi3Runtime::from_gguf(&reader, tokenizer_path).unwrap();

    println!("Loaded model in {:?}", start_time.elapsed());
    let start_time = std::time::Instant::now();

    let input = r#"
        <|system|>
        You are a helpful assistant.<|end|>
        <|user|>
        Hello, world!<|end|>
        <|assistant|>
    "#;
    let output = runtime.execute::<NeonF16>(input.to_string());

    println!("Generated output in {:?}", start_time.elapsed());
    println!("Input: {}", input);
    println!("Output: {}", output);
}
