#![feature(f16)]

use std::{env, path};

use bombsquig::parser::gguf_reader::GgufReader;
use bombsquig::parser::tensor_type::*;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        eprintln!("Usage: cargo run --bin inspect_gguf <path>");
        return;
    }

    let path = &args[1];

    if !path::Path::new(path).exists() {
        eprintln!("GGUF file does not exist");
        return;
    }

    let gguf = GgufReader::new(path).unwrap();

    // Inspect header
    println!("GGUF Header:");
    println!("  Version: {}", gguf.version());
    println!("  Number of Tensors: {}", gguf.n_tensors());
    println!("  KV Fields: {}", gguf.n_kv());

    // Inspect metadata
    println!("\nMetadata Keys");

    for key in gguf.metadata_keys() {
        println!("  {key}");
    }

    // Inspect tensors
    println!("\nTensors:");
    for (name, tensor_info) in gguf.tensor_infos() {
        match tensor_info.ty {
            TENSOR_TYPE_F32 => {
                let tensor = gguf.get_tensor::<f32>(&name).unwrap();
                println!("    {name} => {tensor}");
            },
            TENSOR_TYPE_F16 => {
                let tensor = gguf.get_tensor::<f16>(&name).unwrap();
                println!("    {name} => {tensor}");
            },
            _ => panic!("Unsupported tensor type"),
        }
    }
}
