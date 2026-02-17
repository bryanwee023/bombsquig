#![feature(f16)]

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::{env, fs, path};
use std::slice::from_raw_parts_mut;

use bombsquig::parser::gguf_reader::GgufReader;
use bombsquig::parser::tensor_type::*;

fn read_u32(file: &mut fs::File) -> u32 {
    let mut buf = [0u8; 4];
    file.read_exact(&mut buf).unwrap();
    u32::from_le_bytes(buf)
}

fn read_u64(file: &mut fs::File) -> u64 {
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf).unwrap();
    u64::from_le_bytes(buf)
}

fn skip_bytes(file: &mut fs::File, n: u64) {
    file.seek(SeekFrom::Current(n as i64)).unwrap();
}

fn read_string(file: &mut fs::File) -> String {
    let len = read_u64(file);
    let mut buf = vec![0u8; len as usize];
    file.read_exact(&mut buf).unwrap();
    String::from_utf8(buf).unwrap()
}

const EXAMPLE_USAGE: &str = r#"Usage: cargo run --bin repack_gguf <input> <output>
[--omit tensor1,tensor2,...]"#;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 3 {
        eprintln!("{}", EXAMPLE_USAGE);
        return;
    }

    let input_path = &args[1];
    let output_path = &args[2];

    // Parse omit list
    let mut omit_tensors = HashSet::new();
    if args.len() > 3 && args[3] == "--omit" && args.len() > 4 {
        for name in args[4].split(',') {
            omit_tensors.insert(name.trim().to_string());
        }
    }

    if !path::Path::new(input_path).exists() {
        eprintln!("Input file does not exist");
        return;
    }

    if path::Path::new(output_path).exists() {
        eprintln!("Output file already exists");
        return;
    }

    let gguf = GgufReader::new(input_path).unwrap();

    // Copy input to output
    fs::copy(input_path, output_path).unwrap();
    let mut out_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(output_path)
        .unwrap();

    let tensor_infos = gguf.tensor_infos();
    let n_tensors = tensor_infos.len();

    println!("Repacking tensors...");
    for (name, tensor_info) in tensor_infos {
        if omit_tensors.contains(&name) { continue; }

        let shape_len = tensor_info.shape.len();
        if shape_len < 2 { continue; }

        match tensor_info.ty {
            0 => {
                let tensor = gguf.get_tensor::<f32>(&name).unwrap();
                let repacked = tensor.transpose(
                    shape_len - 2, 
                    shape_len - 1
                );

                let data_offset = gguf.tensor_data_base() + tensor_info.offset;
                let numel = repacked.numel();

                let buf = unsafe {
                    from_raw_parts_mut(repacked.data().as_ptr() as *mut u8, numel * f32::size())
                };

                out_file.write_all_at(buf, data_offset).unwrap();
            },
            1 => {
                let tensor = gguf.get_tensor::<f16>(&name).unwrap();
                let repacked = tensor.transpose(
                    shape_len - 2, 
                    shape_len - 1
                );

                let data_offset = gguf.tensor_data_base() + tensor_info.offset;
                let numel = repacked.numel();

                let buf = unsafe {
                    from_raw_parts_mut(repacked.data().as_ptr() as *mut u8, numel * f16::size())
                };

                out_file.write_all_at(buf, data_offset).unwrap();
            },
            _ => panic!("Unsupported repacking type: {}", name)
        }
    }

    // Write new shapes to tensor table
    let tensor_table_offset = gguf.tensor_table();
    out_file.seek(SeekFrom::Start(tensor_table_offset)).unwrap();

    println!("Updating tensor shapes in tensor table...");
    for _ in 0..n_tensors {
        // Read name
        let name = read_string(&mut out_file);

        // Read shape
        let n_dims = read_u32(&mut out_file);
        let mut shape = Vec::with_capacity(n_dims as usize);

        let shape_start = out_file.stream_position().unwrap();
        for _ in 0..n_dims {
            let dim = read_u64(&mut out_file);
            shape.push(dim);
        }

        if !omit_tensors.contains(&name) && n_dims >= 2 {
            // Swap last two dims
            shape.swap((n_dims - 2) as usize, (n_dims - 1) as usize);

            // Write back shape
            let buf = unsafe {
                from_raw_parts_mut(shape.as_ptr() as *mut u8, n_dims as usize * 8)
            };

            out_file.write_all_at(buf, shape_start).unwrap();
        }

        // Skip type and offset (u32 + u64)
        skip_bytes(&mut out_file, 4 + 8);
    }
}
