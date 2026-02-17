#![feature(f16)]
#![feature(stdarch_neon_f16)]

// Link to CoreGraphics framework on macOS for GPU support
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

pub mod tensor;
pub mod cache;
pub mod metal;
pub mod models;
pub mod parser;
pub mod dtypes;
pub mod errors;

#[cfg(test)]
mod test_utils;
