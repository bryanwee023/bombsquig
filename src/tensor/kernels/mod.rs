pub mod kernel;
pub mod cpu {
    pub mod neon_f16;
    pub mod neon_f32;
}

// pub mod gpu {
//     pub mod metal;
// }

pub use kernel::*;
