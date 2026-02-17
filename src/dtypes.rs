use core::ops::{Add, Sub, Mul, Div, Neg};
use std::fmt::Display;

/// Data type for tensor elements
pub trait Dtype:
    Copy
    + Display
    + Send
    + Sync
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn abs(self) -> Self;
    fn zero() -> Self;
    fn one() -> Self;
}

/// Floating point data type for tensor elements
pub trait Float: Dtype {
    fn exp(self) -> Self;
    fn powf(self, n: Self) -> Self;
    fn neg_inf() -> Self;
}

impl Dtype for f16 {
    #[inline(always)]
    fn abs(self) -> Self { f16::abs(self) }
    #[inline(always)]   
    fn zero() -> Self { 0.0 }
    #[inline(always)]
    fn one() -> Self { 1.0 }
}

impl Float for f16 {
    #[inline(always)]
    fn exp(self) -> Self { f16::exp(self) }
    #[inline(always)]
    fn powf(self, n: Self) -> Self { f16::powf(self, n) }
    #[inline(always)]
    fn neg_inf() -> Self { f16::NEG_INFINITY }
}

impl Dtype for f32 {
    #[inline(always)]
    fn abs(self) -> Self { f32::abs(self) }
    #[inline(always)]
    fn zero() -> Self { 0.0 }
    #[inline(always)]
    fn one() -> Self { 1.0 }
}

impl Float for f32 {
    #[inline(always)]
    fn exp(self) -> Self { f32::exp(self) }
    #[inline(always)]
    fn powf(self, n: Self) -> Self { f32::powf(self, n) }
    #[inline(always)]
    fn neg_inf() -> Self { f32::NEG_INFINITY }
}

impl Dtype for i8 {
    #[inline(always)]
    fn abs(self) -> Self { i8::abs(self) }
    #[inline(always)]
    fn zero() -> Self { 0 }
    #[inline(always)]
    fn one() -> Self { 1 }
}