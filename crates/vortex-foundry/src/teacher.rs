use std::path::Path;

use safetensors::{Dtype, SafeTensors};
use vortex_core::ReadOnlyMmap;

use crate::error::FoundryError;

enum BackingStore {
    Mapped(ReadOnlyMmap),
    Owned(Vec<u8>),
}

impl AsRef<[u8]> for BackingStore {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// Read-only `.safetensors` teacher loader backed by `vortex_core::ReadOnlyMmap` or owned bytes.
///
/// Extracts only the target layer into `f32` when needed, keeping 8 GB RAM overhead minimal.
pub struct SafetensorsTeacher {
    store: BackingStore,
}

impl SafetensorsTeacher {
    pub fn open(path: &Path) -> Result<Self, FoundryError> {
        let mmap = ReadOnlyMmap::open(path)?;
        // Validate header immediately
        let _ = SafeTensors::deserialize(&mmap)
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        Ok(Self {
            store: BackingStore::Mapped(mmap),
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, FoundryError> {
        let _ = SafeTensors::deserialize(&bytes)
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        Ok(Self {
            store: BackingStore::Owned(bytes),
        })
    }

    pub fn tensor_names(&self) -> Result<Vec<String>, FoundryError> {
        let st = SafeTensors::deserialize(self.store.as_ref())
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        Ok(st.names().into_iter().map(|s| (*s).clone()).collect())
    }

    /// Reads a single 1D/2D tensor (`F32`, `F16`, or `BF16`) as `(shape, Vec<f32>)`.
    pub fn extract_f32(&self, tensor_name: &str) -> Result<(Vec<usize>, Vec<f32>), FoundryError> {
        let st = SafeTensors::deserialize(self.store.as_ref())
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        let view = st
            .tensor(tensor_name)
            .map_err(|_| FoundryError::TensorNotFound {
                name: tensor_name.to_string(),
            })?;

        let shape = view.shape().to_vec();
        let data = decode_tensor_f32(view.dtype(), view.data(), tensor_name)?;
        Ok((shape, data))
    }

    /// Streams a contiguous row range of a 2D tensor into `f32` without materializing the full matrix
    /// (keeps peak RAM bounded for SmolLM2-class `embed_tokens` / `lm_head`).
    pub fn extract_f32_rows(
        &self,
        tensor_name: &str,
        row_start: usize,
        n_rows: usize,
    ) -> Result<(usize, usize, Vec<f32>), FoundryError> {
        let st = SafeTensors::deserialize(self.store.as_ref())
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        let view = st
            .tensor(tensor_name)
            .map_err(|_| FoundryError::TensorNotFound {
                name: tensor_name.to_string(),
            })?;
        let shape = view.shape();
        if shape.len() != 2 {
            return Err(FoundryError::Safetensors(format!(
                "extract_f32_rows requires 2D tensor '{tensor_name}', got shape {shape:?}"
            )));
        }
        let rows = shape[0];
        let cols = shape[1];
        if row_start >= rows {
            return Ok((rows, cols, Vec::new()));
        }
        let end = (row_start + n_rows).min(rows);
        let actual = end - row_start;
        let elem = match view.dtype() {
            Dtype::F32 => 4usize,
            Dtype::F16 | Dtype::BF16 => 2usize,
            other => {
                return Err(FoundryError::UnsupportedDtype {
                    name: tensor_name.to_string(),
                    dtype: format!("{other:?}"),
                });
            }
        };
        let byte_start = row_start
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| FoundryError::Safetensors("row slice overflow".into()))?;
        let byte_end = end
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| FoundryError::Safetensors("row slice overflow".into()))?;
        let raw = view.data();
        if byte_end > raw.len() {
            return Err(FoundryError::Safetensors(format!(
                "row slice OOB for '{tensor_name}': [{byte_start},{byte_end}) vs {}",
                raw.len()
            )));
        }
        let data = decode_tensor_f32(view.dtype(), &raw[byte_start..byte_end], tensor_name)?;
        debug_assert_eq!(data.len(), actual * cols);
        Ok((rows, cols, data))
    }

    /// Returns metadata `(dtype, shape, byte_len)` for a single tensor without materializing `Vec<f32>`.
    pub fn tensor_meta(&self, tensor_name: &str) -> Result<(Dtype, Vec<usize>, usize), FoundryError> {
        let st = SafeTensors::deserialize(self.store.as_ref())
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        let view = st
            .tensor(tensor_name)
            .map_err(|_| FoundryError::TensorNotFound {
                name: tensor_name.to_string(),
            })?;
        Ok((view.dtype(), view.shape().to_vec(), view.data().len()))
    }
}

fn decode_tensor_f32(
    dtype: Dtype,
    raw: &[u8],
    tensor_name: &str,
) -> Result<Vec<f32>, FoundryError> {
    match dtype {
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(FoundryError::UnsupportedDtype {
            name: tensor_name.to_string(),
            dtype: format!("{other:?}"),
        }),
    }
}

/// IEEE 754 bfloat16 -> binary32 decoder in safe Rust.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Encodes an `f32` into IEEE 754 bfloat16 (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

/// IEEE 754 binary16 -> binary32 decoder in safe Rust (avoids extra `half` dependency).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16
            let mut m = frac;
            let mut e: i32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        let new_exp = (exp as u32) + (127 - 15);
        sign | (new_exp << 23) | (frac << 13)
    };

    f32::from_bits(f32_bits)
}
