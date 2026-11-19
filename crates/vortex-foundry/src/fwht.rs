use crate::error::FoundryError;

/// Pads a length up to the next multiple of 64 (the `TritPlane64` atom).
#[inline]
pub fn pad_to_block64(len: usize) -> usize {
    len.div_ceil(64) * 64
}

/// In-place orthonormal Fast Walsh-Hadamard Transform (FWHT) in $O(d \log d)$ time.
///
/// Rotates a power-of-two vector so outlier channels are spread evenly across coordinates,
/// producing a near-Gaussian distribution prior to ternary thresholding.
/// Satisfies `fwht_inplace(fwht_inplace(x)) == x` up to floating-point precision.
pub fn fwht_inplace(data: &mut [f32]) -> Result<(), FoundryError> {
    let n = data.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(FoundryError::NonPowerOfTwoLength { len: n });
    }
    if n == 1 {
        return Ok(());
    }

    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        for chunk in data.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(half);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let u = *a;
                let v = *b;
                *a = u + v;
                *b = u - v;
            }
        }
        half = step;
    }

    let inv_sqrt_n = 1.0f32 / (n as f32).sqrt();
    for x in data.iter_mut() {
        *x *= inv_sqrt_n;
    }

    Ok(())
}

/// Applies JEV Hadamard alignment to an arbitrary-width vector (e.g. `d = 384`)
/// by zero-padding to `d.next_power_of_two()` (`512`) and running $O(N \log N)$ FWHT.
///
/// The returned buffer has length `d.next_power_of_two()` and preserves the exact L2 norm.
pub fn fwht_align_padded(input: &[f32]) -> Result<Vec<f32>, FoundryError> {
    if input.is_empty() {
        return Err(FoundryError::NonPowerOfTwoLength { len: 0 });
    }
    let padded_len = input.len().next_power_of_two();
    let mut buf = vec![0.0f32; padded_len];
    buf[..input.len()].copy_from_slice(input);
    fwht_inplace(&mut buf)?;
    Ok(buf)
}

/// Block-64 orthonormal FWHT: rotates independent 64-lane atoms (matching `TritPlane64`).
///
/// `data.len()` must be a multiple of 64. Each contiguous 64-block is transformed in-place with
/// the standard orthonormal FWHT, so **any** rectangular $M \times K$ matrix can be crystallized
/// after zero-padding $K$ to `pad_to_block64(K)` — no global power-of-two requirement.
pub fn fwht_block64_slice(data: &mut [f32]) -> Result<(), FoundryError> {
    if data.is_empty() || data.len() % 64 != 0 {
        return Err(FoundryError::NonPowerOfTwoLength { len: data.len() });
    }
    for chunk in data.chunks_exact_mut(64) {
        fwht_inplace(chunk)?;
    }
    Ok(())
}

/// Zero-pads `input` to a multiple of 64 and applies [`fwht_block64_slice`].
/// Works for any length (e.g. 192, 320, 576, 896) without forcing a full power-of-two.
pub fn fwht_align_padded_block64(input: &[f32]) -> Result<Vec<f32>, FoundryError> {
    if input.is_empty() {
        return Err(FoundryError::NonPowerOfTwoLength { len: 0 });
    }
    let padded_len = pad_to_block64(input.len());
    let mut buf = vec![0.0f32; padded_len];
    buf[..input.len()].copy_from_slice(input);
    fwht_block64_slice(&mut buf)?;
    Ok(buf)
}

/// Applies JEV Hadamard alignment row-wise across a `[rows, cols]` matrix stored in row-major order.
/// Returns `(aligned_matrix, padded_cols)`.
///
/// Uses full power-of-two padding (legacy path for square $2^k$ corpus crystals).
pub fn fwht_align_matrix_rows(
    matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f32>, usize), FoundryError> {
    if matrix.len() != rows * cols {
        return Err(FoundryError::DimensionMismatch {
            expected: rows * cols,
            actual: matrix.len(),
        });
    }
    if cols == 0 {
        return Err(FoundryError::NonPowerOfTwoLength { len: 0 });
    }

    let padded_cols = cols.next_power_of_two();
    let mut out = vec![0.0f32; rows * padded_cols];

    for (src_row, dst_row) in matrix
        .chunks_exact(cols)
        .zip(out.chunks_exact_mut(padded_cols))
    {
        dst_row[..cols].copy_from_slice(src_row);
        fwht_inplace(dst_row)?;
    }

    Ok((out, padded_cols))
}

/// Block-64 JEV alignment for arbitrary rectangular `[rows, cols]` matrices
/// (`padded_cols = pad_to_block64(cols)`). Preferred path for real HuggingFace donors.
pub fn fwht_align_matrix_rows_block64(
    matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f32>, usize), FoundryError> {
    if matrix.len() != rows * cols {
        return Err(FoundryError::DimensionMismatch {
            expected: rows * cols,
            actual: matrix.len(),
        });
    }
    if cols == 0 {
        return Err(FoundryError::NonPowerOfTwoLength { len: 0 });
    }

    let padded_cols = pad_to_block64(cols);
    let mut out = vec![0.0f32; rows * padded_cols];

    for (src_row, dst_row) in matrix
        .chunks_exact(cols)
        .zip(out.chunks_exact_mut(padded_cols))
    {
        dst_row[..cols].copy_from_slice(src_row);
        fwht_block64_slice(dst_row)?;
    }

    Ok((out, padded_cols))
}

/// Computes excess kurtosis of a slice (`kurtosis - 3.0` is ~`0.0` for a clean Gaussian,
/// and very high `>> 0` when sparse outlier channels dominate).
pub fn excess_kurtosis(values: &[f32]) -> f32 {
    if values.len() < 2 {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mut m2 = 0.0f64;
    let mut m4 = 0.0f64;
    for &x in values {
        let d = (x as f64) - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    let var = m2 / n;
    if var <= 1e-18 {
        return 0.0;
    }
    let raw_kurtosis = (m4 / n) / (var * var);
    (raw_kurtosis - 3.0) as f32
}
