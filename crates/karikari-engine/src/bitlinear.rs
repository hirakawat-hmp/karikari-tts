//! Baseline 1.58-bit (`Ternary5`) matrix-vector multiplication kernel.
//!
//! This clean pure-Rust implementation acts as the initial reference oracle for
//! `blood-rust-relay` optimization legs (ADR-0003).

use karikari_core::quant::ternary5_byte_len;

/// Computes `out[r] = scale * sum_c W[r, c] * x[c]` where each row of `W` is
/// packed as `Ternary5` (5 trits per byte, row-major, byte-aligned per row).
///
/// No multiplications occur in the inner loop: weights in `{-1, 0, +1}` only
/// add, skip, or subtract activations.
#[optimize(speed)]
pub fn ternary5_matvec(
    packed_rows: &[u8],
    scale: f32,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let row_bytes = ternary5_byte_len(cols);
    assert_eq!(x.len(), cols, "input vector length mismatch");
    assert_eq!(out.len(), rows, "output vector length mismatch");
    assert!(packed_rows.len() >= rows * row_bytes, "packed weight buffer too short");

    let full_groups = cols / 5;
    let rem = cols % 5;

    for (r, slot) in out.iter_mut().enumerate() {
        let row = &packed_rows[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        let mut c = 0usize;
        for &byte in &row[..full_groups] {
            let mut code = byte;
            for k in 0..5 {
                let digit = code % 3;
                code /= 3;
                match digit {
                    0 => acc -= x[c + k],
                    2 => acc += x[c + k],
                    _ => {}
                }
            }
            c += 5;
        }
        if rem > 0 {
            let mut code = row[full_groups];
            for k in 0..rem {
                let digit = code % 3;
                code /= 3;
                match digit {
                    0 => acc -= x[c + k],
                    2 => acc += x[c + k],
                    _ => {}
                }
            }
        }
        *slot = acc * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use karikari_core::quant::pack_ternary5;

    #[test]
    fn ternary5_matvec_matches_reference() {
        let rows = 4;
        let cols = 13; // intentionally not a multiple of 5 or SIMD width
        let mut packed = Vec::new();
        let mut dense = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let t = (((r * 7 + c * 3) % 3) as i8) - 1;
                row.push(t);
                dense.push(t as f32);
            }
            packed.extend_from_slice(&pack_ternary5(&row));
        }

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 6.0) * 0.25).collect();
        let scale = 0.375f32;
        let mut got = vec![0.0f32; rows];
        ternary5_matvec(&packed, scale, rows, cols, &x, &mut got);

        for r in 0..rows {
            let expected: f32 = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum::<f32>() * scale;
            assert!(
                (got[r] - expected).abs() < 1e-6,
                "row {r}: got {}, expected {expected}",
                got[r]
            );
        }
    }
}
