//! Packed weight representations for sub-megabyte TTS models.
//!
//! - `Ternary5`: 5 trits from `{-1, 0, +1}` packed into 1 byte ($3^5 = 243 \le 256$),
//!   achieving 1.60 bits/weight (1.585 bits theoretical entropy).
//! - `I4`: 2 signed 4-bit values from `[-8, +7]` packed into 1 byte (4.0 bits/weight).

use alloc::vec::Vec;

/// Powers of 3 used for base-3 encoding of 5 trits per byte.
pub const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Number of packed bytes required for `len` ternary weights (5 trits/byte).
#[inline]
pub const fn ternary5_byte_len(len: usize) -> usize {
    len.div_ceil(5)
}

/// Packs ternary values in `{-1, 0, +1}` into 5-trit-per-byte base-3 encoding.
///
/// Mapping per trit: `-1 -> 0`, `0 -> 1`, `+1 -> 2`.
/// Trailing padding slots in the last byte are encoded as `0` (trit value `0`, digit `1`).
#[optimize(size)]
pub fn pack_ternary5(trits: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ternary5_byte_len(trits.len()));
    let (chunks, rem) = trits.as_chunks::<5>();
    for chunk in chunks {
        let mut code = 0u8;
        for (i, &t) in chunk.iter().enumerate() {
            debug_assert!((-1..=1).contains(&t), "trit out of range: {t}");
            let digit = (t.clamp(-1, 1) + 1) as u8;
            code += digit * POW3[i];
        }
        out.push(code);
    }
    if !rem.is_empty() {
        let mut code = 0u8;
        for (i, &t) in rem.iter().enumerate() {
            debug_assert!((-1..=1).contains(&t), "trit out of range: {t}");
            let digit = (t.clamp(-1, 1) + 1) as u8;
            code += digit * POW3[i];
        }
        // Pad remaining slots with trit 0 (digit 1).
        for &p in &POW3[rem.len()..] {
            code += p;
        }
        out.push(code);
    }
    out
}

/// Unpacks `out.len()` ternary values from 5-trit-per-byte encoding into `out`.
///
/// Panics if `packed.len() < ternary5_byte_len(out.len())`.
#[optimize(speed)]
pub fn unpack_ternary5(packed: &[u8], out: &mut [i8]) {
    assert!(packed.len() >= ternary5_byte_len(out.len()), "packed buffer too short");
    let mut idx = 0usize;
    let full_bytes = out.len() / 5;
    for &byte in &packed[..full_bytes] {
        let mut code = byte;
        for k in 0..5 {
            let digit = code % 3;
            code /= 3;
            out[idx + k] = (digit as i8) - 1;
        }
        idx += 5;
    }
    let rem = out.len() - idx;
    if rem > 0 {
        let mut code = packed[full_bytes];
        for k in 0..rem {
            let digit = code % 3;
            code /= 3;
            out[idx + k] = (digit as i8) - 1;
        }
    }
}

/// Quantizes `weights` using BitNet b1.58 absmean scaling:
/// `scale = mean(|w|)`, `trit = round(clip(w / scale, -1, 1))`.
#[optimize(size)]
pub fn quantize_absmean_ternary(weights: &[f32]) -> (Vec<i8>, f32) {
    if weights.is_empty() {
        return (Vec::new(), 0.0);
    }
    let sum_abs: f32 = weights.iter().map(|w| w.abs()).sum();
    let scale = sum_abs / (weights.len() as f32);
    if scale <= 1e-12 {
        return (alloc::vec![0i8; weights.len()], 0.0);
    }
    let inv = 1.0 / scale;
    let trits = weights
        .iter()
        .map(|&w| {
            let v = w * inv;
            if v >= 0.5 {
                1i8
            } else if v <= -0.5 {
                -1i8
            } else {
                0i8
            }
        })
        .collect();
    (trits, scale)
}

/// Number of packed bytes required for `len` 4-bit signed values.
#[inline]
pub const fn i4_byte_len(len: usize) -> usize {
    len.div_ceil(2)
}

/// Packs signed 4-bit values in `[-8, +7]` into 2 nibbles per byte (low nibble first).
#[optimize(size)]
pub fn pack_i4(values: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(i4_byte_len(values.len()));
    let (chunks, rem) = values.as_chunks::<2>();
    for chunk in chunks {
        let lo = (chunk[0].clamp(-8, 7) as u8) & 0x0F;
        let hi = (chunk[1].clamp(-8, 7) as u8) & 0x0F;
        out.push(lo | (hi << 4));
    }
    if let Some(&last) = rem.first() {
        out.push((last.clamp(-8, 7) as u8) & 0x0F);
    }
    out
}

/// Unpacks `out.len()` signed 4-bit values from 2-nibble-per-byte encoding.
#[optimize(speed)]
pub fn unpack_i4(packed: &[u8], out: &mut [i8]) {
    assert!(packed.len() >= i4_byte_len(out.len()), "packed buffer too short");
    let mut idx = 0usize;
    let full = out.len() / 2;
    for &b in &packed[..full] {
        let lo = ((b << 4) as i8) >> 4;
        let hi = (b as i8) >> 4;
        out[idx] = lo;
        out[idx + 1] = hi;
        idx += 2;
    }
    if idx < out.len() {
        let b = packed[full];
        out[idx] = ((b << 4) as i8) >> 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn ternary5_roundtrip_all_lengths() {
        let pattern = [-1i8, 0, 1, 1, -1, 0, -1, 0, 1, 0, 1, -1, -1];
        for len in 0..=pattern.len() {
            let src = &pattern[..len];
            let packed = pack_ternary5(src);
            assert_eq!(packed.len(), ternary5_byte_len(len));
            assert!(packed.iter().all(|&b| b < 243));
            let mut dst = vec![0i8; len];
            unpack_ternary5(&packed, &mut dst);
            assert_eq!(dst, src);
        }
    }

    #[test]
    fn absmean_ternary_quantization_sanity() {
        let w = [-2.0f32, -0.1, 0.0, 0.2, 1.8];
        let (trits, scale) = quantize_absmean_ternary(&w);
        assert!((scale - 0.82).abs() < 1e-6);
        assert_eq!(trits, vec![-1, 0, 0, 0, 1]);
    }

    #[test]
    fn i4_roundtrip_all_values() {
        let src: Vec<i8> = (-8..=7).collect();
        for len in 0..=src.len() {
            let slice = &src[..len];
            let packed = pack_i4(slice);
            let mut dst = vec![0i8; len];
            unpack_i4(&packed, &mut dst);
            assert_eq!(dst, slice);
        }
    }
}
