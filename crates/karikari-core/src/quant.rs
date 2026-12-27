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

/// Decodes an IEEE-754 binary16 bit pattern into `f32` (`no_std`, zero dependencies).
#[inline]
#[optimize(speed)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: u32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | (0xFF << 23));
        }
        return f32::from_bits(sign | (0xFF << 23) | (frac << 13) | 0x0040_0000);
    }

    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (frac << 13))
}

/// Encodes an `f32` into IEEE-754 binary16 (round-to-nearest-even).
#[optimize(size)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full_frac = 0x0080_0000 | frac;
        let shift = (-14 - unbiased + 13) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let mut mant = full_frac >> shift;
        let rem = full_frac & ((1u32 << shift) - 1);
        if rem > half_lsb || (rem == half_lsb && (mant & 1) == 1) {
            mant += 1;
        }
        return sign | (mant as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) == 1) {
        h_frac += 1;
        if h_frac == 0x0400 {
            return sign | ((h_exp + 0x0400) as u16);
        }
    }
    sign | (h_exp as u16) | (h_frac as u16)
}

/// Quantizes a row-major `[rows, cols]` `f32` matrix into symmetric per-row `i8` (`[-127, 127]`)
/// plus per-row `f32` scale factors (`w ≈ q as f32 * scale`).
#[optimize(size)]
pub fn quantize_i8_per_row(weights: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(weights.len(), rows * cols);
    let mut q = Vec::with_capacity(weights.len());
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0f32;
        for &w in row {
            let a = w.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-12 {
            scales.push(0.0);
            q.extend(core::iter::repeat_n(0i8, cols));
        } else {
            let scale = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            scales.push(scale);
            for &w in row {
                let v = w * inv;
                let rounded = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
                q.push(rounded.clamp(-127, 127) as i8);
            }
        }
    }
    (q, scales)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn f16_roundtrip_normal_subnormal_and_specials() {
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, -3.25, 65504.0, 6.1035156e-5, 1.0e-6];
        for &v in &vals {
            let bits = f32_to_f16(v);
            let back = f16_to_f32(bits);
            if v == 0.0 {
                assert_eq!(back.to_bits(), v.to_bits());
            } else if v.abs() < 6.103_515_6e-5 {
                // Subnormal binary16 spacing is 2^-24 (~5.96e-8); nearest rounding is <= 2^-25.
                assert!((back - v).abs() <= 3.0e-8, "v={v} back={back}");
            } else {
                let rel = (back - v).abs() / v.abs();
                assert!(rel < 1e-3, "v={v} back={back}");
            }
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_sign_negative());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn i8_per_row_quantization_accuracy() {
        let w = [0.0f32, 1.0, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0];
        let (q, scales) = quantize_i8_per_row(&w, 2, 4);
        assert_eq!(scales[1], 0.0);
        for c in 0..4 {
            let deq = (q[c] as f32) * scales[0];
            assert!((deq - w[c]).abs() < 0.01);
        }
    }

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
