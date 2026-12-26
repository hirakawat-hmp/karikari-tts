//! 1.58-bit (`Ternary5`) matrix-vector multiplication kernel.
//!
//! Optimized via the Method of Four Russians (5-trit / 243-state partial-sum LUT per
//! 5-element group) discovered and validated through the Track 4 Blood-Rust Relay
//! (Issue #10 / ADR-0003).
//!
//! Each group's LUT has 256 entries (`[f32; 256]`, with slots `243..256` zeroed), so
//! indexing by any `u8` byte is 100% safe with zero runtime bounds checks and zero
//! risk of out-of-bounds reads even on malformed packed bytes. Tiles of `BG = 16`
//! groups occupy `16 * 256 * 4 = 16 KiB`, staying resident in L1 data cache across
//! native CPUs and WebAssembly.

use karikari_core::quant::ternary5_byte_len;

const TILE_GROUPS: usize = 16;

/// Builds the 243 valid partial sums (`0..243`) for a 5-element group `(x0..x4)` into
/// a 256-entry table, leaving padding slots `243..256` at `0.0`.
#[inline]
#[optimize(speed)]
fn build_group_lut(lut: &mut [f32; 256], x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) {
    let a = x0 + x1;
    let b = x0 - x1;
    let mid = [-a, -x1, b, -x0, 0.0, x0, -b, x1, a];

    let mut base27 = [0.0f32; 27];
    for i in 0..9 {
        let m = mid[i];
        base27[i] = m - x2;
        base27[9 + i] = m;
        base27[18 + i] = m + x2;
    }

    let c = x3 + x4;
    let d = x3 - x4;
    let offs = [-c, -x4, d, -x3, 0.0, x3, -d, x4, c];

    for (j, &off) in offs.iter().enumerate() {
        let dst = &mut lut[j * 27..(j + 1) * 27];
        for i in 0..27 {
            dst[i] = base27[i] + off;
        }
    }
    lut[243..].fill(0.0);
}

#[inline(always)]
fn sum8(luts: &[[f32; 256]; TILE_GROUPS], base: usize, row: &[u8]) -> f32 {
    let chunk = &row[..8];
    let s0 = luts[base][chunk[0] as usize] + luts[base + 1][chunk[1] as usize];
    let s1 = luts[base + 2][chunk[2] as usize] + luts[base + 3][chunk[3] as usize];
    let s2 = luts[base + 4][chunk[4] as usize] + luts[base + 5][chunk[5] as usize];
    let s3 = luts[base + 6][chunk[6] as usize] + luts[base + 7][chunk[7] as usize];
    (s0 + s1) + (s2 + s3)
}

#[derive(Clone, Copy)]
struct TileParams {
    row_bytes: usize,
    g0: usize,
    count: usize,
    first_tile: bool,
    last_tile: bool,
    scale: f32,
}

/// Reads 16 little-endian bytes starting at `ptr` using an unaligned `u128` load.
///
/// # Safety
/// Caller must guarantee `ptr..ptr+16` is valid for reads within the same allocated object.
#[inline(always)]
unsafe fn load_u128_le(ptr: *const u8) -> u128 {
    // SAFETY: Guaranteed by caller contract.
    unsafe { (ptr as *const u128).read_unaligned().to_le() }
}

#[inline(never)]
#[optimize(speed)]
fn accum16(
    luts: &[[f32; 256]; TILE_GROUPS],
    packed_rows: &[u8],
    out: &mut [f32],
    tile: TileParams,
) {
    let [l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15] = luts;
    let rows = out.len();
    let row_bytes = tile.row_bytes;
    let g0 = tile.g0;
    let scale = tile.scale;
    assert!(g0 + 16 <= row_bytes);
    assert!(packed_rows.len() >= rows * row_bytes);

    macro_rules! sum16 {
        ($v:expr) => {{
            let w0 = $v as u64;
            let w1 = ($v >> 64) as u64;
            let a0 = l0[(w0 & 0xff) as usize] + l1[((w0 >> 8) & 0xff) as usize];
            let a1 = l2[((w0 >> 16) & 0xff) as usize] + l3[((w0 >> 24) & 0xff) as usize];
            let a2 = l4[((w0 >> 32) & 0xff) as usize] + l5[((w0 >> 40) & 0xff) as usize];
            let a3 = l6[((w0 >> 48) & 0xff) as usize] + l7[(w0 >> 56) as usize];
            let b0 = l8[(w1 & 0xff) as usize] + l9[((w1 >> 8) & 0xff) as usize];
            let b1 = l10[((w1 >> 16) & 0xff) as usize] + l11[((w1 >> 24) & 0xff) as usize];
            let b2 = l12[((w1 >> 32) & 0xff) as usize] + l13[((w1 >> 40) & 0xff) as usize];
            let b3 = l14[((w1 >> 48) & 0xff) as usize] + l15[(w1 >> 56) as usize];
            ((a0 + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3))
        }};
    }

    let (out_quads, out_tail) = out.as_chunks_mut::<4>();
    // SAFETY: `rows > 0` implies `g0 + 16 <= row_bytes <= rows * row_bytes <= packed_rows.len()`.
    // Every `rp` used for `load_u128_le` points at `packed_rows[r * row_bytes + g0]` for some
    // `r < rows`, so `r * row_bytes + g0 + 16 <= (r + 1) * row_bytes <= rows * row_bytes`.
    // Pointer advancement after the last row in an iteration uses `wrapping_add` to avoid
    // out-of-bounds `getelementptr inbounds` UB past the end of `packed_rows`.
    let mut rp = packed_rows.as_ptr().wrapping_add(g0);

    match (tile.first_tile, tile.last_tile) {
        (true, true) => {
            for oq in out_quads {
                let rp1 = rp.wrapping_add(row_bytes);
                let rp2 = rp1.wrapping_add(row_bytes);
                let rp3 = rp2.wrapping_add(row_bytes);
                // SAFETY: `r, r+1, r+2, r+3 < rows` and `g0 + 16 <= row_bytes`.
                let (v0, v1, v2, v3) = unsafe {
                    (load_u128_le(rp), load_u128_le(rp1), load_u128_le(rp2), load_u128_le(rp3))
                };
                oq[0] = sum16!(v0) * scale;
                oq[1] = sum16!(v1) * scale;
                oq[2] = sum16!(v2) * scale;
                oq[3] = sum16!(v3) * scale;
                rp = rp3.wrapping_add(row_bytes);
            }
            for o in out_tail {
                // SAFETY: `r < rows` and `g0 + 16 <= row_bytes`.
                let v = unsafe { load_u128_le(rp) };
                *o = sum16!(v) * scale;
                rp = rp.wrapping_add(row_bytes);
            }
        }
        (true, false) => {
            for oq in out_quads {
                let rp1 = rp.wrapping_add(row_bytes);
                let rp2 = rp1.wrapping_add(row_bytes);
                let rp3 = rp2.wrapping_add(row_bytes);
                // SAFETY: `r, r+1, r+2, r+3 < rows` and `g0 + 16 <= row_bytes`.
                let (v0, v1, v2, v3) = unsafe {
                    (load_u128_le(rp), load_u128_le(rp1), load_u128_le(rp2), load_u128_le(rp3))
                };
                oq[0] = sum16!(v0);
                oq[1] = sum16!(v1);
                oq[2] = sum16!(v2);
                oq[3] = sum16!(v3);
                rp = rp3.wrapping_add(row_bytes);
            }
            for o in out_tail {
                // SAFETY: `r < rows` and `g0 + 16 <= row_bytes`.
                let v = unsafe { load_u128_le(rp) };
                *o = sum16!(v);
                rp = rp.wrapping_add(row_bytes);
            }
        }
        (false, true) => {
            for oq in out_quads {
                let rp1 = rp.wrapping_add(row_bytes);
                let rp2 = rp1.wrapping_add(row_bytes);
                let rp3 = rp2.wrapping_add(row_bytes);
                // SAFETY: `r, r+1, r+2, r+3 < rows` and `g0 + 16 <= row_bytes`.
                let (v0, v1, v2, v3) = unsafe {
                    (load_u128_le(rp), load_u128_le(rp1), load_u128_le(rp2), load_u128_le(rp3))
                };
                oq[0] = (oq[0] + sum16!(v0)) * scale;
                oq[1] = (oq[1] + sum16!(v1)) * scale;
                oq[2] = (oq[2] + sum16!(v2)) * scale;
                oq[3] = (oq[3] + sum16!(v3)) * scale;
                rp = rp3.wrapping_add(row_bytes);
            }
            for o in out_tail {
                // SAFETY: `r < rows` and `g0 + 16 <= row_bytes`.
                let v = unsafe { load_u128_le(rp) };
                *o = (*o + sum16!(v)) * scale;
                rp = rp.wrapping_add(row_bytes);
            }
        }
        (false, false) => {
            for oq in out_quads {
                let rp1 = rp.wrapping_add(row_bytes);
                let rp2 = rp1.wrapping_add(row_bytes);
                let rp3 = rp2.wrapping_add(row_bytes);
                // SAFETY: `r, r+1, r+2, r+3 < rows` and `g0 + 16 <= row_bytes`.
                let (v0, v1, v2, v3) = unsafe {
                    (load_u128_le(rp), load_u128_le(rp1), load_u128_le(rp2), load_u128_le(rp3))
                };
                oq[0] += sum16!(v0);
                oq[1] += sum16!(v1);
                oq[2] += sum16!(v2);
                oq[3] += sum16!(v3);
                rp = rp3.wrapping_add(row_bytes);
            }
            for o in out_tail {
                // SAFETY: `r < rows` and `g0 + 16 <= row_bytes`.
                let v = unsafe { load_u128_le(rp) };
                *o += sum16!(v);
                rp = rp.wrapping_add(row_bytes);
            }
        }
    }
}

#[inline(never)]
#[optimize(speed)]
fn accum_rem(
    luts: &[[f32; 256]; TILE_GROUPS],
    packed_rows: &[u8],
    out: &mut [f32],
    tile: TileParams,
) {
    let rows = out.len();
    let count = tile.count;
    let has8 = count >= 8;
    let tail_start = if has8 { 8 } else { 0 };
    let tail = count - tail_start;

    for (r, slot) in out.iter_mut().enumerate().take(rows) {
        let start = r * tile.row_bytes + tile.g0;
        let row = &packed_rows[start..start + count];
        let mut s = if has8 { sum8(luts, 0, row) } else { 0.0 };
        for k in 0..tail {
            s += luts[tail_start + k][row[tail_start + k] as usize];
        }
        *slot = if tile.first_tile { s * tile.scale } else { (*slot + s) * tile.scale };
    }
}

/// Direct decode fallback for tiny row counts where building 256-entry LUTs would
/// cost more than decoding `rows` times directly.
#[inline(never)]
#[optimize(speed)]
fn ternary5_matvec_tiny_rows(
    packed_rows: &[u8],
    scale: f32,
    cols: usize,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let full_groups = cols / 5;
    let rem = cols % 5;

    for (r, slot) in out.iter_mut().enumerate() {
        let row = &packed_rows[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        let mut c = 0usize;
        for &byte in &row[..full_groups] {
            if byte >= 243 {
                c += 5;
                continue;
            }
            let mut code = byte as u32;
            for k in 0..5 {
                let q = (code * 171) >> 9;
                let digit = code - q * 3;
                code = q;
                match digit {
                    0 => acc -= x[c + k],
                    2 => acc += x[c + k],
                    _ => {}
                }
            }
            c += 5;
        }
        if rem > 0 {
            let byte = row[full_groups];
            if byte < 243 {
                let mut code = byte as u32;
                for k in 0..rem {
                    let q = (code * 171) >> 9;
                    let digit = code - q * 3;
                    code = q;
                    match digit {
                        0 => acc -= x[c + k],
                        2 => acc += x[c + k],
                        _ => {}
                    }
                }
            }
        }
        *slot = acc * scale;
    }
}

/// Computes `out[r] = scale * sum_c W[r, c] * x[c]` where each row of `W` is
/// packed as `Ternary5` (5 trits per byte, row-major, byte-aligned per row).
///
/// Malformed packed bytes (`>= 243`) contribute `0.0` safely without panicking or
/// performing out-of-bounds memory accesses.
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

    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0);
        return;
    }

    if rows <= 8 {
        ternary5_matvec_tiny_rows(packed_rows, scale, cols, row_bytes, x, out);
        return;
    }

    let mut luts = [[0.0f32; 256]; TILE_GROUPS];
    let mut g0 = 0usize;
    while g0 < row_bytes {
        let count = (row_bytes - g0).min(TILE_GROUPS);
        for (k, lut) in luts.iter_mut().enumerate().take(count) {
            let base = (g0 + k) * 5;
            if base + 5 <= cols {
                build_group_lut(lut, x[base], x[base + 1], x[base + 2], x[base + 3], x[base + 4]);
            } else {
                let mut tmp = [0.0f32; 5];
                let rem = cols - base;
                tmp[..rem].copy_from_slice(&x[base..cols]);
                build_group_lut(lut, tmp[0], tmp[1], tmp[2], tmp[3], tmp[4]);
            }
        }

        let tile = TileParams {
            row_bytes,
            g0,
            count,
            first_tile: g0 == 0,
            last_tile: g0 + count == row_bytes,
            scale,
        };
        if count == TILE_GROUPS {
            accum16(&luts, packed_rows, out, tile);
        } else {
            accum_rem(&luts, packed_rows, out, tile);
        }
        g0 += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use karikari_core::quant::pack_ternary5;

    fn reference_matvec(
        packed_rows: &[u8],
        scale: f32,
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let row_bytes = ternary5_byte_len(cols);
        let full_groups = cols / 5;
        let rem = cols % 5;
        let mut out = vec![0.0f32; rows];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &packed_rows[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = 0.0f64;
            let mut c = 0usize;
            for &byte in &row[..full_groups] {
                if byte < 243 {
                    let mut code = byte;
                    for k in 0..5 {
                        let digit = code % 3;
                        code /= 3;
                        match digit {
                            0 => acc -= x[c + k] as f64,
                            2 => acc += x[c + k] as f64,
                            _ => {}
                        }
                    }
                }
                c += 5;
            }
            if rem > 0 && row[full_groups] < 243 {
                let mut code = row[full_groups];
                for k in 0..rem {
                    let digit = code % 3;
                    code /= 3;
                    match digit {
                        0 => acc -= x[c + k] as f64,
                        2 => acc += x[c + k] as f64,
                        _ => {}
                    }
                }
            }
            *slot = (acc * (scale as f64)) as f32;
        }
        out
    }

    #[test]
    fn ternary5_matvec_matches_reference_across_shapes() {
        let shapes = [
            (0, 0),
            (0, 17),
            (5, 0),
            (1, 1),
            (1, 5),
            (1, 7),
            (4, 13),
            (8, 80),
            (9, 1),
            (9, 45),
            (9, 80),
            (9, 85),
            (12, 160),
            (13, 163),
            (37, 257),
            (67, 133),
        ];
        let mut state = 0x5A17_C0DE_1234_9876u64;
        for (rows, cols) in shapes {
            let mut packed = Vec::new();
            for _ in 0..rows {
                let mut row = Vec::with_capacity(cols);
                for _ in 0..cols {
                    state =
                        state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    row.push(((state >> 61) % 3) as i8 - 1);
                }
                packed.extend_from_slice(&pack_ternary5(&row));
            }
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 - (cols as f32) * 0.5) * 0.03).collect();
            let scale = if rows % 2 == 0 { 0.375f32 } else { -0.25f32 };
            let expected = reference_matvec(&packed, scale, rows, cols, &x);
            let mut got = vec![f32::NAN; rows];
            ternary5_matvec(&packed, scale, rows, cols, &x, &mut got);

            for r in 0..rows {
                assert!(got[r].is_finite(), "shape ({rows},{cols}) row {r} not finite");
                assert!(
                    (got[r] - expected[r]).abs() < 1e-4,
                    "shape ({rows},{cols}) row {r}: got={}, expected={}",
                    got[r],
                    expected[r]
                );
            }
        }
    }

    #[test]
    fn ternary5_matvec_all_243_valid_bytes_and_malformed_bytes_are_safe() {
        let rows = 12;
        let cols = 120; // 24 groups (> TILE_GROUPS)
        let row_bytes = ternary5_byte_len(cols);
        let mut packed = vec![0u8; rows * row_bytes];
        for (idx, b) in packed.iter_mut().enumerate() {
            *b = (idx % 256) as u8; // includes invalid bytes 243..=255
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let scale = 0.5f32;
        let expected = reference_matvec(&packed, scale, rows, cols, &x);
        let mut got = vec![0.0f32; rows];
        ternary5_matvec(&packed, scale, rows, cols, &x, &mut got);
        for r in 0..rows {
            assert!(
                (got[r] - expected[r]).abs() < 1e-5,
                "row {r}: got={}, expected={}",
                got[r],
                expected[r]
            );
        }

        // Also test tiny-row path with malformed bytes >= 243.
        let tiny_rows = 3;
        let expected_tiny =
            reference_matvec(&packed[..tiny_rows * row_bytes], scale, tiny_rows, cols, &x);
        let mut got_tiny = vec![0.0f32; tiny_rows];
        ternary5_matvec(
            &packed[..tiny_rows * row_bytes],
            scale,
            tiny_rows,
            cols,
            &x,
            &mut got_tiny,
        );
        for r in 0..tiny_rows {
            assert!((got_tiny[r] - expected_tiny[r]).abs() < 1e-5);
        }
    }
}
