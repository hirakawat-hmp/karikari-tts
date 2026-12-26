//! Pure `#![no_std]` single-precision math helpers for DSP and vocoder kernels.
//!
//! All transcendentals perform range reduction and polynomial evaluation in `f64`
//! so that `f32` outputs stay well below `1e-6` relative/absolute error without
//! requiring `libm` or any external crate dependencies.

use core::f64::consts::{FRAC_2_PI, LN_2, SQRT_2};

const INV_LN_2: f64 = core::f64::consts::LOG2_E;

// High-precision split of pi/2 = PIO2_HI + PIO2_LO:
// PIO2_HI has its lower 21 significand bits zeroed so `q * PIO2_HI` is exact for |q| < 2^21.
const PIO2_HI: f64 = f64::from_bits(0x3ff9_21fb_5440_0000); // 1.57079632673412561417e+00
const PIO2_LO: f64 = f64::from_bits(0x3dd0_b461_1a62_6331); // 6.07710050650619224932e-11

/// Largest `f32` magnitude that can have a fractional part (`2^23`).
const F32_INT_THRESHOLD: f32 = 8_388_608.0;

/// Returns the largest integer less than or equal to `x`.
#[inline]
#[optimize(speed)]
pub fn floorf(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 || x.abs() >= F32_INT_THRESHOLD {
        return x;
    }
    let i = x as i32;
    let f = i as f32;
    if f > x { f - 1.0 } else { f }
}

/// Returns the nearest integer to `x`, rounding half-way cases away from `0.0`.
#[inline]
#[optimize(speed)]
pub fn roundf(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 || x.abs() >= F32_INT_THRESHOLD {
        return x;
    }
    let xd = x as f64;
    let shifted = if xd >= 0.0 { xd + 0.5 } else { xd - 0.5 };
    let r = (shifted as i64) as f32;
    if r == 0.0 { 0.0f32.copysign(x) } else { r }
}

/// Computes the square root of `x`.
#[inline]
#[optimize(speed)]
pub fn sqrtf(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let xd = x as f64;
    let bits = xd.to_bits();
    let exp = ((bits >> 52) as i64) - 1023;
    let half_exp = (exp >> 1) + 1023;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    let mut y = f64::from_bits(((half_exp as u64) << 52) | (mant >> 1));
    if (exp & 1) != 0 {
        y *= SQRT_2;
    }
    // Four Newton-Raphson steps converge to full f64 precision (~1e-16).
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y as f32
}

/// Computes `e^x` for `f32`.
#[inline]
#[optimize(speed)]
pub fn expf(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 88.722_84 {
        return f32::INFINITY;
    }
    if x <= -103.972_08 {
        return 0.0;
    }
    let xd = x as f64;
    let scaled = xd * INV_LN_2;
    let k = if scaled >= 0.0 { (scaled + 0.5) as i32 } else { (scaled - 0.5) as i32 };
    let r = xd - (k as f64) * LN_2;

    // Horner evaluation of degree-10 Taylor polynomial on [-ln(2)/2, ln(2)/2].
    // Truncation error <= 0.347^11 / 11! < 6e-13.
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5_040.0
                                    + r * (1.0 / 40_320.0
                                        + r * (1.0 / 362_880.0 + r * (1.0 / 3_628_800.0))))))))));

    let pow2 = f64::from_bits(((k + 1023) as u64) << 52);
    (poly * pow2) as f32
}

/// Computes the natural logarithm `ln(x)` for `f32`.
#[inline]
#[optimize(speed)]
pub fn lnf(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let xd = x as f64;
    let bits = xd.to_bits();
    let mut e = ((bits >> 52) as i32) - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // Artanh series: m in [sqrt(2)/2, sqrt(2)), so |t| <= 0.1716, t^2 <= 0.02944.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0
        + t2 * (1.0 / 3.0
            + t2 * (1.0 / 5.0
                + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0))))));
    ((e as f64) * LN_2 + 2.0 * t * poly) as f32
}

#[inline]
#[optimize(speed)]
fn sin_kernel(r: f64) -> f64 {
    let r2 = r * r;
    r * (1.0
        + r2 * (-1.0 / 6.0
            + r2 * (1.0 / 120.0
                + r2 * (-1.0 / 5_040.0
                    + r2 * (1.0 / 362_880.0
                        + r2 * (-1.0 / 39_916_800.0 + r2 * (1.0 / 6_227_020_800.0)))))))
}

#[inline]
#[optimize(speed)]
fn cos_kernel(r: f64) -> f64 {
    let r2 = r * r;
    1.0 + r2
        * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0 + r2 * (1.0 / 479_001_600.0))))))
}

/// Computes `(sin(x), cos(x))` simultaneously with quadrant range reduction.
#[inline]
#[optimize(speed)]
pub fn sincosf(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let xd = x as f64;
    let q_scaled = xd * FRAC_2_PI;
    let q = if q_scaled >= 0.0 { (q_scaled + 0.5) as i64 } else { (q_scaled - 0.5) as i64 };
    let qf = q as f64;
    let r = (xd - qf * PIO2_HI) - qf * PIO2_LO;

    let s = sin_kernel(r);
    let c = cos_kernel(r);

    match q & 3 {
        0 => (s as f32, c as f32),
        1 => (c as f32, (-s) as f32),
        2 => ((-s) as f32, (-c) as f32),
        _ => ((-c) as f32, s as f32),
    }
}

/// Computes `sin(x)` for `f32`.
#[inline]
#[optimize(speed)]
pub fn sinf(x: f32) -> f32 {
    sincosf(x).0
}

/// Computes `cos(x)` for `f32`.
#[inline]
#[optimize(speed)]
pub fn cosf(x: f32) -> f32 {
    sincosf(x).1
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    #[test]
    fn floorf_matches_std_exactly() {
        let cases = [
            -8_388_609.0f32,
            -8_388_608.0,
            -8_388_607.5,
            -100.7,
            -2.0,
            -1.5,
            -0.5,
            -1e-7,
            -0.0,
            0.0,
            1e-7,
            0.49999997,
            0.5,
            1.5,
            2.0,
            100.7,
            8_388_607.5,
            8_388_608.0,
            8_388_609.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for &x in &cases {
            let got = floorf(x);
            let want = x.floor();
            assert_eq!(got.to_bits(), want.to_bits(), "floorf({x})={got}, want {want}");
        }
        assert!(floorf(f32::NAN).is_nan());
    }

    #[test]
    fn roundf_matches_std_exactly() {
        let cases = [
            -8_388_609.0f32,
            -8_388_608.0,
            -8_388_607.5,
            -2.5,
            -1.5,
            -0.5,
            -0.49999997,
            -0.1,
            -0.0,
            0.0,
            0.1,
            0.49999997,
            0.5,
            1.5,
            2.5,
            8_388_607.5,
            8_388_608.0,
            8_388_609.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for &x in &cases {
            let got = roundf(x);
            let want = x.round();
            assert_eq!(got.to_bits(), want.to_bits(), "roundf({x})={got}, want {want}");
        }
        assert!(roundf(f32::NAN).is_nan());
    }

    #[test]
    fn sqrtf_within_1e6_of_std() {
        let special = [
            0.0f32,
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE * 0.25, // subnormal
            1e-12,
            0.25,
            0.5,
            1.0,
            2.0,
            3.0,
            4.0,
            100.0,
            1e10,
            1e30,
            f32::MAX,
        ];
        for &x in &special {
            let got = sqrtf(x);
            let want = x.sqrt();
            let err = if want == 0.0 { (got - want).abs() } else { (got - want).abs() / want };
            assert!(err <= 1e-6, "sqrtf({x})={got}, want={want}, rel_err={err}");
        }
        for i in 1..=10_000 {
            let x = (i as f32) * 0.0137;
            let got = sqrtf(x);
            let want = x.sqrt();
            let rel = (got - want).abs() / want;
            assert!(rel <= 1e-6, "sqrtf({x})={got}, want={want}, rel={rel}");
        }
        assert!(sqrtf(-1.0).is_nan());
        assert!(sqrtf(f32::NAN).is_nan());
        assert_eq!(sqrtf(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn expf_within_1e6_of_std() {
        for i in -8500..=8500 {
            let x = (i as f32) * 0.01;
            let got = expf(x);
            let want = x.exp();
            let rel = (got - want).abs() / want.max(f32::MIN_POSITIVE);
            assert!(rel <= 1e-6, "expf({x})={got}, want={want}, rel={rel}");
        }
        assert_eq!(expf(100.0), f32::INFINITY);
        assert_eq!(expf(-200.0), 0.0);
        assert!(expf(f32::NAN).is_nan());
    }

    #[test]
    fn lnf_within_1e6_of_std() {
        let mut x = 1e-35f32;
        while x < 1e35 {
            let got = lnf(x);
            let want = x.ln();
            let err = (got - want).abs() / want.abs().max(1.0);
            assert!(err <= 1e-6, "lnf({x})={got}, want={want}, err={err}");
            x *= 1.037;
        }
        for i in 1..=2000 {
            let v = 0.5 + (i as f32) * 0.001;
            let got = lnf(v);
            let want = v.ln();
            let err = (got - want).abs();
            assert!(err <= 1e-6, "lnf({v})={got}, want={want}, err={err}");
        }
        assert_eq!(lnf(0.0), f32::NEG_INFINITY);
        assert_eq!(lnf(f32::INFINITY), f32::INFINITY);
        assert!(lnf(-0.1).is_nan());
        assert!(lnf(f32::NAN).is_nan());
    }

    #[test]
    fn sinf_cosf_within_1e6_of_std() {
        for i in -20_000..=20_000 {
            let x = (i as f32) * 0.0173;
            let s_got = sinf(x);
            let s_want = x.sin();
            let c_got = cosf(x);
            let c_want = x.cos();
            assert!((s_got - s_want).abs() <= 1e-6, "sinf({x})={s_got}, want={s_want}");
            assert!((c_got - c_want).abs() <= 1e-6, "cosf({x})={c_got}, want={c_want}");
        }
        // Large arguments typical of high-harmonic phase angles.
        for &x in &[-10_000.0f32, -1234.567, 1234.567, 10_000.0, 100_000.0] {
            assert!((sinf(x) - x.sin()).abs() <= 1e-6, "sinf({x})");
            assert!((cosf(x) - x.cos()).abs() <= 1e-6, "cosf({x})");
        }
        assert!(sinf(f32::NAN).is_nan());
        assert!(cosf(f32::INFINITY).is_nan());
    }
}
