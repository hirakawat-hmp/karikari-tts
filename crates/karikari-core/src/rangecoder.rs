//! Adaptive binary range coder (the arithmetic of LZMA) for small tables that are decoded once.
//!
//! [`Encoder`] and [`Decoder`] share the trait [`BitCoder`], so that one function describes a format
//! for both directions: the encoder writes the value that it is given and returns it, while the
//! decoder ignores the given value and returns the one that it reads.

use alloc::vec::Vec;

const PROB_BITS: u32 = 11;
const ADAPT_SHIFT: u32 = 4;
const TOP: u32 = 1 << 24;

/// Probability that a bit is 0, in units of 1/2048.
pub type Prob = u16;
pub const PROB_INIT: Prob = 1 << (PROB_BITS - 1);

pub trait BitCoder {
    /// Codes one bit with an adaptive probability.
    fn bit(&mut self, prob: &mut Prob, bit: bool) -> bool;

    /// Codes the `bits` low bits of `value`, most significant first. `probs` holds `1 << bits`
    /// probabilities.
    fn tree(&mut self, probs: &mut [Prob], bits: u32, value: u32) -> u32 {
        let mut node = 1usize;
        for i in (0..bits).rev() {
            let bit = self.bit(&mut probs[node], value >> i & 1 != 0);
            node = node << 1 | usize::from(bit);
        }
        node as u32 - (1 << bits)
    }
}

#[derive(Default)]
pub struct Encoder {
    low: u64,
    range: u32,
    out: Vec<u8>,
}

impl Encoder {
    pub fn new() -> Self {
        Self { low: 0, range: u32::MAX, out: Vec::new() }
    }

    #[optimize(size)]
    fn shift(&mut self) {
        if self.low > u64::from(u32::MAX) {
            for byte in self.out.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
        }
        self.out.push((self.low >> 24) as u8);
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    #[optimize(size)]
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.shift();
        }
        self.out
    }
}

impl BitCoder for Encoder {
    #[optimize(size)]
    fn bit(&mut self, prob: &mut Prob, bit: bool) -> bool {
        let bound = (self.range >> PROB_BITS) * u32::from(*prob);
        if bit {
            self.low += u64::from(bound);
            self.range -= bound;
            *prob -= *prob >> ADAPT_SHIFT;
        } else {
            self.range = bound;
            *prob += ((1 << PROB_BITS) - *prob) >> ADAPT_SHIFT;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.shift();
        }
        bit
    }
}

/// Reads zeros after the end of its input, so that damaged data gives wrong values and no panic.
pub struct Decoder<'a> {
    code: u32,
    range: u32,
    input: &'a [u8],
}

impl<'a> Decoder<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        let mut decoder = Self { code: 0, range: u32::MAX, input };
        for _ in 0..4 {
            decoder.code = decoder.code << 8 | decoder.byte();
        }
        decoder
    }

    fn byte(&mut self) -> u32 {
        match self.input.split_first() {
            Some((&byte, rest)) => {
                self.input = rest;
                byte.into()
            }
            None => 0,
        }
    }
}

impl BitCoder for Decoder<'_> {
    #[optimize(speed)]
    fn bit(&mut self, prob: &mut Prob, _: bool) -> bool {
        let bound = (self.range >> PROB_BITS) * u32::from(*prob);
        let bit = self.code >= bound;
        if bit {
            self.code -= bound;
            self.range -= bound;
            *prob -= *prob >> ADAPT_SHIFT;
        } else {
            self.range = bound;
            *prob += ((1 << PROB_BITS) - *prob) >> ADAPT_SHIFT;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.code = self.code << 8 | self.byte();
        }
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn values_come_back_and_frequent_ones_are_short() {
        let mut state = 1u32;
        let values: Vec<u32> = (0..20_000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if state >> 28 == 0 { state >> 20 & 0xFF } else { 255 }
            })
            .collect();
        let mut probs = vec![PROB_INIT; 256];
        let mut encoder = Encoder::new();
        for &v in &values {
            assert_eq!(encoder.tree(&mut probs, 8, v), v);
        }
        let bytes = encoder.finish();
        assert!(bytes.len() < values.len() / 4, "{} bytes", bytes.len());

        let mut probs = vec![PROB_INIT; 256];
        let mut decoder = Decoder::new(&bytes);
        for &v in &values {
            assert_eq!(decoder.tree(&mut probs, 8, 0), v);
        }
    }
}
