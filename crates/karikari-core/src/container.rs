//! Minimal zero-copy binary container header (`KKTS`) for bundled G2P + acoustic models.

use crate::QuantKind;

pub const MAGIC: [u8; 4] = *b"KKTS";
pub const FORMAT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u16),
    InvalidQuantKind(u8),
}

/// Fixed 16-byte little-endian header at the start of a `.kkts` bundle.
///
/// Layout:
/// - `0..4`: magic `"KKTS"`
/// - `4..6`: format version (`u16`)
/// - `6`: default weight quantization tag (`QuantKind`)
/// - `7`: flags (`u8`)
/// - `8..12`: number of tensor/section records (`u32`)
/// - `12..16`: reserved (`u32`, must be 0 in v1)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub version: u16,
    pub default_quant: QuantKind,
    pub flags: u8,
    pub section_count: u32,
}

impl Header {
    #[optimize(size)]
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(&MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6] = self.default_quant as u8;
        buf[7] = self.flags;
        buf[8..12].copy_from_slice(&self.section_count.to_le_bytes());
        buf
    }

    #[optimize(size)]
    pub fn parse(bytes: &[u8]) -> Result<Self, ContainerError> {
        if bytes.len() < HEADER_SIZE {
            return Err(ContainerError::TooShort);
        }
        if bytes[0..4] != MAGIC {
            return Err(ContainerError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != FORMAT_VERSION {
            return Err(ContainerError::UnsupportedVersion(version));
        }
        let default_quant =
            QuantKind::from_u8(bytes[6]).ok_or(ContainerError::InvalidQuantKind(bytes[6]))?;
        let flags = bytes[7];
        let section_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        Ok(Self { version, default_quant, flags, section_count })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip() {
        let h = Header {
            version: FORMAT_VERSION,
            default_quant: QuantKind::Ternary5,
            flags: 0x03,
            section_count: 12,
        };
        let bytes = h.to_bytes();
        assert_eq!(Header::parse(&bytes), Ok(h));
    }

    #[test]
    fn header_rejects_bad_magic() {
        let bytes = [0u8; HEADER_SIZE];
        assert_eq!(Header::parse(&bytes), Err(ContainerError::BadMagic));
    }
}
