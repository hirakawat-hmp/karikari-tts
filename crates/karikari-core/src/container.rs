//! Minimal zero-copy binary container (`KKTS`) for bundled G2P, duration, and acoustic models.
//!
//! Layout (little-endian):
//! - Fixed 16-byte [`Header`]:
//!   - `0..4`: magic `"KKTS"`
//!   - `4..6`: format version (`u16`, currently `1`)
//!   - `6`: default weight quantization tag ([`QuantKind`])
//!   - `7`: flags (`u8`)
//!   - `8..12`: `section_count` (`u32`)
//!   - `12..16`: reserved (`u32`, `0` in v1)
//! - Section table (`section_count * 16` bytes), each entry:
//!   - `0..4`: [`SectionKind`] (`u32`)
//!   - `4..8`: section-specific `flags` (`u32`)
//!   - `8..12`: byte `offset` from start of buffer (`u32`)
//!   - `12..16`: byte `length` (`u32`)
//! - 4-byte aligned section payloads.

use alloc::vec::Vec;

use crate::QuantKind;

pub const MAGIC: [u8; 4] = *b"KKTS";
pub const FORMAT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 16;
pub const SECTION_ENTRY_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u16),
    InvalidQuantKind(u8),
    InvalidSectionKind(u32),
    TruncatedSectionTable,
    SectionOutOfBounds,
    DuplicateSection(SectionKind),
}

/// Identifies each logical payload bundled inside a `.kkts` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SectionKind {
    /// Quantized neural acoustic model (`HybridConvRgLruBit158`).
    AcousticModel = 1,
    /// Quantized neural duration predictor (`DurationRgLruBit158`).
    DurationModel = 2,
    /// Zero-copy `KKGD` Japanese G2P exception dictionary.
    G2pDict = 3,
    /// Optional UTF-8 JSON or plain-text model metadata (voices, build info).
    Metadata = 4,
}

impl SectionKind {
    #[optimize(size)]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::AcousticModel),
            2 => Some(Self::DurationModel),
            3 => Some(Self::G2pDict),
            4 => Some(Self::Metadata),
            _ => None,
        }
    }
}

/// Fixed 16-byte little-endian header at the start of a `.kkts` bundle.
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

/// Validated directory record for one section inside a `.kkts` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionEntry {
    pub kind: SectionKind,
    pub flags: u32,
    pub offset: u32,
    pub length: u32,
}

/// Zero-copy validated view over a `.kkts` container buffer.
#[derive(Debug, Clone)]
pub struct ContainerView<'a> {
    header: Header,
    data: &'a [u8],
    entries: Vec<SectionEntry>,
}

impl<'a> ContainerView<'a> {
    #[optimize(size)]
    pub fn parse(data: &'a [u8]) -> Result<Self, ContainerError> {
        let header = Header::parse(data)?;
        let count = header.section_count as usize;
        let table_bytes =
            count.checked_mul(SECTION_ENTRY_SIZE).ok_or(ContainerError::TruncatedSectionTable)?;
        let table_end =
            HEADER_SIZE.checked_add(table_bytes).ok_or(ContainerError::TruncatedSectionTable)?;
        if data.len() < table_end {
            return Err(ContainerError::TruncatedSectionTable);
        }

        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let base = HEADER_SIZE + i * SECTION_ENTRY_SIZE;
            let raw_kind =
                u32::from_le_bytes([data[base], data[base + 1], data[base + 2], data[base + 3]]);
            let kind = SectionKind::from_u32(raw_kind)
                .ok_or(ContainerError::InvalidSectionKind(raw_kind))?;
            if entries.iter().any(|e: &SectionEntry| e.kind == kind) {
                return Err(ContainerError::DuplicateSection(kind));
            }
            let flags = u32::from_le_bytes([
                data[base + 4],
                data[base + 5],
                data[base + 6],
                data[base + 7],
            ]);
            let offset = u32::from_le_bytes([
                data[base + 8],
                data[base + 9],
                data[base + 10],
                data[base + 11],
            ]);
            let length = u32::from_le_bytes([
                data[base + 12],
                data[base + 13],
                data[base + 14],
                data[base + 15],
            ]);
            let off = offset as usize;
            let len = length as usize;
            let end = off.checked_add(len).ok_or(ContainerError::SectionOutOfBounds)?;
            if off < table_end || end > data.len() {
                return Err(ContainerError::SectionOutOfBounds);
            }
            entries.push(SectionEntry { kind, flags, offset, length });
        }

        Ok(Self { header, data, entries })
    }

    #[inline]
    pub const fn header(&self) -> Header {
        self.header
    }

    #[inline]
    pub fn entries(&self) -> &[SectionEntry] {
        &self.entries
    }

    /// Returns `(flags, payload_slice)` for the requested section kind if present.
    #[optimize(size)]
    pub fn section(&self, kind: SectionKind) -> Option<(u32, &'a [u8])> {
        self.entries.iter().find(|e| e.kind == kind).map(|e| {
            let start = e.offset as usize;
            let end = start + e.length as usize;
            (e.flags, &self.data[start..end])
        })
    }
}

/// Builder that packs multiple typed sections into a `.kkts` binary container.
#[derive(Debug, Clone)]
pub struct ContainerBuilder {
    default_quant: QuantKind,
    flags: u8,
    sections: Vec<(SectionKind, u32, Vec<u8>)>,
}

impl ContainerBuilder {
    #[optimize(size)]
    pub fn new(default_quant: QuantKind, flags: u8) -> Self {
        Self { default_quant, flags, sections: Vec::new() }
    }

    #[optimize(size)]
    pub fn add_section(&mut self, kind: SectionKind, flags: u32, payload: Vec<u8>) -> &mut Self {
        if let Some(existing) = self.sections.iter_mut().find(|(k, _, _)| *k == kind) {
            *existing = (kind, flags, payload);
        } else {
            self.sections.push((kind, flags, payload));
        }
        self
    }

    #[optimize(size)]
    pub fn build(&self) -> Vec<u8> {
        let count = self.sections.len();
        let table_end = HEADER_SIZE + count * SECTION_ENTRY_SIZE;
        let mut cursor = table_end;
        let mut offsets = Vec::with_capacity(count);
        for (_, _, payload) in &self.sections {
            let aligned = (cursor + 3) & !3;
            offsets.push(aligned);
            cursor = aligned + payload.len();
        }

        let mut out = Vec::with_capacity(cursor);
        let header = Header {
            version: FORMAT_VERSION,
            default_quant: self.default_quant,
            flags: self.flags,
            section_count: count as u32,
        };
        out.extend_from_slice(&header.to_bytes());
        for ((kind, flags, payload), &offset) in self.sections.iter().zip(&offsets) {
            out.extend_from_slice(&(*kind as u32).to_le_bytes());
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&(offset as u32).to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        }
        for ((_, _, payload), &offset) in self.sections.iter().zip(&offsets) {
            while out.len() < offset {
                out.push(0);
            }
            out.extend_from_slice(payload);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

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

    #[test]
    fn container_roundtrip_multiple_sections() {
        let mut builder = ContainerBuilder::new(QuantKind::Ternary5, 0x01);
        builder.add_section(SectionKind::AcousticModel, 7, vec![1, 2, 3]);
        builder.add_section(SectionKind::DurationModel, 0, vec![4, 5, 6, 7, 8]);
        builder.add_section(SectionKind::G2pDict, 2, vec![9]);
        let bytes = builder.build();

        let view = ContainerView::parse(&bytes).expect("valid container");
        assert_eq!(view.header().section_count, 3);
        assert_eq!(view.section(SectionKind::AcousticModel), Some((7, &[1u8, 2, 3][..])));
        assert_eq!(view.section(SectionKind::DurationModel), Some((0, &[4u8, 5, 6, 7, 8][..])));
        assert_eq!(view.section(SectionKind::G2pDict), Some((2, &[9u8][..])));
        assert_eq!(view.section(SectionKind::Metadata), None);
    }

    #[test]
    fn container_rejects_oob_and_bad_section_kind() {
        let mut builder = ContainerBuilder::new(QuantKind::Ternary5, 0);
        builder.add_section(SectionKind::AcousticModel, 0, vec![1, 2, 3, 4]);
        let mut bytes = builder.build();
        // Truncate payload
        bytes.pop();
        assert_eq!(ContainerView::parse(&bytes).unwrap_err(), ContainerError::SectionOutOfBounds);

        // Bad section kind
        let mut bad = builder.build();
        bad[HEADER_SIZE..HEADER_SIZE + 4].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(ContainerView::parse(&bad).unwrap_err(), ContainerError::InvalidSectionKind(99));
    }
}
