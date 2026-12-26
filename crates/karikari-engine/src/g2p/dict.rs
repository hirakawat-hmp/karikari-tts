//! Zero-copy compact binary exception dictionary (`KKGD`).
//!
//! Binary layout (little-endian):
//! - Header (16 bytes):
//!   - `0..4`: magic `"KKGD"`
//!   - `4..6`: format version (`u16`, currently `1`)
//!   - `6..8`: flags (`u16`, `0` in v1)
//!   - `8..12`: `entry_count` (`u32`)
//!   - `12..16`: `bucket_count` (`u32`, `0` only when `entry_count == 0`)
//! - Offset table (when `bucket_count > 0`):
//!   - `(bucket_count + 1)` little-endian `u32` byte offsets into the packed entry pool.
//! - Packed key/value pool:
//!   - Each bucket slice `pool[offsets[b]..offsets[b + 1]]` contains entries sorted
//!     lexicographically by UTF-8 `surface` bytes:
//!     - `key_len`: LEB128 varint
//!     - `val_len`: LEB128 varint
//!     - `accent`: `u8` (Tokyo Japanese accent nucleus; `0` = heiban)
//!     - `key_bytes`: `[u8; key_len]` (UTF-8 surface)
//!     - `val_bytes`: `[u8; val_len]` (UTF-8 katakana reading)
//!
//! Lookups perform zero heap allocations and use zero `unsafe` code.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

pub const MAGIC: [u8; 4] = *b"KKGD";
pub const FORMAT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 16;

/// Errors returned when validating a `KKGD` binary dictionary buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u16),
    UnsupportedFlags(u16),
    InvalidBucketCount,
    Truncated,
    InvalidOffsets,
    InvalidEntry,
    InvalidUtf8,
    EntryCountMismatch { expected: u32, actual: u32 },
}

/// Zero-copy entry returned by [`DictView::get`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictEntry<'a> {
    pub kana: &'a str,
    pub accent: u8,
}

impl<'a> DictEntry<'a> {
    /// Returns `(kana, accent)` as a tuple.
    #[inline]
    pub const fn as_tuple(self) -> (&'a str, u8) {
        (self.kana, self.accent)
    }
}

/// Computes the 32-bit FNV-1a hash of `bytes`.
#[optimize(size)]
pub const fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u32;
        hash = hash.wrapping_mul(0x0100_0193);
        i += 1;
    }
    hash
}

#[optimize(size)]
fn encode_varint(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

#[optimize(size)]
fn decode_varint(bytes: &[u8], cursor: &mut usize) -> Option<usize> {
    let mut result: usize = 0;
    let mut shift: u32 = 0;
    loop {
        let &byte = bytes.get(*cursor)?;
        *cursor += 1;
        let low = (byte & 0x7F) as usize;
        if shift >= usize::BITS {
            return None;
        }
        let shifted = low.checked_shl(shift)?;
        result |= shifted;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
}

#[optimize(size)]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Builder that serializes surface -> `(kana, accent)` entries into the compact `KKGD` format.
#[derive(Debug, Clone, Default)]
pub struct DictBuilder {
    entries: Vec<(String, String, u8)>,
    bucket_count_override: Option<u32>,
}

impl DictBuilder {
    /// Creates an empty [`DictBuilder`].
    #[optimize(size)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the hash bucket count (useful for tuning load factor or testing collisions).
    #[optimize(size)]
    pub fn with_bucket_count(mut self, bucket_count: u32) -> Self {
        self.bucket_count_override = Some(bucket_count);
        self
    }

    /// Inserts a dictionary entry. Duplicate surfaces are deduplicated on [`Self::build`]
    /// with the last insertion winning.
    #[optimize(size)]
    pub fn insert(&mut self, surface: impl Into<String>, kana: impl Into<String>, accent: u8) {
        self.entries.push((surface.into(), kana.into(), accent));
    }

    /// Serializes all entries into a compact `KKGD` binary buffer.
    #[optimize(size)]
    pub fn build(&self) -> Vec<u8> {
        if self.entries.is_empty() {
            let mut out = Vec::with_capacity(HEADER_SIZE);
            out.extend_from_slice(&MAGIC);
            out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u32.to_le_bytes()); // entry_count
            out.extend_from_slice(&0u32.to_le_bytes()); // bucket_count
            return out;
        }

        // Deduplicate by surface (last write wins), keeping deterministic order via stable sort.
        let mut indexed: Vec<(usize, &str, &str, u8)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(idx, (s, k, a))| (idx, s.as_str(), k.as_str(), *a))
            .collect();
        indexed.sort_by(|a, b| a.1.as_bytes().cmp(b.1.as_bytes()).then(a.0.cmp(&b.0)));

        let mut deduped: Vec<(&str, &str, u8)> = Vec::with_capacity(indexed.len());
        for (_, surface, kana, accent) in indexed {
            if let Some(last) = deduped.last_mut()
                && last.0 == surface
            {
                last.1 = kana;
                last.2 = accent;
            } else {
                deduped.push((surface, kana, accent));
            }
        }

        let entry_count = deduped.len();
        let bucket_count: usize = match self.bucket_count_override {
            Some(b) if b > 0 => b as usize,
            _ => {
                // Target ~3-4 entries per bucket => ~1 byte/entry index overhead.
                let target = (entry_count / 4).max(1);
                target.next_power_of_two()
            }
        };

        let mut buckets: Vec<Vec<(&str, &str, u8)>> = vec![Vec::new(); bucket_count];
        for entry in deduped {
            let b = (fnv1a_32(entry.0.as_bytes()) as usize) % bucket_count;
            buckets[b].push(entry);
        }

        // Entries in each bucket are already sorted because `deduped` is sorted by surface bytes.
        let mut offsets: Vec<u32> = Vec::with_capacity(bucket_count + 1);
        let mut pool: Vec<u8> = Vec::new();
        offsets.push(0);

        for bucket in &buckets {
            for &(surface, kana, accent) in bucket {
                encode_varint(surface.len(), &mut pool);
                encode_varint(kana.len(), &mut pool);
                pool.push(accent);
                pool.extend_from_slice(surface.as_bytes());
                pool.extend_from_slice(kana.as_bytes());
            }
            let end = u32::try_from(pool.len()).expect("KKGD pool exceeds 4 GiB");
            offsets.push(end);
        }

        let total_len = HEADER_SIZE + (bucket_count + 1) * 4 + pool.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&(entry_count as u32).to_le_bytes());
        out.extend_from_slice(&(bucket_count as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&pool);
        out
    }
}

/// Zero-copy read-only view over a validated `KKGD` binary dictionary buffer.
#[derive(Debug, Clone, Copy)]
pub struct DictView<'a> {
    bytes: &'a [u8],
    entry_count: u32,
    bucket_count: usize,
    offsets_bytes: &'a [u8],
    pool: &'a [u8],
}

impl<'a> DictView<'a> {
    /// Parses and thoroughly validates a `KKGD` binary dictionary without allocating.
    #[optimize(size)]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, DictError> {
        if bytes.len() < HEADER_SIZE {
            return Err(DictError::TooShort);
        }
        if bytes[0..4] != MAGIC {
            return Err(DictError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != FORMAT_VERSION {
            return Err(DictError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        if flags != 0 {
            return Err(DictError::UnsupportedFlags(flags));
        }
        let entry_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let bucket_count_u32 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);

        if bucket_count_u32 == 0 {
            if entry_count != 0 {
                return Err(DictError::InvalidBucketCount);
            }
            if bytes.len() != HEADER_SIZE {
                return Err(DictError::InvalidOffsets);
            }
            return Ok(Self {
                bytes,
                entry_count: 0,
                bucket_count: 0,
                offsets_bytes: &[],
                pool: &[],
            });
        }

        let bucket_count = bucket_count_u32 as usize;
        let offset_entries = bucket_count.checked_add(1).ok_or(DictError::InvalidBucketCount)?;
        let offset_table_len = offset_entries.checked_mul(4).ok_or(DictError::Truncated)?;
        let pool_start = HEADER_SIZE.checked_add(offset_table_len).ok_or(DictError::Truncated)?;
        if bytes.len() < pool_start {
            return Err(DictError::Truncated);
        }

        let offsets_bytes = &bytes[HEADER_SIZE..pool_start];
        let pool = &bytes[pool_start..];

        // Validate offset table monotonicity and every bucket entry's bounds + UTF-8.
        let mut prev_off = read_u32_le(offsets_bytes, 0).ok_or(DictError::InvalidOffsets)? as usize;
        if prev_off != 0 {
            return Err(DictError::InvalidOffsets);
        }

        let mut parsed_entries: u32 = 0;
        for b in 0..bucket_count {
            let next_off =
                read_u32_le(offsets_bytes, (b + 1) * 4).ok_or(DictError::InvalidOffsets)? as usize;
            if next_off < prev_off || next_off > pool.len() {
                return Err(DictError::InvalidOffsets);
            }
            let bucket_slice = &pool[prev_off..next_off];
            let mut cursor = 0usize;
            while cursor < bucket_slice.len() {
                let key_len =
                    decode_varint(bucket_slice, &mut cursor).ok_or(DictError::InvalidEntry)?;
                let val_len =
                    decode_varint(bucket_slice, &mut cursor).ok_or(DictError::InvalidEntry)?;
                // 1 byte accent
                if cursor >= bucket_slice.len() {
                    return Err(DictError::InvalidEntry);
                }
                cursor += 1;

                let key_end = cursor.checked_add(key_len).ok_or(DictError::InvalidEntry)?;
                let key_bytes = bucket_slice.get(cursor..key_end).ok_or(DictError::InvalidEntry)?;
                if core::str::from_utf8(key_bytes).is_err() {
                    return Err(DictError::InvalidUtf8);
                }
                cursor = key_end;

                let val_end = cursor.checked_add(val_len).ok_or(DictError::InvalidEntry)?;
                let val_bytes = bucket_slice.get(cursor..val_end).ok_or(DictError::InvalidEntry)?;
                if core::str::from_utf8(val_bytes).is_err() {
                    return Err(DictError::InvalidUtf8);
                }
                cursor = val_end;

                parsed_entries = parsed_entries.checked_add(1).ok_or(DictError::InvalidEntry)?;
            }
            prev_off = next_off;
        }

        if prev_off != pool.len() {
            return Err(DictError::InvalidOffsets);
        }
        if parsed_entries != entry_count {
            return Err(DictError::EntryCountMismatch {
                expected: entry_count,
                actual: parsed_entries,
            });
        }

        Ok(Self { bytes, entry_count, bucket_count, offsets_bytes, pool })
    }

    /// Looks up `surface` in O(1) expected time with zero heap allocations.
    #[optimize(size)]
    pub fn get(&self, surface: &str) -> Option<DictEntry<'a>> {
        if self.bucket_count == 0 {
            return None;
        }
        let target = surface.as_bytes();
        let bucket = (fnv1a_32(target) as usize) % self.bucket_count;
        let start = read_u32_le(self.offsets_bytes, bucket * 4)? as usize;
        let end = read_u32_le(self.offsets_bytes, (bucket + 1) * 4)? as usize;
        let slice = self.pool.get(start..end)?;

        let mut cursor = 0usize;
        while cursor < slice.len() {
            let key_len = decode_varint(slice, &mut cursor)?;
            let val_len = decode_varint(slice, &mut cursor)?;
            let accent = *slice.get(cursor)?;
            cursor += 1;

            let key_end = cursor.checked_add(key_len)?;
            let key_bytes = slice.get(cursor..key_end)?;
            cursor = key_end;

            let val_end = cursor.checked_add(val_len)?;
            let val_bytes = slice.get(cursor..val_end)?;
            cursor = val_end;

            match key_bytes.cmp(target) {
                Ordering::Equal => {
                    let kana = core::str::from_utf8(val_bytes).ok()?;
                    return Some(DictEntry { kana, accent });
                }
                Ordering::Greater => {
                    // Bucket entries are sorted lexicographically; early exit on miss.
                    return None;
                }
                Ordering::Less => {}
            }
        }
        None
    }

    /// Number of entries in the dictionary.
    #[inline]
    pub const fn len(&self) -> usize {
        self.entry_count as usize
    }

    /// Returns `true` if the dictionary contains zero entries.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    /// Number of hash buckets in the dictionary.
    #[inline]
    pub const fn bucket_count(&self) -> usize {
        self.bucket_count
    }

    /// Total serialized byte length of the backing `KKGD` buffer.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn empty_dict_roundtrip() {
        let bytes = DictBuilder::new().build();
        assert_eq!(bytes.len(), HEADER_SIZE);
        let view = DictView::parse(&bytes).expect("valid empty dict");
        assert!(view.is_empty());
        assert_eq!(view.len(), 0);
        assert_eq!(view.get("東京"), None);
    }

    #[test]
    fn single_entry_and_missing_keys() {
        let mut b = DictBuilder::new();
        b.insert("東京", "トウキョウ", 0);
        let bytes = b.build();

        let view = DictView::parse(&bytes).expect("valid single-entry dict");
        assert_eq!(view.len(), 1);
        assert_eq!(view.get("東京"), Some(DictEntry { kana: "トウキョウ", accent: 0 }));
        assert_eq!(view.get("大阪"), None);
        assert_eq!(view.get(""), None);
    }

    #[test]
    fn hash_collision_chains_and_overwrite() {
        // Force all entries into a single bucket to thoroughly test collision chains
        // and lexicographic early-exit behavior.
        let mut b = DictBuilder::new().with_bucket_count(1);
        b.insert("今日", "コンニチ", 1);
        b.insert("今日", "キョウ", 1); // overwrite previous
        b.insert("明日", "アシタ", 3);
        b.insert("昨日", "キノウ", 2);
        b.insert("日本", "ニホン", 2);
        b.insert("大人", "オトナ", 0);

        let bytes = b.build();
        let view = DictView::parse(&bytes).expect("valid collided dict");
        assert_eq!(view.bucket_count(), 1);
        assert_eq!(view.len(), 5);
        assert_eq!(view.get("今日"), Some(DictEntry { kana: "キョウ", accent: 1 }));
        assert_eq!(view.get("明日"), Some(DictEntry { kana: "アシタ", accent: 3 }));
        assert_eq!(view.get("昨日"), Some(DictEntry { kana: "キノウ", accent: 2 }));
        assert_eq!(view.get("日本"), Some(DictEntry { kana: "ニホン", accent: 2 }));
        assert_eq!(view.get("大人"), Some(DictEntry { kana: "オトナ", accent: 0 }));
        // Keys sorting before, between, and after existing entries
        assert_eq!(view.get("あ"), None);
        assert_eq!(view.get("中"), None);
        assert_eq!(view.get("龍"), None);
    }

    #[test]
    fn malformed_and_truncated_binaries_rejected() {
        // Too short
        assert_eq!(DictView::parse(&[0u8; 8]).unwrap_err(), DictError::TooShort);

        // Bad magic
        let mut bad_magic = DictBuilder::new().build();
        bad_magic[0] = b'X';
        assert_eq!(DictView::parse(&bad_magic).unwrap_err(), DictError::BadMagic);

        // Unsupported version
        let mut bad_ver = DictBuilder::new().build();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(DictView::parse(&bad_ver).unwrap_err(), DictError::UnsupportedVersion(99));

        // Unsupported flags
        let mut bad_flags = DictBuilder::new().build();
        bad_flags[6..8].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(DictView::parse(&bad_flags).unwrap_err(), DictError::UnsupportedFlags(1));

        // Non-zero entry count with zero buckets
        let mut zero_buckets = DictBuilder::new().build();
        zero_buckets[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(DictView::parse(&zero_buckets).unwrap_err(), DictError::InvalidBucketCount);

        // Truncated valid dict at every possible prefix length
        let mut b = DictBuilder::new();
        b.insert("為替", "カワセ", 0);
        b.insert("相撲", "スモウ", 0);
        b.insert("紅葉", "モミジ", 1);
        let valid = b.build();

        for cut in HEADER_SIZE..valid.len() {
            assert!(
                DictView::parse(&valid[..cut]).is_err(),
                "truncated buffer of len {cut} must fail"
            );
        }

        // Corrupted UTF-8 inside pool
        let mut bad_utf8 = valid.clone();
        let last = bad_utf8.len() - 1;
        bad_utf8[last] = 0xFF;
        assert_eq!(DictView::parse(&bad_utf8).unwrap_err(), DictError::InvalidUtf8);

        // Entry count mismatch
        let mut bad_count = valid.clone();
        bad_count[8..12].copy_from_slice(&999u32.to_le_bytes());
        assert_eq!(
            DictView::parse(&bad_count).unwrap_err(),
            DictError::EntryCountMismatch { expected: 999, actual: 3 }
        );
    }

    #[test]
    fn stress_2000_realistic_japanese_entries() {
        const PREFIXES: [(&str, &str); 50] = [
            ("東", "トウ"),
            ("西", "セイ"),
            ("南", "ナン"),
            ("北", "ホク"),
            ("新", "シン"),
            ("旧", "キュウ"),
            ("大", "ダイ"),
            ("小", "ショウ"),
            ("高", "コウ"),
            ("低", "テイ"),
            ("長", "チョウ"),
            ("短", "タン"),
            ("明", "メイ"),
            ("暗", "アン"),
            ("強", "キョウ"),
            ("弱", "ジャク"),
            ("重", "ジュウ"),
            ("軽", "ケイ"),
            ("早", "ソウ"),
            ("遅", "チ"),
            ("春", "シュン"),
            ("夏", "カ"),
            ("秋", "シュウ"),
            ("冬", "トウ"),
            ("山", "サン"),
            ("川", "セン"),
            ("海", "カイ"),
            ("空", "クウ"),
            ("風", "フウ"),
            ("雨", "ウ"),
            ("雪", "セツ"),
            ("花", "カ"),
            ("木", "モク"),
            ("火", "カ"),
            ("水", "スイ"),
            ("金", "キン"),
            ("土", "ド"),
            ("日", "ニチ"),
            ("月", "ゲツ"),
            ("星", "セイ"),
            ("電", "デン"),
            ("音", "オン"),
            ("光", "コウ"),
            ("心", "シン"),
            ("力", "リョク"),
            ("学", "ガク"),
            ("生", "セイ"),
            ("国", "コク"),
            ("都", "ト"),
            ("市", "シ"),
        ];

        const SUFFIXES: [(&str, &str); 40] = [
            ("京", "キョウ"),
            ("館", "カン"),
            ("局", "キョク"),
            ("所", "ショ"),
            ("院", "イン"),
            ("校", "コウ"),
            ("園", "エン"),
            ("場", "ジョウ"),
            ("室", "シツ"),
            ("堂", "ドウ"),
            ("橋", "キョウ"),
            ("駅", "エキ"),
            ("港", "コウ"),
            ("道", "ドウ"),
            ("線", "セン"),
            ("区", "ク"),
            ("県", "ケン"),
            ("町", "チョウ"),
            ("村", "ソン"),
            ("島", "トウ"),
            ("会", "カイ"),
            ("社", "シャ"),
            ("団", "ダン"),
            ("部", "ブ"),
            ("課", "カ"),
            ("班", "ハン"),
            ("隊", "タイ"),
            ("組", "クミ"),
            ("系", "ケイ"),
            ("式", "シキ"),
            ("法", "ホウ"),
            ("論", "ロン"),
            ("説", "セツ"),
            ("書", "ショ"),
            ("誌", "シ"),
            ("紙", "シ"),
            ("機", "キ"),
            ("器", "キ"),
            ("具", "グ"),
            ("品", "ヒン"),
        ];

        let mut builder = DictBuilder::new();
        let mut expected: Vec<(String, String, u8)> = Vec::with_capacity(2000);

        for (pi, &(p_kanji, p_kana)) in PREFIXES.iter().enumerate() {
            for (si, &(s_kanji, s_kana)) in SUFFIXES.iter().enumerate() {
                let surface = format!("{p_kanji}{s_kanji}");
                let kana = format!("{p_kana}{s_kana}");
                let accent = ((pi * 7 + si * 3) % 5) as u8;
                builder.insert(surface.clone(), kana.clone(), accent);
                expected.push((surface, kana, accent));
            }
        }
        assert_eq!(expected.len(), 2000);

        let bytes = builder.build();
        let view = DictView::parse(&bytes).expect("valid 2000-entry KKGD dict");
        assert_eq!(view.len(), 2000);

        for (surface, kana, accent) in &expected {
            assert_eq!(
                view.get(surface),
                Some(DictEntry { kana: kana.as_str(), accent: *accent }),
                "lookup mismatch for {surface}"
            );
        }
        assert_eq!(view.get("存在しない語"), None);

        // Verify exact deterministic compact size:
        // 16 B header + 2,052 B offsets (512 buckets) + 41,670 B pool = 43,738 B (21.87 B/entry,
        // only 4.03 B/entry overhead over raw UTF-8 surface+kana payload).
        assert_eq!(view.bucket_count(), 512);
        assert_eq!(view.byte_len(), 43_738);
        assert!(view.byte_len() < 45_000);
    }
}
