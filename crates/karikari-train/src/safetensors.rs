//! Zero-dependency `.safetensors` reader and binary teacher feature cache format.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;

use karikari_core::ACOUSTIC_DIM;

/// Supported safetensors element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    I64,
    Bool,
}

impl DType {
    #[optimize(size)]
    pub fn from_tag(tag: &str) -> Result<Self, SafeTensorsError> {
        match tag {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "I64" => Ok(Self::I64),
            "BOOL" => Ok(Self::Bool),
            other => Err(SafeTensorsError::UnsupportedDtype(other.to_string())),
        }
    }

    #[inline]
    pub const fn element_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::I64 => 8,
            Self::Bool => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafeTensorsError {
    TruncatedHeaderLength,
    HeaderOutOfBounds { header_len: u64, file_len: usize },
    InvalidUtf8,
    InvalidJson(String),
    UnsupportedDtype(String),
    MissingField { tensor: String, field: &'static str },
    InvalidOffsets { tensor: String, start: usize, end: usize, data_len: usize },
    ShapeByteSizeMismatch { tensor: String, expected: usize, actual: usize },
    DtypeMismatch { expected: &'static str, actual: DType },
}

impl fmt::Display for SafeTensorsError {
    #[optimize(size)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeaderLength => {
                write!(f, "safetensors buffer shorter than 8-byte header length")
            }
            Self::HeaderOutOfBounds { header_len, file_len } => {
                write!(f, "safetensors header length {header_len} exceeds buffer length {file_len}")
            }
            Self::InvalidUtf8 => write!(f, "safetensors JSON header is not valid UTF-8"),
            Self::InvalidJson(msg) => write!(f, "invalid safetensors JSON header: {msg}"),
            Self::UnsupportedDtype(tag) => write!(f, "unsupported safetensors dtype: {tag}"),
            Self::MissingField { tensor, field } => {
                write!(f, "tensor '{tensor}' missing required field '{field}'")
            }
            Self::InvalidOffsets { tensor, start, end, data_len } => write!(
                f,
                "tensor '{tensor}' has invalid data_offsets [{start}, {end}] for data buffer of {data_len} bytes"
            ),
            Self::ShapeByteSizeMismatch { tensor, expected, actual } => write!(
                f,
                "tensor '{tensor}' shape requires {expected} bytes but data_offsets spans {actual} bytes"
            ),
            Self::DtypeMismatch { expected, actual } => {
                write!(f, "dtype mismatch: expected {expected}, got {actual:?}")
            }
        }
    }
}

impl std::error::Error for SafeTensorsError {}

pub use karikari_core::quant::{f16_to_f32, f32_to_f16};

#[derive(Debug, Clone)]
struct TensorInfo {
    dtype: DType,
    shape: Vec<usize>,
    data_offsets: (usize, usize),
}

/// Zero-copy view into a single validated tensor inside a `.safetensors` buffer.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Decodes an `F32` or `F16` tensor into `Vec<f32>`.
    #[optimize(size)]
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, SafeTensorsError> {
        match self.dtype {
            DType::F32 => {
                let mut out = Vec::with_capacity(self.data.len() / 4);
                for &chunk in self.data.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            DType::F16 => {
                let mut out = Vec::with_capacity(self.data.len() / 2);
                for &chunk in self.data.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    out.push(f16_to_f32(bits));
                }
                Ok(out)
            }
            other => Err(SafeTensorsError::DtypeMismatch { expected: "F32 or F16", actual: other }),
        }
    }

    /// Decodes an `I64` tensor into `Vec<i64>`.
    #[optimize(size)]
    pub fn to_i64_vec(&self) -> Result<Vec<i64>, SafeTensorsError> {
        if self.dtype != DType::I64 {
            return Err(SafeTensorsError::DtypeMismatch { expected: "I64", actual: self.dtype });
        }
        let mut out = Vec::with_capacity(self.data.len() / 8);
        for &chunk in self.data.as_chunks::<8>().0 {
            out.push(i64::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Decodes a `BOOL` tensor into `Vec<bool>`.
    #[optimize(size)]
    pub fn to_bool_vec(&self) -> Result<Vec<bool>, SafeTensorsError> {
        if self.dtype != DType::Bool {
            return Err(SafeTensorsError::DtypeMismatch { expected: "BOOL", actual: self.dtype });
        }
        Ok(self.data.iter().map(|&b| b != 0).collect())
    }
}

/// Zero-dependency parsed `.safetensors` archive borrowing the underlying byte slice.
#[derive(Debug, Clone)]
pub struct SafeTensors<'a> {
    data: &'a [u8],
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl<'a> SafeTensors<'a> {
    #[optimize(size)]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, SafeTensorsError> {
        if bytes.len() < 8 {
            return Err(SafeTensorsError::TruncatedHeaderLength);
        }
        let header_len = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let header_end = usize::try_from(header_len)
            .ok()
            .and_then(|n| n.checked_add(8))
            .ok_or(SafeTensorsError::HeaderOutOfBounds { header_len, file_len: bytes.len() })?;
        if header_end > bytes.len() {
            return Err(SafeTensorsError::HeaderOutOfBounds { header_len, file_len: bytes.len() });
        }

        let header_str = std::str::from_utf8(&bytes[8..header_end])
            .map_err(|_| SafeTensorsError::InvalidUtf8)?;
        let data = &bytes[header_end..];

        let mut parser = JsonParser::new(header_str);
        let root = parser.parse_value(0)?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(SafeTensorsError::InvalidJson(
                "trailing characters after JSON header".to_string(),
            ));
        }

        let entries = match root {
            JsonValue::Object(map) => map,
            _ => {
                return Err(SafeTensorsError::InvalidJson(
                    "header root must be a JSON object".to_string(),
                ));
            }
        };

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (name, val) in entries {
            if name == "__metadata__" {
                let meta_obj = match val {
                    JsonValue::Object(m) => m,
                    _ => {
                        return Err(SafeTensorsError::InvalidJson(
                            "__metadata__ must be a JSON object".to_string(),
                        ));
                    }
                };
                for (mk, mv) in meta_obj {
                    match mv {
                        JsonValue::String(s) => {
                            metadata.insert(mk, s);
                        }
                        _ => {
                            return Err(SafeTensorsError::InvalidJson(format!(
                                "__metadata__['{mk}'] must be a string"
                            )));
                        }
                    }
                }
                continue;
            }

            let obj = match val {
                JsonValue::Object(m) => m,
                _ => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "tensor entry '{name}' must be a JSON object"
                    )));
                }
            };

            let dtype_str = match obj.get("dtype") {
                Some(JsonValue::String(s)) => s.as_str(),
                Some(_) => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' dtype must be a string"
                    )));
                }
                None => {
                    return Err(SafeTensorsError::MissingField { tensor: name, field: "dtype" });
                }
            };
            let dtype = DType::from_tag(dtype_str)?;

            let shape_vals = match obj.get("shape") {
                Some(JsonValue::Array(arr)) => arr,
                Some(_) => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' shape must be an array"
                    )));
                }
                None => {
                    return Err(SafeTensorsError::MissingField { tensor: name, field: "shape" });
                }
            };
            let mut shape = Vec::with_capacity(shape_vals.len());
            for item in shape_vals {
                match item {
                    JsonValue::Uint(n) => {
                        let dim = usize::try_from(*n).map_err(|_| {
                            SafeTensorsError::InvalidJson(format!(
                                "tensor '{name}' shape dim overflows usize"
                            ))
                        })?;
                        shape.push(dim);
                    }
                    _ => {
                        return Err(SafeTensorsError::InvalidJson(format!(
                            "tensor '{name}' shape elements must be non-negative integers"
                        )));
                    }
                }
            }

            let offsets_vals = match obj.get("data_offsets") {
                Some(JsonValue::Array(arr)) if arr.len() == 2 => arr,
                Some(_) => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' data_offsets must be a 2-element array"
                    )));
                }
                None => {
                    return Err(SafeTensorsError::MissingField {
                        tensor: name,
                        field: "data_offsets",
                    });
                }
            };
            let start = match offsets_vals[0] {
                JsonValue::Uint(n) => usize::try_from(n).map_err(|_| {
                    SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' start offset overflows usize"
                    ))
                })?,
                _ => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' start offset must be a non-negative integer"
                    )));
                }
            };
            let end = match offsets_vals[1] {
                JsonValue::Uint(n) => usize::try_from(n).map_err(|_| {
                    SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' end offset overflows usize"
                    ))
                })?,
                _ => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' end offset must be a non-negative integer"
                    )));
                }
            };

            if start > end || end > data.len() {
                return Err(SafeTensorsError::InvalidOffsets {
                    tensor: name,
                    start,
                    end,
                    data_len: data.len(),
                });
            }

            let mut expected_bytes = dtype.element_size();
            for &dim in &shape {
                expected_bytes = expected_bytes.checked_mul(dim).ok_or_else(|| {
                    SafeTensorsError::InvalidJson(format!(
                        "tensor '{name}' byte size overflows usize"
                    ))
                })?;
            }
            let actual_bytes = end - start;
            if expected_bytes != actual_bytes {
                return Err(SafeTensorsError::ShapeByteSizeMismatch {
                    tensor: name,
                    expected: expected_bytes,
                    actual: actual_bytes,
                });
            }

            tensors.insert(name, TensorInfo { dtype, shape, data_offsets: (start, end) });
        }

        Ok(Self { data, tensors, metadata })
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.tensors.get(name)?;
        Some(TensorView {
            dtype: info.dtype,
            shape: &info.shape,
            data: &self.data[info.data_offsets.0..info.data_offsets.1],
        })
    }
}

// --- Minimal zero-dependency JSON parser for safetensors headers ---

const MAX_JSON_DEPTH: usize = 32;

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Uint(u64),
    Number,
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    #[optimize(size)]
    fn new(input: &'a str) -> Self {
        Self { bytes: input.as_bytes(), pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), SafeTensorsError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(SafeTensorsError::InvalidJson(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, b as char
            ))),
            None => Err(SafeTensorsError::InvalidJson(format!(
                "unexpected EOF expecting '{}'",
                expected as char
            ))),
        }
    }

    #[optimize(size)]
    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, SafeTensorsError> {
        if depth > MAX_JSON_DEPTH {
            return Err(SafeTensorsError::InvalidJson("JSON nesting depth exceeded".to_string()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool)
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(SafeTensorsError::InvalidJson(format!(
                "unexpected token '{}' at byte {}",
                b as char, self.pos
            ))),
            None => Err(SafeTensorsError::InvalidJson(
                "unexpected EOF while parsing JSON value".to_string(),
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), SafeTensorsError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(SafeTensorsError::InvalidJson(format!("invalid literal at byte {}", self.pos)))
        }
    }

    #[optimize(size)]
    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, SafeTensorsError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "expected ',' or '}}' in object at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    #[optimize(size)]
    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, SafeTensorsError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let val = self.parse_value(depth)?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => {
                    return Err(SafeTensorsError::InvalidJson(format!(
                        "expected ',' or ']' in array at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    #[optimize(size)]
    fn parse_string(&mut self) -> Result<String, SafeTensorsError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.peek().ok_or_else(|| {
                        SafeTensorsError::InvalidJson("unterminated escape sequence".to_string())
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair.
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err(SafeTensorsError::InvalidJson(
                                        "unpaired high surrogate in string".to_string(),
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(SafeTensorsError::InvalidJson(
                                        "invalid low surrogate in string".to_string(),
                                    ));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp).ok_or_else(|| {
                                    SafeTensorsError::InvalidJson(
                                        "invalid unicode code point".to_string(),
                                    )
                                })?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32).ok_or_else(|| {
                                    SafeTensorsError::InvalidJson(
                                        "invalid unicode escape".to_string(),
                                    )
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(SafeTensorsError::InvalidJson(format!(
                                "invalid escape '\\{}'",
                                other as char
                            )));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(SafeTensorsError::InvalidJson(
                        "unescaped control character in JSON string".to_string(),
                    ));
                }
                _ => {
                    // Advance through valid UTF-8 sequence starting at `pos - 1`.
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..]).map_err(|_| {
                        SafeTensorsError::InvalidJson("invalid UTF-8 in string".to_string())
                    })?;
                    let ch = s.chars().next().unwrap();
                    self.pos = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Err(SafeTensorsError::InvalidJson("unterminated JSON string".to_string()))
    }

    fn parse_hex4(&mut self) -> Result<u16, SafeTensorsError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(SafeTensorsError::InvalidJson("truncated \\uXXXX escape".to_string()));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| SafeTensorsError::InvalidJson("invalid hex escape".to_string()))?;
        self.pos += 4;
        u16::from_str_radix(hex, 16)
            .map_err(|_| SafeTensorsError::InvalidJson(format!("invalid hex escape '{hex}'")))
    }

    #[optimize(size)]
    fn parse_number(&mut self) -> Result<JsonValue, SafeTensorsError> {
        let start = self.pos;
        let mut is_uint = true;
        if self.peek() == Some(b'-') {
            is_uint = false;
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(SafeTensorsError::InvalidJson(format!(
                    "invalid number at byte {start}"
                )));
            }
        }
        if self.peek() == Some(b'.') {
            is_uint = false;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SafeTensorsError::InvalidJson(format!(
                    "expected digit after decimal point at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_uint = false;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SafeTensorsError::InvalidJson(format!(
                    "expected digit in exponent at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if is_uint {
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| SafeTensorsError::InvalidJson("invalid integer".to_string()))?;
            let n = s
                .parse::<u64>()
                .map_err(|_| SafeTensorsError::InvalidJson(format!("integer overflow: '{s}'")))?;
            Ok(JsonValue::Uint(n))
        } else {
            Ok(JsonValue::Number)
        }
    }
}

// --- Minimal binary teacher feature cache format ---

const TEACHER_CACHE_MAGIC: &[u8; 4] = b"KKTC";
const TEACHER_CACHE_VERSION: u16 = 2;
const TEACHER_CACHE_HEADER_LEN: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TeacherCacheError {
    Truncated,
    BadMagic([u8; 4]),
    UnsupportedVersion(u16),
    TokenLengthMismatch { tokens: usize, stress: usize, durations: usize },
    FramesNotMultipleOf135(usize),
    TrailingBytes(usize),
}

impl fmt::Display for TeacherCacheError {
    #[optimize(size)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "teacher cache record is truncated"),
            Self::BadMagic(m) => write!(f, "bad teacher cache magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported teacher cache version: {v}"),
            Self::TokenLengthMismatch { tokens, stress, durations } => write!(
                f,
                "token_ids ({tokens}), stress ({stress}), and durations ({durations}) lengths must match"
            ),
            Self::FramesNotMultipleOf135(len) => {
                write!(f, "frames_135 length {len} is not a multiple of {ACOUSTIC_DIM}")
            }
            Self::TrailingBytes(n) => {
                write!(f, "unexpected {n} trailing bytes after teacher cache record")
            }
        }
    }
}

impl std::error::Error for TeacherCacheError {}

/// Binary teacher distillation record storing `(voice_id, token_ids, stress, durations, frames_135)`.
///
/// Binary layout (little-endian):
/// - `0..4`   : magic `b"KKTC"`
/// - `4..6`   : version `u16` (`2`)
/// - `6..8`   : `voice_id: u16`
/// - `8..12`  : `num_tokens: u32`
/// - `12..16` : `num_frames: u32`
/// - payload  : `token_ids` (`[u16; num_tokens]`), `stress` (`[i8; num_tokens]`),
///   `durations` (`[u16; num_tokens]`), `frames_135` (`[f16; num_frames * 135]`)
#[derive(Debug, Clone, PartialEq)]
pub struct TeacherCacheRecord {
    pub voice_id: u16,
    pub token_ids: Vec<u16>,
    pub stress: Vec<i8>,
    pub durations: Vec<u16>,
    /// Flattened `[num_frames, 135]` teacher acoustic target frames.
    pub frames_135: Vec<f32>,
}

impl TeacherCacheRecord {
    pub fn num_frames(&self) -> usize {
        self.frames_135.len() / ACOUSTIC_DIM
    }

    #[optimize(size)]
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), TeacherCacheError> {
        let num_tokens = self.token_ids.len();
        if self.stress.len() != num_tokens || self.durations.len() != num_tokens {
            return Err(TeacherCacheError::TokenLengthMismatch {
                tokens: num_tokens,
                stress: self.stress.len(),
                durations: self.durations.len(),
            });
        }
        if !self.frames_135.len().is_multiple_of(ACOUSTIC_DIM) {
            return Err(TeacherCacheError::FramesNotMultipleOf135(self.frames_135.len()));
        }
        let num_frames = self.frames_135.len() / ACOUSTIC_DIM;

        let payload_bytes = num_tokens * (2 + 1 + 2) + self.frames_135.len() * 2;
        out.reserve(TEACHER_CACHE_HEADER_LEN + payload_bytes);

        out.extend_from_slice(TEACHER_CACHE_MAGIC);
        out.extend_from_slice(&TEACHER_CACHE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.voice_id.to_le_bytes());
        out.extend_from_slice(&(num_tokens as u32).to_le_bytes());
        out.extend_from_slice(&(num_frames as u32).to_le_bytes());

        for &tok in &self.token_ids {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for &s in &self.stress {
            out.push(s as u8);
        }
        for &d in &self.durations {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for &v in &self.frames_135 {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        Ok(())
    }

    #[optimize(size)]
    pub fn encode(&self) -> Result<Vec<u8>, TeacherCacheError> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes a single record from the start of `bytes`, returning the record and remaining slice.
    #[optimize(size)]
    pub fn decode_prefix(bytes: &[u8]) -> Result<(Self, &[u8]), TeacherCacheError> {
        if bytes.len() < TEACHER_CACHE_HEADER_LEN {
            return Err(TeacherCacheError::Truncated);
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if &magic != TEACHER_CACHE_MAGIC {
            return Err(TeacherCacheError::BadMagic(magic));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != TEACHER_CACHE_VERSION {
            return Err(TeacherCacheError::UnsupportedVersion(version));
        }
        let voice_id = u16::from_le_bytes([bytes[6], bytes[7]]);
        let num_tokens = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let num_frames = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;

        let frames_floats =
            num_frames.checked_mul(ACOUSTIC_DIM).ok_or(TeacherCacheError::Truncated)?;
        let token_bytes = num_tokens.checked_mul(5).ok_or(TeacherCacheError::Truncated)?;
        let frame_bytes = frames_floats.checked_mul(2).ok_or(TeacherCacheError::Truncated)?;
        let total_len = TEACHER_CACHE_HEADER_LEN
            .checked_add(token_bytes)
            .and_then(|n| n.checked_add(frame_bytes))
            .ok_or(TeacherCacheError::Truncated)?;

        if bytes.len() < total_len {
            return Err(TeacherCacheError::Truncated);
        }

        let mut pos = TEACHER_CACHE_HEADER_LEN;
        let mut token_ids = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            token_ids.push(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
        }
        let mut stress = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            stress.push(bytes[pos] as i8);
            pos += 1;
        }
        let mut durations = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            durations.push(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
        }
        let mut frames_135 = Vec::with_capacity(frames_floats);
        for _ in 0..frames_floats {
            frames_135.push(f16_to_f32(u16::from_le_bytes([bytes[pos], bytes[pos + 1]])));
            pos += 2;
        }

        Ok((Self { voice_id, token_ids, stress, durations, frames_135 }, &bytes[pos..]))
    }

    /// Reads the next record of a cache file, or `None` at its end.
    #[optimize(size)]
    pub fn read_from(reader: &mut impl Read) -> Result<Option<Self>, TeacherCacheError> {
        let mut bytes = Vec::new();
        let truncated = |_| TeacherCacheError::Truncated;
        reader.take(TEACHER_CACHE_HEADER_LEN as u64).read_to_end(&mut bytes).map_err(truncated)?;
        if bytes.is_empty() {
            return Ok(None);
        }
        if bytes.len() < TEACHER_CACHE_HEADER_LEN {
            return Err(TeacherCacheError::Truncated);
        }
        let field =
            |at: usize| u64::from(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
        let payload = field(8) * 5 + field(12) * (ACOUSTIC_DIM as u64) * 2;
        reader.take(payload).read_to_end(&mut bytes).map_err(truncated)?;
        Self::decode(&bytes).map(Some)
    }

    /// Decodes a single exact-sized record, rejecting trailing bytes.
    #[optimize(size)]
    pub fn decode(bytes: &[u8]) -> Result<Self, TeacherCacheError> {
        let (rec, rest) = Self::decode_prefix(bytes)?;
        if !rest.is_empty() {
            return Err(TeacherCacheError::TrailingBytes(rest.len()));
        }
        Ok(rec)
    }
}

/// One line of a reading corpus (`ids.jsonl`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusLine {
    pub split: String,
    pub text: String,
    pub token_ids: Vec<u16>,
    pub stress: Vec<i8>,
}

/// Parses one `{"id", "split", "text", "tokens", "stress"}` line of a reading corpus.
#[optimize(size)]
pub fn parse_corpus_line(line: &str) -> Result<CorpusLine, SafeTensorsError> {
    let invalid = |what: &str| SafeTensorsError::InvalidJson(format!("corpus line: {what}"));
    let JsonValue::Object(mut fields) = JsonParser::new(line).parse_value(0)? else {
        return Err(invalid("not an object"));
    };
    let mut string = |name: &str| match fields.remove(name) {
        Some(JsonValue::String(s)) => Ok(s),
        _ => Err(invalid(name)),
    };
    let (split, text) = (string("split")?, string("text")?);
    let mut numbers = |name: &str| match fields.remove(name) {
        Some(JsonValue::Array(items)) => items
            .into_iter()
            .map(|item| match item {
                JsonValue::Uint(n) if n < 128 => Ok(n as u8),
                _ => Err(invalid(name)),
            })
            .collect::<Result<Vec<u8>, _>>(),
        _ => Err(invalid(name)),
    };
    let (tokens, stress) = (numbers("tokens")?, numbers("stress")?);
    if tokens.is_empty() || tokens.len() != stress.len() {
        return Err(invalid("tokens and stress differ in length"));
    }
    Ok(CorpusLine {
        split,
        text,
        token_ids: tokens.into_iter().map(u16::from).collect(),
        stress: stress.into_iter().map(|s| s as i8).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_safetensors(header_json: &str, data: &[u8]) -> Vec<u8> {
        let header_bytes = header_json.as_bytes();
        let mut buf = Vec::with_capacity(8 + header_bytes.len() + data.len());
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_bytes);
        buf.extend_from_slice(data);
        buf
    }

    #[test]
    fn f16_decode_handles_normal_subnormal_zero_inf_nan() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        // Smallest positive subnormal: 2^-24.
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        // Largest subnormal: 1023 * 2^-24.
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(0x7E01).is_nan());
    }

    #[test]
    fn safetensors_parse_round_trip_all_dtypes_and_metadata() {
        let f32_vals = [1.5f32, -2.25, 0.0, 42.125];
        let f16_vals = [0.5f32, -1.5, 0.0, 3.25];
        let i64_vals = [-900_000_000_000i64, 0, 123_456_789];
        let bool_vals = [true, false, true];

        let mut data = Vec::new();
        let f32_start = data.len();
        for &v in &f32_vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let f32_end = data.len();

        let f16_start = data.len();
        for &v in &f16_vals {
            data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        let f16_end = data.len();

        let i64_start = data.len();
        for &v in &i64_vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let i64_end = data.len();

        let bool_start = data.len();
        for &v in &bool_vals {
            data.push(u8::from(v));
        }
        let bool_end = data.len();

        let header = format!(
            r#"{{
                "__metadata__": {{ "format": "pt", "note": "line1\n\"quoted\"" }},
                "w_f32": {{ "dtype": "F32", "shape": [2, 2], "data_offsets": [{f32_start}, {f32_end}] }},
                "w_f16": {{ "dtype": "F16", "shape": [4], "data_offsets": [{f16_start}, {f16_end}] }},
                "ids":   {{ "dtype": "I64", "shape": [3], "data_offsets": [{i64_start}, {i64_end}] }},
                "mask":  {{ "dtype": "BOOL", "shape": [3], "data_offsets": [{bool_start}, {bool_end}] }}
            }}"#
        );
        let raw = build_safetensors(&header, &data);
        let st = SafeTensors::parse(&raw).expect("valid safetensors");

        assert_eq!(st.len(), 4);
        assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
        assert_eq!(st.metadata().get("note").map(String::as_str), Some("line1\n\"quoted\""));

        let t_f32 = st.tensor("w_f32").unwrap();
        assert_eq!(t_f32.dtype, DType::F32);
        assert_eq!(t_f32.shape, &[2, 2]);
        assert_eq!(t_f32.to_f32_vec().unwrap(), f32_vals);

        let t_f16 = st.tensor("w_f16").unwrap();
        assert_eq!(t_f16.dtype, DType::F16);
        assert_eq!(t_f16.shape, &[4]);
        assert_eq!(t_f16.to_f32_vec().unwrap(), f16_vals);

        let t_i64 = st.tensor("ids").unwrap();
        assert_eq!(t_i64.dtype, DType::I64);
        assert_eq!(t_i64.to_i64_vec().unwrap(), i64_vals);
        assert!(matches!(t_i64.to_f32_vec(), Err(SafeTensorsError::DtypeMismatch { .. })));

        let t_bool = st.tensor("mask").unwrap();
        assert_eq!(t_bool.dtype, DType::Bool);
        assert_eq!(t_bool.to_bool_vec().unwrap(), bool_vals);
    }

    #[test]
    fn safetensors_parse_rejects_malformed_and_out_of_bounds() {
        // Truncated header length.
        assert!(matches!(
            SafeTensors::parse(&[1, 2, 3]),
            Err(SafeTensorsError::TruncatedHeaderLength)
        ));

        // Header length exceeds file length.
        let mut bad_len = Vec::new();
        bad_len.extend_from_slice(&100u64.to_le_bytes());
        bad_len.extend_from_slice(b"{}");
        assert!(matches!(
            SafeTensors::parse(&bad_len),
            Err(SafeTensorsError::HeaderOutOfBounds { .. })
        ));

        // Invalid UTF-8 in header.
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(&2u64.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        assert!(matches!(SafeTensors::parse(&bad_utf8), Err(SafeTensorsError::InvalidUtf8)));

        // Invalid JSON.
        let bad_json = build_safetensors("{not json}", &[]);
        assert!(matches!(SafeTensors::parse(&bad_json), Err(SafeTensorsError::InvalidJson(_))));

        // Unsupported dtype.
        let bad_dtype = build_safetensors(
            r#"{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            &[0, 0],
        );
        assert!(matches!(
            SafeTensors::parse(&bad_dtype),
            Err(SafeTensorsError::UnsupportedDtype(_))
        ));

        // Out-of-bounds data_offsets.
        let oob = build_safetensors(
            r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0, 0, 0, 0],
        );
        assert!(matches!(SafeTensors::parse(&oob), Err(SafeTensorsError::InvalidOffsets { .. })));

        // Reversed offsets (start > end).
        let reversed = build_safetensors(
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            &[0, 0, 0, 0],
        );
        assert!(matches!(
            SafeTensors::parse(&reversed),
            Err(SafeTensorsError::InvalidOffsets { .. })
        ));

        // Shape byte size mismatch.
        let mismatch =
            build_safetensors(r#"{"x":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#, &[0; 8]);
        assert!(matches!(
            SafeTensors::parse(&mismatch),
            Err(SafeTensorsError::ShapeByteSizeMismatch { .. })
        ));
    }

    #[test]
    fn teacher_cache_record_round_trip_and_validation() {
        let frames_135: Vec<f32> =
            (0..2 * ACOUSTIC_DIM).map(|i| (i as f32 - 100.0) * 0.0625).collect();
        let rec1 = TeacherCacheRecord {
            voice_id: 2,
            token_ids: vec![10, 42, 7, 1024],
            stress: vec![0, 1, -1, 0],
            durations: vec![4, 8, 3, 5],
            frames_135: frames_135.clone(),
        };
        let rec2 = TeacherCacheRecord {
            voice_id: 5,
            token_ids: vec![1, 2],
            stress: vec![1, 0],
            durations: vec![6, 9],
            frames_135: vec![0.25; ACOUSTIC_DIM],
        };

        let bytes1 = rec1.encode().unwrap();
        let decoded1 = TeacherCacheRecord::decode(&bytes1).unwrap();
        assert_eq!(decoded1, rec1);
        assert_eq!(decoded1.num_frames(), 2);

        // Concatenated stream of 2 records.
        let mut stream = Vec::new();
        rec1.encode_into(&mut stream).unwrap();
        rec2.encode_into(&mut stream).unwrap();
        let (d1, rest) = TeacherCacheRecord::decode_prefix(&stream).unwrap();
        let (d2, tail) = TeacherCacheRecord::decode_prefix(rest).unwrap();
        assert_eq!(d1, rec1);
        assert_eq!(d2, rec2);
        assert!(tail.is_empty());

        // Reject malformed records.
        let bad_rec = TeacherCacheRecord {
            voice_id: 0,
            token_ids: vec![1, 2],
            stress: vec![0],
            durations: vec![1, 2],
            frames_135: vec![0.0; ACOUSTIC_DIM],
        };
        assert!(matches!(bad_rec.encode(), Err(TeacherCacheError::TokenLengthMismatch { .. })));

        let mut bad_magic = bytes1.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            TeacherCacheRecord::decode(&bad_magic),
            Err(TeacherCacheError::BadMagic(_))
        ));
        assert!(matches!(
            TeacherCacheRecord::decode(&bytes1[..bytes1.len() - 1]),
            Err(TeacherCacheError::Truncated)
        ));
    }

    #[test]
    fn teacher_cache_records_are_read_one_by_one() {
        let rec = |tokens: usize, frames: usize| TeacherCacheRecord {
            voice_id: 1,
            token_ids: vec![3; tokens],
            stress: vec![1; tokens],
            durations: vec![2; tokens],
            frames_135: vec![0.5; frames * ACOUSTIC_DIM],
        };
        let records = [rec(3, 6), rec(1, 2)];
        let mut bytes = Vec::new();
        for r in &records {
            r.encode_into(&mut bytes).unwrap();
        }
        let mut reader = bytes.as_slice();
        for r in &records {
            assert_eq!(TeacherCacheRecord::read_from(&mut reader).unwrap().as_ref(), Some(r));
        }
        assert_eq!(TeacherCacheRecord::read_from(&mut reader).unwrap(), None);
        let mut cut = &bytes[..bytes.len() - 1];
        TeacherCacheRecord::read_from(&mut cut).unwrap();
        assert!(TeacherCacheRecord::read_from(&mut cut).is_err());
    }

    #[test]
    fn corpus_line_is_parsed() {
        let line = r#"{"id": "a-1", "split": "train", "text": "東京。", "tokens": [1, 8, 2], "stress": [0, 2, 0]}"#;
        let parsed = parse_corpus_line(line).unwrap();
        assert_eq!((parsed.split.as_str(), parsed.text.as_str()), ("train", "東京。"));
        assert_eq!((parsed.token_ids, parsed.stress), (vec![1, 8, 2], vec![0, 2, 0]));
        assert!(parse_corpus_line(&line.replace("[0, 2, 0]", "[0, 2]")).is_err());
    }
}
