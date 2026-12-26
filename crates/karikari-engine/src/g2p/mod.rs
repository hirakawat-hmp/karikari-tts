//! Japanese G2P frontend: text normalization, rule-based reading, clause chunking,
//! and zero-copy compact binary exception dictionary (`KKGD`).

pub mod dict;
pub mod rules;

pub use dict::{DictBuilder, DictEntry, DictError, DictView};
