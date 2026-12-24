//! Japanese text to speech with a voice model of 0.67 MB, built in, on the engine of chibi-tts-rs. See README.md.
//!
//! ```no_run
//! use karikari_tts::{Options, Reader};
//!
//! let engine = karikari_tts::engine(Reader::from_folder("models".as_ref(), "lexibit")?)?;
//! let samples = engine.speak("今日は雨が降っています。", &Options::default())?; // 24 kHz
//! # Ok::<(), karikari_tts::Error>(())
//! ```
pub use chibi_tts_rs::{Engine, Error, Options, Precision, Reader, read_model, wav};
pub use chibi_tts_stream::{Markdown, Stream};

/// chibi-tts cut from 11 layers to 5, with weights of three values: a GGUF file. docs/models.md tells how it was made.
pub static VOICE: &[u8] = include_bytes!("../../../voice/chibi-tts-5layer-ternary.gguf");

/// An engine that speaks with `VOICE`.
pub fn engine(reader: Reader) -> Result<Engine, Error> {
    Engine::new(VOICE.to_vec(), reader, Precision::default())
}
