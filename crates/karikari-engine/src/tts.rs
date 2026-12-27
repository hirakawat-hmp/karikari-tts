//! End-to-end zero-dependency `#![no_std]` Japanese TTS engine facade (`TtsEngine`).
//!
//! Loads a single `.kkts` bundle containing:
//! - `SectionKind::AcousticModel` (`HybridConvRgLruBit158`)
//! - `SectionKind::DurationModel` (`DurationRgLruBit158`)
//! - optional `SectionKind::G2pDict` (`KKGD`)
//!
//! Synthesizes 24 kHz mono PCM / WAV audio with the built-in Source-Filter [`Vocoder`].

use alloc::vec::Vec;

use karikari_core::container::{ContainerError, ContainerView, SectionKind};
use karikari_core::g2p::katakana_phrases_to_chibi_input;

use crate::acoustic::{AcousticError, AcousticModel};
use crate::duration::{DurationError, DurationModel, expand_frames};
use crate::g2p::{DictError, DictView, text_to_chibi_input};
use crate::vocoder::Vocoder;
use crate::wav::encode_pcm16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsError {
    Container(ContainerError),
    MissingAcousticSection,
    MissingDurationSection,
    Acoustic(AcousticError),
    Duration(DurationError),
    G2pDict(DictError),
}

impl From<ContainerError> for TtsError {
    fn from(value: ContainerError) -> Self {
        Self::Container(value)
    }
}

impl From<AcousticError> for TtsError {
    fn from(value: AcousticError) -> Self {
        Self::Acoustic(value)
    }
}

impl From<DurationError> for TtsError {
    fn from(value: DurationError) -> Self {
        Self::Duration(value)
    }
}

impl From<DictError> for TtsError {
    fn from(value: DictError) -> Self {
        Self::G2pDict(value)
    }
}

/// Synthesis metadata returned alongside PCM samples or WAV bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SynthInfo {
    pub num_tokens: usize,
    pub num_frames: usize,
    pub num_samples: usize,
}

/// Complete self-contained pure-Rust Japanese TTS engine loaded from a `.kkts` bundle.
pub struct TtsEngine {
    pub acoustic: AcousticModel,
    pub duration: DurationModel,
    vocoder: Vocoder,
    g2p_dict_bytes: Option<Vec<u8>>,
}

impl TtsEngine {
    /// Parses a `.kkts` container buffer and initializes all runtime components.
    #[optimize(size)]
    pub fn from_kkts_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        let view = ContainerView::parse(bytes)?;
        let (_, acoustic_bytes) =
            view.section(SectionKind::AcousticModel).ok_or(TtsError::MissingAcousticSection)?;
        let (_, duration_bytes) =
            view.section(SectionKind::DurationModel).ok_or(TtsError::MissingDurationSection)?;
        let acoustic = AcousticModel::from_bytes(acoustic_bytes)?;
        let duration = DurationModel::from_bytes(duration_bytes)?;

        let g2p_dict_bytes = match view.section(SectionKind::G2pDict) {
            Some((_, dict_slice)) => {
                // Validate dictionary eagerly at load time.
                let _ = DictView::parse(dict_slice)?;
                Some(dict_slice.to_vec())
            }
            None => None,
        };

        Ok(Self { acoustic, duration, vocoder: Vocoder::new(), g2p_dict_bytes })
    }

    /// Returns a zero-copy view of the bundled `KKGD` dictionary, if present.
    #[optimize(size)]
    pub fn dict_view(&self) -> Option<DictView<'_>> {
        self.g2p_dict_bytes.as_deref().and_then(|b| DictView::parse(b).ok())
    }

    /// Synthesizes 24 kHz mono PCM (`f32` in `[-1, 1]`) from `ja-l1-1` `(token_ids, stress)`.
    #[optimize(speed)]
    pub fn synthesize_tokens(
        &self,
        token_ids: &[u16],
        stress: &[i8],
        voice_id: usize,
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, SynthInfo), TtsError> {
        let durations = self.duration.predict_durations(token_ids, stress, voice_id, speed)?;
        let expanded = expand_frames(token_ids, stress, &durations)?;
        let frames_135 = self.acoustic.infer_frames(
            &expanded.token_ids,
            &expanded.stress,
            &expanded.pos_feats,
            voice_id,
        )?;
        let pcm = self.vocoder.synthesize_flat(&frames_135, expanded.num_frames, seed);
        let info = SynthInfo {
            num_tokens: token_ids.len(),
            num_frames: expanded.num_frames,
            num_samples: pcm.len(),
        };
        Ok((pcm, info))
    }

    /// Synthesizes 24 kHz mono PCM from accent-annotated katakana phrases.
    #[optimize(size)]
    pub fn synthesize_katakana_phrases(
        &self,
        phrases: &[(&str, u8, Option<&str>)],
        final_punct: Option<&str>,
        voice_id: usize,
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, SynthInfo), TtsError> {
        let (token_ids, stress) = katakana_phrases_to_chibi_input(phrases, final_punct);
        self.synthesize_tokens(&token_ids, &stress, voice_id, speed, seed)
    }

    /// Synthesizes 24 kHz mono PCM directly from Japanese text using rules + bundled `KKGD` dict.
    #[optimize(size)]
    pub fn synthesize_text(
        &self,
        text: &str,
        voice_id: usize,
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, SynthInfo), TtsError> {
        let dict = self.dict_view();
        let (token_ids, stress) = text_to_chibi_input(text, dict.as_ref());
        self.synthesize_tokens(&token_ids, &stress, voice_id, speed, seed)
    }

    /// Synthesizes a complete 16-bit PCM WAV byte buffer directly from Japanese text.
    #[optimize(size)]
    pub fn synthesize_text_wav(
        &self,
        text: &str,
        voice_id: usize,
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<u8>, SynthInfo), TtsError> {
        let (pcm, info) = self.synthesize_text(text, voice_id, speed, seed)?;
        Ok((encode_pcm16(&pcm, crate::SAMPLE_RATE), info))
    }

    /// Synthesizes a complete 16-bit PCM WAV byte buffer from accent-annotated katakana phrases.
    #[optimize(size)]
    pub fn synthesize_katakana_wav(
        &self,
        phrases: &[(&str, u8, Option<&str>)],
        final_punct: Option<&str>,
        voice_id: usize,
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<u8>, SynthInfo), TtsError> {
        let (pcm, info) =
            self.synthesize_katakana_phrases(phrases, final_punct, voice_id, speed, seed)?;
        Ok((encode_pcm16(&pcm, crate::SAMPLE_RATE), info))
    }
}
