//! Japanese G2P core types: phoneme inventory, katakana-to-mora conversion,
//! and prosody-editable utterance plan IR (`UtterancePlan` / `AccentPhrase` / `Mora`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Japanese phoneme inventory covering standard vowels (voiced and devoiced),
/// consonants, moraic nasal/geminate, and utterance boundary/pause tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Phoneme {
    /// Padding token (ID 0).
    Pad = 0,
    /// Beginning of utterance.
    Bos = 1,
    /// End of utterance.
    Eos = 2,
    /// Inter-phrase / punctuation pause (`pau`).
    Pause = 3,
    /// Short pause (`sp`).
    ShortPause = 4,

    // Voiced vowels
    A = 5,
    I = 6,
    U = 7,
    E = 8,
    O = 9,

    // Devoiced vowels (A, I, U, E, O)
    DevoicedA = 10,
    DevoicedI = 11,
    DevoicedU = 12,
    DevoicedE = 13,
    DevoicedO = 14,

    // Consonants and special moras
    K = 15,
    G = 16,
    S = 17,
    Z = 18,
    T = 19,
    D = 20,
    N = 21,
    H = 22,
    B = 23,
    P = 24,
    M = 25,
    Y = 26,
    R = 27,
    W = 28,
    /// Moraic nasal (`N`, ン).
    MoraicN = 29,
    /// Geminate consonant (`cl`, ッ).
    Cl = 30,
    Sh = 31,
    Ch = 32,
    Ts = 33,
    Hy = 34,
    Ky = 35,
    Gy = 36,
    Ny = 37,
    By = 38,
    Py = 39,
    My = 40,
    Ry = 41,
    J = 42,
    F = 43,
    V = 44,
    Fy = 45,
    Ty = 46,
    Dy = 47,
    Kw = 48,
    Gw = 49,
}

impl Phoneme {
    /// Total number of phoneme IDs in the inventory.
    pub const COUNT: usize = 50;

    /// Returns the numeric ID of this phoneme.
    #[inline]
    pub const fn as_id(self) -> u16 {
        self as u16
    }

    /// Converts a numeric phoneme ID back into a [`Phoneme`].
    #[optimize(size)]
    pub const fn from_id(id: u16) -> Option<Self> {
        match id {
            0 => Some(Self::Pad),
            1 => Some(Self::Bos),
            2 => Some(Self::Eos),
            3 => Some(Self::Pause),
            4 => Some(Self::ShortPause),
            5 => Some(Self::A),
            6 => Some(Self::I),
            7 => Some(Self::U),
            8 => Some(Self::E),
            9 => Some(Self::O),
            10 => Some(Self::DevoicedA),
            11 => Some(Self::DevoicedI),
            12 => Some(Self::DevoicedU),
            13 => Some(Self::DevoicedE),
            14 => Some(Self::DevoicedO),
            15 => Some(Self::K),
            16 => Some(Self::G),
            17 => Some(Self::S),
            18 => Some(Self::Z),
            19 => Some(Self::T),
            20 => Some(Self::D),
            21 => Some(Self::N),
            22 => Some(Self::H),
            23 => Some(Self::B),
            24 => Some(Self::P),
            25 => Some(Self::M),
            26 => Some(Self::Y),
            27 => Some(Self::R),
            28 => Some(Self::W),
            29 => Some(Self::MoraicN),
            30 => Some(Self::Cl),
            31 => Some(Self::Sh),
            32 => Some(Self::Ch),
            33 => Some(Self::Ts),
            34 => Some(Self::Hy),
            35 => Some(Self::Ky),
            36 => Some(Self::Gy),
            37 => Some(Self::Ny),
            38 => Some(Self::By),
            39 => Some(Self::Py),
            40 => Some(Self::My),
            41 => Some(Self::Ry),
            42 => Some(Self::J),
            43 => Some(Self::F),
            44 => Some(Self::V),
            45 => Some(Self::Fy),
            46 => Some(Self::Ty),
            47 => Some(Self::Dy),
            48 => Some(Self::Kw),
            49 => Some(Self::Gw),
            _ => None,
        }
    }

    /// Returns the canonical ASCII symbol string for this phoneme.
    #[optimize(size)]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pad => "<pad>",
            Self::Bos => "<bos>",
            Self::Eos => "<eos>",
            Self::Pause => "pau",
            Self::ShortPause => "sp",
            Self::A => "a",
            Self::I => "i",
            Self::U => "u",
            Self::E => "e",
            Self::O => "o",
            Self::DevoicedA => "A",
            Self::DevoicedI => "I",
            Self::DevoicedU => "U",
            Self::DevoicedE => "E",
            Self::DevoicedO => "O",
            Self::K => "k",
            Self::G => "g",
            Self::S => "s",
            Self::Z => "z",
            Self::T => "t",
            Self::D => "d",
            Self::N => "n",
            Self::H => "h",
            Self::B => "b",
            Self::P => "p",
            Self::M => "m",
            Self::Y => "y",
            Self::R => "r",
            Self::W => "w",
            Self::MoraicN => "N",
            Self::Cl => "cl",
            Self::Sh => "sh",
            Self::Ch => "ch",
            Self::Ts => "ts",
            Self::Hy => "hy",
            Self::Ky => "ky",
            Self::Gy => "gy",
            Self::Ny => "ny",
            Self::By => "by",
            Self::Py => "py",
            Self::My => "my",
            Self::Ry => "ry",
            Self::J => "j",
            Self::F => "f",
            Self::V => "v",
            Self::Fy => "fy",
            Self::Ty => "ty",
            Self::Dy => "dy",
            Self::Kw => "kw",
            Self::Gw => "gw",
        }
    }

    /// Parses a canonical ASCII phoneme symbol string.
    #[optimize(size)]
    pub fn parse_symbol(sym: &str) -> Option<Self> {
        match sym {
            "<pad>" => Some(Self::Pad),
            "<bos>" => Some(Self::Bos),
            "<eos>" => Some(Self::Eos),
            "pau" => Some(Self::Pause),
            "sp" => Some(Self::ShortPause),
            "a" => Some(Self::A),
            "i" => Some(Self::I),
            "u" => Some(Self::U),
            "e" => Some(Self::E),
            "o" => Some(Self::O),
            "A" => Some(Self::DevoicedA),
            "I" => Some(Self::DevoicedI),
            "U" => Some(Self::DevoicedU),
            "E" => Some(Self::DevoicedE),
            "O" => Some(Self::DevoicedO),
            "k" => Some(Self::K),
            "g" => Some(Self::G),
            "s" => Some(Self::S),
            "z" => Some(Self::Z),
            "t" => Some(Self::T),
            "d" => Some(Self::D),
            "n" => Some(Self::N),
            "h" => Some(Self::H),
            "b" => Some(Self::B),
            "p" => Some(Self::P),
            "m" => Some(Self::M),
            "y" => Some(Self::Y),
            "r" => Some(Self::R),
            "w" => Some(Self::W),
            "N" => Some(Self::MoraicN),
            "cl" => Some(Self::Cl),
            "sh" => Some(Self::Sh),
            "ch" => Some(Self::Ch),
            "ts" => Some(Self::Ts),
            "hy" => Some(Self::Hy),
            "ky" => Some(Self::Ky),
            "gy" => Some(Self::Gy),
            "ny" => Some(Self::Ny),
            "by" => Some(Self::By),
            "py" => Some(Self::Py),
            "my" => Some(Self::My),
            "ry" => Some(Self::Ry),
            "j" => Some(Self::J),
            "f" => Some(Self::F),
            "v" => Some(Self::V),
            "fy" => Some(Self::Fy),
            "ty" => Some(Self::Ty),
            "dy" => Some(Self::Dy),
            "kw" => Some(Self::Kw),
            "gw" => Some(Self::Gw),
            _ => None,
        }
    }

    /// Returns the voiced vowel corresponding to this phoneme if it is a vowel.
    #[optimize(size)]
    pub const fn voiced_vowel(self) -> Option<Self> {
        match self {
            Self::A | Self::DevoicedA => Some(Self::A),
            Self::I | Self::DevoicedI => Some(Self::I),
            Self::U | Self::DevoicedU => Some(Self::U),
            Self::E | Self::DevoicedE => Some(Self::E),
            Self::O | Self::DevoicedO => Some(Self::O),
            _ => None,
        }
    }

    /// Returns `true` if this phoneme is a voiced or devoiced vowel.
    #[inline]
    pub const fn is_vowel(self) -> bool {
        self.voiced_vowel().is_some()
    }
}

/// A single Japanese mora with editable prosody controls.
#[derive(Debug, Clone, PartialEq)]
pub struct Mora {
    /// Katakana representation of the mora (e.g., `"キョ"`, `"ー"`, `"ッ"`, `"ン"`).
    pub text_kana: String,
    /// Underlying phoneme sequence (typically 1–3 phonemes).
    pub phonemes: Vec<Phoneme>,
    /// Optional pitch adjustment in semitones (default `0.0`).
    pub pitch_shift_semitones: f32,
    /// Optional duration multiplier (default `1.0`).
    pub duration_scale: f32,
}

impl Mora {
    /// Creates a new [`Mora`] with neutral prosody (`pitch_shift_semitones = 0.0`, `duration_scale = 1.0`).
    #[optimize(size)]
    pub fn new(text_kana: impl Into<String>, phonemes: Vec<Phoneme>) -> Self {
        Self {
            text_kana: text_kana.into(),
            phonemes,
            pitch_shift_semitones: 0.0,
            duration_scale: 1.0,
        }
    }

    /// Returns the voiced vowel carried by this mora, if any.
    #[optimize(size)]
    pub fn vowel(&self) -> Option<Phoneme> {
        for &p in self.phonemes.iter().rev() {
            if let Some(v) = p.voiced_vowel() {
                return Some(v);
            }
        }
        None
    }
}

/// A Japanese accent phrase consisting of moras and a Tokyo pitch-accent nucleus.
#[derive(Debug, Clone, PartialEq)]
pub struct AccentPhrase {
    /// Sequence of moras forming this accent phrase.
    pub moras: Vec<Mora>,
    /// Tokyo Japanese accent nucleus (1-based mora index of high-to-low drop; `0` = heiban / flat).
    pub accent_nucleus: u8,
}

impl AccentPhrase {
    /// Creates an [`AccentPhrase`] directly from a katakana string and accent nucleus.
    #[optimize(size)]
    pub fn from_katakana(kana: &str, accent_nucleus: u8) -> Self {
        Self { moras: katakana_to_moras(kana), accent_nucleus }
    }

    /// Computes per-mora H (`1`) / L (`0`) pitch flags according to standard Tokyo Japanese rules:
    /// - `accent_nucleus == 0` (heiban): `L H H H ...`
    /// - `accent_nucleus == 1` (atamadaka): `H L L L ...`
    /// - `accent_nucleus == k >= 2` (nakadaka / odaka): `L H ... H L ...` (drop after `k`-th mora)
    #[optimize(size)]
    pub fn mora_pitches(&self) -> Vec<u8> {
        let n = self.moras.len();
        let mut pitches = Vec::with_capacity(n);
        let accent = self.accent_nucleus as usize;
        for i in 0..n {
            let high = match accent {
                0 => i > 0,
                1 => i == 0,
                k => i > 0 && i < k,
            };
            pitches.push(u8::from(high));
        }
        pitches
    }
}

/// Top-level prosody-editable utterance plan passed from G2P to acoustic synthesis.
#[derive(Debug, Clone, PartialEq)]
pub struct UtterancePlan {
    /// Ordered accent phrases in the utterance.
    pub phrases: Vec<AccentPhrase>,
}

impl UtterancePlan {
    /// Creates a new [`UtterancePlan`] from accent phrases.
    #[optimize(size)]
    pub fn new(phrases: Vec<AccentPhrase>) -> Self {
        Self { phrases }
    }

    /// Flattens the utterance plan into aligned `(phoneme_ids, pitch_flags)` vectors.
    ///
    /// Wraps the utterance with [`Phoneme::Bos`] and [`Phoneme::Eos`], inserts [`Phoneme::Pause`]
    /// between non-empty accent phrases, and assigns each phoneme the H (`1`) or L (`0`) flag of
    /// its enclosing mora under standard Tokyo Japanese pitch-accent rules.
    #[optimize(size)]
    pub fn flatten(&self) -> (Vec<u16>, Vec<u8>) {
        let mut phoneme_ids = Vec::new();
        let mut pitch_flags = Vec::new();

        phoneme_ids.push(Phoneme::Bos.as_id());
        pitch_flags.push(0);

        let mut emitted_phrase = false;
        for phrase in &self.phrases {
            if phrase.moras.is_empty() {
                continue;
            }
            if emitted_phrase {
                phoneme_ids.push(Phoneme::Pause.as_id());
                pitch_flags.push(0);
            }
            emitted_phrase = true;

            let mora_pitches = phrase.mora_pitches();
            for (mora, &pitch) in phrase.moras.iter().zip(mora_pitches.iter()) {
                for &p in &mora.phonemes {
                    phoneme_ids.push(p.as_id());
                    pitch_flags.push(pitch);
                }
            }
        }

        phoneme_ids.push(Phoneme::Eos.as_id());
        pitch_flags.push(0);

        (phoneme_ids, pitch_flags)
    }
}

/// Normalizes Hiragana characters (`ぁ`..`ヶ`) to Katakana (`ァ`..`ヶ`), passing other chars through.
#[inline]
#[optimize(size)]
fn to_katakana_char(c: char) -> char {
    let cp = c as u32;
    if (0x3041..=0x3096).contains(&cp) {
        // SAFETY: 0x30A1..=0x30F6 are all valid Unicode scalar values.
        char::from_u32(cp + 0x60).unwrap_or(c)
    } else {
        c
    }
}

/// Maps a two-character katakana digraph (base + small kana) to its phoneme sequence.
#[optimize(size)]
fn digraph_phonemes(first: char, second: char) -> Option<&'static [Phoneme]> {
    use Phoneme::*;
    let p: &'static [Phoneme] = match (first, second) {
        // Palatalized yoon (ャ/ュ/ョ)
        ('キ', 'ャ') => &[Ky, A],
        ('キ', 'ュ') => &[Ky, U],
        ('キ', 'ョ') => &[Ky, O],
        ('ギ', 'ャ') => &[Gy, A],
        ('ギ', 'ュ') => &[Gy, U],
        ('ギ', 'ョ') => &[Gy, O],
        ('シ', 'ャ') => &[Sh, A],
        ('シ', 'ュ') => &[Sh, U],
        ('シ', 'ョ') => &[Sh, O],
        ('シ', 'ェ') => &[Sh, E],
        ('ジ', 'ャ') | ('ヂ', 'ャ') => &[J, A],
        ('ジ', 'ュ') | ('ヂ', 'ュ') => &[J, U],
        ('ジ', 'ョ') | ('ヂ', 'ョ') => &[J, O],
        ('ジ', 'ェ') | ('ヂ', 'ェ') => &[J, E],
        ('チ', 'ャ') => &[Ch, A],
        ('チ', 'ュ') => &[Ch, U],
        ('チ', 'ョ') => &[Ch, O],
        ('チ', 'ェ') => &[Ch, E],
        ('ニ', 'ャ') => &[Ny, A],
        ('ニ', 'ュ') => &[Ny, U],
        ('ニ', 'ョ') => &[Ny, O],
        ('ヒ', 'ャ') => &[Hy, A],
        ('ヒ', 'ュ') => &[Hy, U],
        ('ヒ', 'ョ') => &[Hy, O],
        ('ビ', 'ャ') => &[By, A],
        ('ビ', 'ュ') => &[By, U],
        ('ビ', 'ョ') => &[By, O],
        ('ピ', 'ャ') => &[Py, A],
        ('ピ', 'ュ') => &[Py, U],
        ('ピ', 'ョ') => &[Py, O],
        ('ミ', 'ャ') => &[My, A],
        ('ミ', 'ュ') => &[My, U],
        ('ミ', 'ョ') => &[My, O],
        ('リ', 'ャ') => &[Ry, A],
        ('リ', 'ュ') => &[Ry, U],
        ('リ', 'ョ') => &[Ry, O],

        // Foreign / extended katakana combinations (ァ/ィ/ゥ/ェ/ォ/ュ)
        ('フ', 'ァ') => &[F, A],
        ('フ', 'ィ') => &[F, I],
        ('フ', 'ェ') => &[F, E],
        ('フ', 'ォ') => &[F, O],
        ('フ', 'ュ') => &[Fy, U],
        ('ヴ', 'ァ') => &[V, A],
        ('ヴ', 'ィ') => &[V, I],
        ('ヴ', 'ェ') => &[V, E],
        ('ヴ', 'ォ') => &[V, O],
        ('ヴ', 'ュ') => &[V, Y, U],
        ('テ', 'ィ') => &[T, I],
        ('テ', 'ュ') => &[Ty, U],
        ('ト', 'ゥ') => &[T, U],
        ('デ', 'ィ') => &[D, I],
        ('デ', 'ュ') => &[Dy, U],
        ('ド', 'ゥ') => &[D, U],
        ('ツ', 'ァ') => &[Ts, A],
        ('ツ', 'ィ') => &[Ts, I],
        ('ツ', 'ェ') => &[Ts, E],
        ('ツ', 'ォ') => &[Ts, O],
        ('ウ', 'ィ') => &[W, I],
        ('ウ', 'ェ') => &[W, E],
        ('ウ', 'ォ') => &[W, O],
        ('イ', 'ェ') => &[Y, E],
        ('ク', 'ァ') | ('ク', 'ヮ') => &[Kw, A],
        ('ク', 'ィ') => &[Kw, I],
        ('ク', 'ェ') => &[Kw, E],
        ('ク', 'ォ') => &[Kw, O],
        ('グ', 'ァ') | ('グ', 'ヮ') => &[Gw, A],
        ('グ', 'ィ') => &[Gw, I],
        ('グ', 'ェ') => &[Gw, E],
        ('グ', 'ォ') => &[Gw, O],
        ('ス', 'ィ') => &[S, I],
        ('ズ', 'ィ') => &[Z, I],
        _ => return None,
    };
    Some(p)
}

/// Maps a single katakana character to its phoneme sequence.
#[optimize(size)]
fn single_kana_phonemes(c: char) -> Option<&'static [Phoneme]> {
    use Phoneme::*;
    let p: &'static [Phoneme] = match c {
        'ア' | 'ァ' => &[A],
        'イ' | 'ィ' => &[I],
        'ウ' | 'ゥ' => &[U],
        'エ' | 'ェ' => &[E],
        'オ' | 'ォ' => &[O],

        'カ' | 'ヵ' => &[K, A],
        'キ' => &[K, I],
        'ク' => &[K, U],
        'ケ' | 'ヶ' => &[K, E],
        'コ' => &[K, O],

        'ガ' => &[G, A],
        'ギ' => &[G, I],
        'グ' => &[G, U],
        'ゲ' => &[G, E],
        'ゴ' => &[G, O],

        'サ' => &[S, A],
        'シ' => &[Sh, I],
        'ス' => &[S, U],
        'セ' => &[S, E],
        'ソ' => &[S, O],

        'ザ' => &[Z, A],
        'ジ' | 'ヂ' => &[J, I],
        'ズ' | 'ヅ' => &[Z, U],
        'ゼ' => &[Z, E],
        'ゾ' => &[Z, O],

        'タ' => &[T, A],
        'チ' => &[Ch, I],
        'ツ' => &[Ts, U],
        'テ' => &[T, E],
        'ト' => &[T, O],

        'ダ' => &[D, A],
        'デ' => &[D, E],
        'ド' => &[D, O],

        'ナ' => &[N, A],
        'ニ' => &[N, I],
        'ヌ' => &[N, U],
        'ネ' => &[N, E],
        'ノ' => &[N, O],

        'ハ' => &[H, A],
        'ヒ' => &[H, I],
        'フ' => &[F, U],
        'ヘ' => &[H, E],
        'ホ' => &[H, O],

        'バ' => &[B, A],
        'ビ' => &[B, I],
        'ブ' => &[B, U],
        'ベ' => &[B, E],
        'ボ' => &[B, O],

        'パ' => &[P, A],
        'ピ' => &[P, I],
        'プ' => &[P, U],
        'ペ' => &[P, E],
        'ポ' => &[P, O],

        'マ' => &[M, A],
        'ミ' => &[M, I],
        'ム' => &[M, U],
        'メ' => &[M, E],
        'モ' => &[M, O],

        'ヤ' | 'ャ' => &[Y, A],
        'ユ' | 'ュ' => &[Y, U],
        'ヨ' | 'ョ' => &[Y, O],

        'ラ' => &[R, A],
        'リ' => &[R, I],
        'ル' => &[R, U],
        'レ' => &[R, E],
        'ロ' => &[R, O],

        'ワ' | 'ヮ' => &[W, A],
        'ヰ' => &[I],
        'ヱ' => &[E],
        'ヲ' => &[O],

        'ヴ' => &[V, U],
        'ン' => &[MoraicN],
        'ッ' => &[Cl],
        _ => return None,
    };
    Some(p)
}

/// Converts a katakana (or hiragana) reading string into a sequence of [`Mora`]s.
///
/// Handles:
/// - Small kana digraphs (`ャュョァィゥェォ`, e.g., `キョ` -> `[Ky, O]`, `ファ` -> `[F, A]`)
/// - Geminate consonant (`ッ` -> `[Cl]`)
/// - Moraic nasal (`ン` -> `[MoraicN]`)
/// - Long vowel mark (`ー` -> repeats the preceding mora's vowel)
#[optimize(size)]
pub fn katakana_to_moras(input: &str) -> Vec<Mora> {
    let chars: Vec<char> = input.chars().map(to_katakana_char).collect();
    let mut moras: Vec<Mora> = Vec::with_capacity(chars.len());
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if c == 'ー' {
            if let Some(prev_vowel) = moras.last().and_then(Mora::vowel) {
                moras.push(Mora::new("ー", vec![prev_vowel]));
            }
            i += 1;
            continue;
        }

        if i + 1 < chars.len()
            && let Some(phonemes) = digraph_phonemes(c, chars[i + 1])
        {
            let mut text = String::new();
            text.push(c);
            text.push(chars[i + 1]);
            moras.push(Mora::new(text, phonemes.to_vec()));
            i += 2;
            continue;
        }

        if let Some(phonemes) = single_kana_phonemes(c) {
            let mut text = String::new();
            text.push(c);
            moras.push(Mora::new(text, phonemes.to_vec()));
        }
        i += 1;
    }

    moras
}

/// Exact `ja-l1-1` symbol inventory used by `chibi-tts` and `karikari-tts` v2 acoustic/duration models (53 tokens).
pub const CHIBI_SYMBOLS: [&str; 53] = [
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!", "a", "i", "u", "e", "o", "A", "I",
    "U", "E", "O", "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j",
    "v", "N", "cl", "sh", "ch", "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty",
    "dy", "kw", "gw",
];

pub const CHIBI_VOCAB_SIZE: usize = CHIBI_SYMBOLS.len();
pub const CHIBI_STRESS_SIZE: usize = 4;
pub const CHIBI_VOICES_DEFAULT: usize = 2;

pub const CHIBI_PAD: u16 = 0;
pub const CHIBI_BOS: u16 = 1;
pub const CHIBI_EOS: u16 = 2;
pub const CHIBI_SP: u16 = 3;
pub const CHIBI_UNK: u16 = 4;
pub const CHIBI_PAUSE: u16 = 5;
pub const CHIBI_QUESTION: u16 = 6;
pub const CHIBI_EXCLAMATION: u16 = 7;

pub const CHIBI_PITCH_NONE: i8 = 0;
pub const CHIBI_PITCH_LOW: i8 = 1;
pub const CHIBI_PITCH_HIGH: i8 = 2;
pub const CHIBI_PITCH_FALL: i8 = 3;

/// Looks up the exact `ja-l1-1` symbol ID for a string symbol.
#[optimize(size)]
pub fn chibi_symbol_id(sym: &str) -> Option<u16> {
    CHIBI_SYMBOLS.iter().position(|&s| s == sym).map(|idx| idx as u16)
}

#[inline]
pub const fn is_chibi_phone(id: u16) -> bool {
    id == CHIBI_UNK || (id >= 8 && (id as usize) < CHIBI_VOCAB_SIZE)
}

#[inline]
pub const fn is_chibi_voiced_vowel(id: u16) -> bool {
    id >= 8 && id <= 12
}

#[inline]
pub const fn is_chibi_edge(id: u16) -> bool {
    id == CHIBI_BOS || id == CHIBI_EOS
}

#[inline]
fn is_chibi_mora_end(sym: &str) -> bool {
    matches!(sym, "a" | "i" | "u" | "e" | "o" | "A" | "I" | "U" | "E" | "O" | "N" | "cl")
}

#[inline]
fn is_chibi_voiceless_onset(sym: &str) -> bool {
    matches!(
        sym,
        "k" | "s"
            | "t"
            | "h"
            | "p"
            | "f"
            | "sh"
            | "ch"
            | "ts"
            | "ky"
            | "hy"
            | "py"
            | "fy"
            | "ty"
            | "kw"
    )
}

#[inline]
fn is_chibi_fricative(sym: &str) -> bool {
    matches!(sym, "s" | "sh" | "h" | "f" | "hy" | "fy")
}

#[inline]
fn is_chibi_final_boundary(sym: &str) -> bool {
    matches!(sym, "_" | "?" | "!" | "<eos>")
}

#[inline]
fn is_chibi_boundary(sym: &str) -> bool {
    matches!(sym, "<sp>" | "_" | "?" | "!" | "<eos>")
}

/// Maps a [`Phoneme`] to its `ja-l1-1` symbol string.
#[optimize(size)]
pub const fn phoneme_to_chibi_sym(ph: Phoneme) -> &'static str {
    match ph {
        Phoneme::Pad => "<pad>",
        Phoneme::Bos => "<bos>",
        Phoneme::Eos => "<eos>",
        Phoneme::Pause => "_",
        Phoneme::ShortPause => "<sp>",
        Phoneme::A => "a",
        Phoneme::I => "i",
        Phoneme::U => "u",
        Phoneme::E => "e",
        Phoneme::O => "o",
        Phoneme::DevoicedA => "A",
        Phoneme::DevoicedI => "I",
        Phoneme::DevoicedU => "U",
        Phoneme::DevoicedE => "E",
        Phoneme::DevoicedO => "O",
        Phoneme::K => "k",
        Phoneme::G => "g",
        Phoneme::S => "s",
        Phoneme::Z => "z",
        Phoneme::T => "t",
        Phoneme::D => "d",
        Phoneme::N => "n",
        Phoneme::H => "h",
        Phoneme::B => "b",
        Phoneme::P => "p",
        Phoneme::M => "m",
        Phoneme::Y => "y",
        Phoneme::R => "r",
        Phoneme::W => "w",
        Phoneme::MoraicN => "N",
        Phoneme::Cl => "cl",
        Phoneme::Sh => "sh",
        Phoneme::Ch => "ch",
        Phoneme::Ts => "ts",
        Phoneme::Hy => "hy",
        Phoneme::Ky => "ky",
        Phoneme::Gy => "gy",
        Phoneme::Ny => "ny",
        Phoneme::By => "by",
        Phoneme::Py => "py",
        Phoneme::My => "my",
        Phoneme::Ry => "ry",
        Phoneme::J => "j",
        Phoneme::F => "f",
        Phoneme::V => "v",
        Phoneme::Fy => "fy",
        Phoneme::Ty => "ty",
        Phoneme::Dy => "dy",
        Phoneme::Kw => "kw",
        Phoneme::Gw => "gw",
    }
}

/// Applies `chibi-tts` rule `devoice-v2` to a Layer-1 symbol/pitch sequence (`no_std`).
#[optimize(size)]
pub fn devoice_v2(symbols: &[&str], stress: &[i8]) -> Vec<&'static str> {
    assert_eq!(symbols.len(), stress.len());
    struct MoraSpan {
        onset: Vec<&'static str>,
        end_idx: usize,
        pitch: i8,
        after: &'static str,
    }

    let intern = |s: &str| -> &'static str {
        chibi_symbol_id(s).map(|id| CHIBI_SYMBOLS[id as usize]).unwrap_or("<unk>")
    };

    let mut out: Vec<&'static str> = symbols.iter().map(|s| intern(s)).collect();
    let mut moras: Vec<MoraSpan> = Vec::new();
    let mut onset: Vec<&'static str> = Vec::new();

    for (i, &s) in out.iter().enumerate() {
        if is_chibi_boundary(s) {
            if let Some(last) = moras.last_mut()
                && (last.after.is_empty() || last.after == "<sp>")
            {
                last.after = s;
            }
            continue;
        }
        if is_chibi_mora_end(s) {
            moras.push(MoraSpan {
                onset: core::mem::take(&mut onset),
                end_idx: i,
                pitch: stress[i],
                after: "",
            });
        } else if chibi_symbol_id(s).is_some_and(is_chibi_phone) {
            onset.push(s);
        }
    }

    let mut done = vec![false; moras.len()];
    let candidate = |m: &MoraSpan, cur: &[&'static str]| -> bool {
        matches!(cur[m.end_idx], "i" | "u")
            && m.onset.last().copied().is_some_and(is_chibi_voiceless_onset)
    };
    let can_go = |k: usize, cur: &[&'static str]| -> bool {
        let m = &moras[k];
        if is_chibi_final_boundary(m.after) || k + 1 == moras.len() {
            return m.onset.last().copied() == Some("s") && cur[m.end_idx] == "u";
        }
        let nxt = &moras[k + 1];
        m.pitch != CHIBI_PITCH_FALL
            && out[nxt.end_idx] != "cl"
            && nxt.onset.first().copied().is_some_and(is_chibi_voiceless_onset)
    };

    let mut k = 0usize;
    while k < moras.len() {
        if !candidate(&moras[k], &out) || (k > 0 && done[k - 1]) || !can_go(k, &out) {
            k += 1;
            continue;
        }
        if k + 1 < moras.len()
            && !is_chibi_final_boundary(moras[k].after)
            && moras[k + 1].onset.first().copied().is_some_and(is_chibi_fricative)
            && candidate(&moras[k + 1], &out)
            && can_go(k + 1, &out)
        {
            done[k + 1] = true;
            k += 2;
            continue;
        }
        done[k] = true;
        k += 1;
    }

    for (m, &d) in moras.iter().zip(&done) {
        if d {
            out[m.end_idx] = match out[m.end_idx] {
                "i" => "I",
                "u" => "U",
                other => other,
            };
        }
    }
    out
}

/// Converts accent-annotated katakana phrases `(kana, accent_nucleus, pause_after)` into
/// `chibi-tts`-compatible `(token_ids, stress)` sequences (`no_std`).
#[optimize(size)]
pub fn katakana_phrases_to_chibi_input(
    phrases: &[(&str, u8, Option<&str>)],
    final_punct: Option<&str>,
) -> (Vec<u16>, Vec<i8>) {
    let mut syms: Vec<&'static str> = Vec::new();
    let mut stress: Vec<i8> = Vec::new();

    syms.push("<bos>");
    stress.push(CHIBI_PITCH_NONE);

    let mut emitted_any = false;
    for (p_idx, &(kana, accent, pause_after)) in phrases.iter().enumerate() {
        let moras = katakana_to_moras(kana);
        if moras.is_empty() {
            continue;
        }
        if emitted_any && syms.last().copied() != Some("_") {
            syms.push("<sp>");
            stress.push(CHIBI_PITCH_NONE);
        }
        emitted_any = true;

        let acc = accent as usize;
        for (m_idx, mora) in moras.iter().enumerate() {
            let pitch = match acc {
                0 => {
                    if m_idx == 0 {
                        CHIBI_PITCH_LOW
                    } else {
                        CHIBI_PITCH_HIGH
                    }
                }
                1 => {
                    if m_idx == 0 {
                        CHIBI_PITCH_FALL
                    } else {
                        CHIBI_PITCH_LOW
                    }
                }
                k => {
                    if m_idx == 0 {
                        CHIBI_PITCH_LOW
                    } else if m_idx + 1 == k {
                        CHIBI_PITCH_FALL
                    } else if m_idx + 1 < k {
                        CHIBI_PITCH_HIGH
                    } else {
                        CHIBI_PITCH_LOW
                    }
                }
            };
            for &ph in &mora.phonemes {
                syms.push(phoneme_to_chibi_sym(ph));
                stress.push(pitch);
            }
        }

        if let Some(p) = pause_after
            && p_idx + 1 < phrases.len()
        {
            syms.push(if p == "_" { "_" } else { "<sp>" });
            stress.push(CHIBI_PITCH_NONE);
        }
    }

    // The teacher always heard a boundary before the end of its input.
    syms.push(match final_punct {
        Some("?") => "?",
        Some("!") => "!",
        _ => "_",
    });
    stress.push(CHIBI_PITCH_NONE);

    syms.push("<eos>");
    stress.push(CHIBI_PITCH_NONE);

    let devoiced = devoice_v2(&syms, &stress);
    let ids: Vec<u16> = devoiced.iter().map(|&s| chibi_symbol_id(s).unwrap_or(CHIBI_UNK)).collect();
    (ids, stress)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn phoneme_id_and_symbol_roundtrip() {
        for id in 0..(Phoneme::COUNT as u16) {
            let p = Phoneme::from_id(id).expect("valid phoneme id");
            assert_eq!(p.as_id(), id);
            assert_eq!(Phoneme::parse_symbol(p.as_str()), Some(p));
        }
        assert_eq!(Phoneme::from_id(Phoneme::COUNT as u16), None);
        assert_eq!(Phoneme::parse_symbol("unknown"), None);
    }

    #[test]
    fn katakana_to_moras_digraphs_geminate_nasal_long_vowel() {
        // コーヒー: コ(k,o) ー(o) ヒ(h,i) ー(i)
        let coffee = katakana_to_moras("コーヒー");
        assert_eq!(coffee.len(), 4);
        assert_eq!(coffee[0].text_kana, "コ");
        assert_eq!(coffee[0].phonemes, vec![Phoneme::K, Phoneme::O]);
        assert_eq!(coffee[1].text_kana, "ー");
        assert_eq!(coffee[1].phonemes, vec![Phoneme::O]);
        assert_eq!(coffee[2].text_kana, "ヒ");
        assert_eq!(coffee[2].phonemes, vec![Phoneme::H, Phoneme::I]);
        assert_eq!(coffee[3].text_kana, "ー");
        assert_eq!(coffee[3].phonemes, vec![Phoneme::I]);

        // トウキョウ: ト ウ キョ ウ
        let tokyo = katakana_to_moras("トウキョウ");
        assert_eq!(tokyo.len(), 4);
        assert_eq!(tokyo[2].text_kana, "キョ");
        assert_eq!(tokyo[2].phonemes, vec![Phoneme::Ky, Phoneme::O]);

        // ニッポン: ニ ッ ポ ン
        let nippon = katakana_to_moras("ニッポン");
        assert_eq!(nippon.len(), 4);
        assert_eq!(nippon[1].phonemes, vec![Phoneme::Cl]);
        assert_eq!(nippon[3].phonemes, vec![Phoneme::MoraicN]);

        // ヴァイオリン & ファン & ティッシュ
        let fan = katakana_to_moras("ファン");
        assert_eq!(fan.len(), 2);
        assert_eq!(fan[0].text_kana, "ファ");
        assert_eq!(fan[0].phonemes, vec![Phoneme::F, Phoneme::A]);
        assert_eq!(fan[1].phonemes, vec![Phoneme::MoraicN]);

        let tissue = katakana_to_moras("ティッシュ");
        assert_eq!(tissue.len(), 3);
        assert_eq!(tissue[0].phonemes, vec![Phoneme::T, Phoneme::I]);
        assert_eq!(tissue[1].phonemes, vec![Phoneme::Cl]);
        assert_eq!(tissue[2].phonemes, vec![Phoneme::Sh, Phoneme::U]);

        let violin = katakana_to_moras("ヴァイオリン");
        assert_eq!(violin[0].phonemes, vec![Phoneme::V, Phoneme::A]);
    }

    #[test]
    fn tokyo_accent_rules_and_flatten() {
        // Heiban (accent = 0): サクラ -> L H H
        let heiban = AccentPhrase::from_katakana("サクラ", 0);
        assert_eq!(heiban.mora_pitches(), vec![0, 1, 1]);

        // Atamadaka (accent = 1): イノチ -> H L L
        let atamadaka = AccentPhrase::from_katakana("イノチ", 1);
        assert_eq!(atamadaka.mora_pitches(), vec![1, 0, 0]);

        // Nakadaka (accent = 2): ココロ -> L H L
        let nakadaka = AccentPhrase::from_katakana("ココロ", 2);
        assert_eq!(nakadaka.mora_pitches(), vec![0, 1, 0]);

        // Nakadaka (accent = 3): コーヒー -> L H H L
        let coffee = AccentPhrase::from_katakana("コーヒー", 3);
        assert_eq!(coffee.mora_pitches(), vec![0, 1, 1, 0]);

        // Odaka (accent = 3 on 3 moras): オトコ -> L H H
        let odaka = AccentPhrase::from_katakana("オトコ", 3);
        assert_eq!(odaka.mora_pitches(), vec![0, 1, 1]);

        // Flatten multi-phrase utterance plan
        let plan = UtterancePlan::new(vec![heiban, atamadaka]);
        let (ids, pitches) = plan.flatten();
        assert_eq!(ids.len(), pitches.len());
        assert_eq!(
            ids,
            vec![
                Phoneme::Bos.as_id(),
                // サ(s,a) ク(k,u) ラ(r,a)
                Phoneme::S.as_id(),
                Phoneme::A.as_id(),
                Phoneme::K.as_id(),
                Phoneme::U.as_id(),
                Phoneme::R.as_id(),
                Phoneme::A.as_id(),
                // pause
                Phoneme::Pause.as_id(),
                // イ(i) ノ(n,o) チ(ch,i)
                Phoneme::I.as_id(),
                Phoneme::N.as_id(),
                Phoneme::O.as_id(),
                Phoneme::Ch.as_id(),
                Phoneme::I.as_id(),
                Phoneme::Eos.as_id(),
            ]
        );
        assert_eq!(
            pitches,
            vec![
                0, // Bos
                0, 0, // サ (L)
                1, 1, // ク (H)
                1, 1, // ラ (H)
                0, // Pause
                1, // イ (H)
                0, 0, // ノ (L)
                0, 0, // チ (L)
                0, // Eos
            ]
        );
    }

    #[test]
    fn leading_long_vowel_does_not_panic() {
        let moras = katakana_to_moras("ーア");
        assert_eq!(moras.len(), 1);
        assert_eq!(moras[0].phonemes, vec![Phoneme::A]);
    }

    #[test]
    fn prosody_controls_and_empty_plan() {
        let empty = UtterancePlan::new(vec![]);
        assert_eq!(empty.flatten(), (vec![Phoneme::Bos.as_id(), Phoneme::Eos.as_id()], vec![0, 0]));

        let mut phrase = AccentPhrase::from_katakana("さくら", 0);
        assert_eq!(phrase.moras.len(), 3);
        phrase.moras[1].pitch_shift_semitones = 1.5;
        phrase.moras[2].duration_scale = 1.25;
        assert_eq!(phrase.moras[1].pitch_shift_semitones, 1.5);
        assert_eq!(phrase.moras[2].duration_scale, 1.25);
        assert_eq!(phrase.mora_pitches(), vec![0, 1, 1]);
    }
}
