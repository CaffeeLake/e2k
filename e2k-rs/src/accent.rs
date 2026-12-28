use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::path::Path;

use ndarray::{concatenate, Axis};

use crate::error::format_err;
use crate::nn::{Embedding, Gru, Linear};
use crate::safetensors::SafeTensors;
use crate::Result;

/// Predicts the pitch accent core of a Katakana word: a neural model trained on
/// Unidic, plus a dictionary of the Unidic words it gets wrong.
pub struct AccentPredictor {
    symbols: Vec<String>,
    in_index: HashMap<char, usize>,
    emb: Embedding,
    rnn: Gru,
    rnn_rev: Gru,
    head: Linear,
    dictionary: HashMap<String, i32>,
}

impl AccentPredictor {
    /// Loads a model file, without a dictionary: see [`Self::with_dictionary_path`].
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        let symbols: Vec<String> = st.meta("in_table")?.split('\0').map(String::from).collect();
        let in_index = symbols
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.chars().next().map(|c| (c, i)))
            .collect();
        Ok(Self {
            symbols,
            in_index,
            emb: Embedding::load(&st, "emb.weight")?,
            rnn: Gru::load(&st, "rnn", "")?,
            rnn_rev: Gru::load(&st, "rnn", "_reverse")?,
            head: Linear::load(&st, "head")?,
            dictionary: HashMap::new(),
        })
    }

    /// Looks words up in an `accent-dict.json.zip` before running the model. It
    /// only fits the model it was built from with `e2k_train/accent_dict.py`.
    pub fn with_dictionary_path(self, path: impl AsRef<Path>) -> Result<Self> {
        self.with_dictionary_bytes(&std::fs::read(path)?)
    }

    pub fn with_dictionary_bytes(mut self, bytes: &[u8]) -> Result<Self> {
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes))?;
        let mut json = String::new();
        archive
            .by_name("accent-dict.json")?
            .read_to_string(&mut json)?;
        // {accent: space separated readings}
        let accents: HashMap<String, String> = serde_json::from_str(&json)?;
        self.dictionary.clear();
        for (accent, readings) in &accents {
            let accent = accent
                .parse()
                .map_err(|_| format_err(format!("bad accent `{accent}`")))?;
            self.dictionary
                .extend(readings.split(' ').map(|r| (r.to_string(), accent)));
        }
        Ok(self)
    }

    /// Valid Katakana symbols; anything else is ignored.
    pub fn in_table(&self) -> &[String] {
        &self.symbols
    }

    /// Returns the accent core position (0 = heiban) of `katakana`.
    pub fn predict(&self, katakana: &str) -> i32 {
        let katakana: String = katakana
            .chars()
            .filter(|c| self.in_index.contains_key(c))
            .collect();
        if let Some(&accent) = self.dictionary.get(&katakana) {
            return accent;
        }
        let idx: Vec<usize> = katakana.chars().map(|c| self.in_index[&c]).collect();
        if idx.is_empty() {
            return 0;
        }
        let x = self.emb.forward(&idx);
        let (_, hf) = self.rnn.forward(x.view(), false);
        let (_, hr) = self.rnn_rev.forward(x.view(), true);
        let h = concatenate(Axis(0), &[hf.view(), hr.view()]).expect("1-d");
        // The head predicts the accent position relative to the word length.
        let rel = self.head.forward(h.view())[0];
        (rel * idx.len() as f32 + 0.5) as i32
    }
}
