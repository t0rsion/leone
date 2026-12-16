use crate::backend::{HostStaging, MemoryError, MemoryReservation};
use crate::constraint::JsonPiece;
use leone_gguf::{MetadataArray, MetadataValue};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use thiserror::Error;
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

/// The GGUF token type used by the GPT-2 vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

/// An error returned while loading or applying a GGUF tokenizer.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    #[error("GGUF tokenizer key {0:?} is missing")]
    Missing(String),
    #[error("GGUF tokenizer key {key:?} has the wrong type, expected {expected}")]
    WrongType { key: String, expected: &'static str },
    #[error("tokenizer model {0:?} is not supported; expected gpt2 with qwen2, qwen35, or llama-bpe pre-tokenization")]
    Unsupported(String),
    #[error("tokenizer has {tokens} tokens but {types} token types")]
    TypeCount { tokens: usize, types: usize },
    #[error("tokenizer token count exceeds u32")]
    TooManyTokens,
    #[error("tokenizer merge count exceeds u32")]
    TooManyMerges,
    #[error("token type code {code} at token {token} is not supported")]
    InvalidTokenType { token: usize, code: i32 },
    #[error("merge {index} has no separator")]
    InvalidMerge { index: usize },
    #[error("special token id {id} is outside a vocabulary of {tokens} tokens")]
    SpecialOutOfRange { id: u64, tokens: usize },
    #[error("token id {id} is outside a vocabulary of {tokens} tokens")]
    TokenOutOfRange { id: u32, tokens: usize },
    #[error("BPE piece {0:?} is absent from the vocabulary")]
    MissingPiece(String),
    #[error("tokenizer token {0:?} is missing")]
    MissingToken(String),
    #[error("decoded token bytes are not valid UTF-8")]
    InvalidUtf8,
    #[error("token {id} contains a character outside the GPT-2 byte map")]
    InvalidBytePiece { id: u32 },
    #[error("tokenizer {what} allocation failed")]
    Allocation { what: &'static str },
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizer {
    Qwen2,
    Qwen35,
    Llama3,
}

/// A supported GPT-2 byte-level BPE loaded from GGUF metadata.
#[derive(Debug)]
pub struct Tokenizer {
    decoded: PieceTable,
    token_types: Vec<TokenType>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<String, u32>,
    byte_encoder: [char; 256],
    bos: Option<u32>,
    eos: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    pre_tokenizer: PreTokenizer,
    _host_reservation: Option<MemoryReservation>,
}

impl Tokenizer {
    /// Loads one checked GPT-2 vocabulary, split rule, merge set, and special-token policy.
    pub fn from_metadata(
        metadata: &std::collections::BTreeMap<String, MetadataValue>,
    ) -> Result<Self, TokenizerError> {
        Self::from_metadata_inner(metadata)
    }

    /// Loads tokenizer data and keeps its conservative host reservation for its lifetime.
    pub fn from_metadata_with_host_staging(
        metadata: &std::collections::BTreeMap<String, MetadataValue>,
        staging: &HostStaging,
    ) -> Result<Self, TokenizerError> {
        let reservation = staging.reserve(tokenizer_host_bytes(metadata)?)?;
        let mut tokenizer = Self::from_metadata_inner(metadata)?;
        tokenizer._host_reservation = Some(reservation);
        Ok(tokenizer)
    }

    fn from_metadata_inner(
        metadata: &std::collections::BTreeMap<String, MetadataValue>,
    ) -> Result<Self, TokenizerError> {
        let pre_tokenizer = load_pre_tokenizer(metadata)?;
        let tokens = required_strings(metadata, "tokenizer.ggml.tokens")?;
        let type_codes = required_i32(metadata, "tokenizer.ggml.token_type")?;
        if tokens.len() != type_codes.len() {
            return Err(TokenizerError::TypeCount {
                tokens: tokens.len(),
                types: type_codes.len(),
            });
        }
        u32::try_from(tokens.len()).map_err(|_| TokenizerError::TooManyTokens)?;
        let token_types = load_token_types(type_codes)?;
        let token_to_id = load_token_ids(tokens)?;
        let merges = load_merges(metadata)?;
        let (byte_encoder, byte_decoder) = byte_maps()?;
        let (bos, eos, add_bos, add_eos) = load_special_tokens(metadata, tokens.len())?;
        Ok(Self {
            decoded: decode_pieces(tokens, &token_types, &byte_decoder)?,
            token_types,
            token_to_id,
            merges,
            byte_encoder,
            bos,
            eos,
            add_bos,
            add_eos,
            pre_tokenizer,
            _host_reservation: None,
        })
    }

    pub fn len(&self) -> usize {
        self.decoded.ranges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.decoded.ranges.is_empty()
    }

    pub const fn bos_token(&self) -> Option<u32> {
        self.bos
    }

    pub const fn eos_token(&self) -> Option<u32> {
        self.eos
    }

    /// Encodes plain text and applies the GGUF BOS and EOS defaults.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut output = Vec::new();
        if self.add_bos {
            if let Some(bos) = self.bos {
                output.push(bos);
            }
        }
        self.encode_piece_into(text, &mut output)?;
        if self.add_eos {
            if let Some(eos) = self.eos {
                output.push(eos);
            }
        }
        Ok(output)
    }

    /// Encodes plain text without adding BOS or EOS tokens.
    ///
    /// Text that spells a special token remains plain text. Call [`Self::token_id`]
    /// to add a trusted template token.
    pub fn encode_piece(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut output = Vec::new();
        self.encode_piece_into(text, &mut output)?;
        Ok(output)
    }

    /// Returns the exact vocabulary ID for one trusted template token.
    pub fn token_id(&self, token: &str) -> Result<u32, TokenizerError> {
        self.token_to_id
            .get(token)
            .copied()
            .ok_or_else(|| TokenizerError::MissingToken(token.to_owned()))
    }

    /// Returns the GGUF type of one token ID.
    pub(crate) fn token_type(&self, id: u32) -> Result<TokenType, TokenizerError> {
        let index = usize::try_from(id).map_err(|_| TokenizerError::TokenOutOfRange {
            id,
            tokens: self.decoded.ranges.len(),
        })?;
        self.token_types
            .get(index)
            .copied()
            .ok_or(TokenizerError::TokenOutOfRange {
                id,
                tokens: self.decoded.ranges.len(),
            })
    }

    fn encode_piece_into(&self, text: &str, output: &mut Vec<u32>) -> Result<(), TokenizerError> {
        let normalized;
        let text = if self.pre_tokenizer == PreTokenizer::Qwen35 {
            normalized = text.nfc().collect::<String>();
            normalized.as_str()
        } else {
            text
        };
        let digit_limit = match self.pre_tokenizer {
            PreTokenizer::Qwen2 | PreTokenizer::Qwen35 => 1,
            PreTokenizer::Llama3 => 3,
        };
        let marks_in_words = self.pre_tokenizer == PreTokenizer::Qwen35;
        let characters: Vec<char> = text.chars().collect();
        let mut word = BpeWord::default();
        for piece in pieces(&characters, digit_limit, marks_in_words) {
            word.encode(self, piece, output)?;
        }
        Ok(())
    }

    /// Returns decoded bytes for one token.
    ///
    /// Control and unused tokens return no bytes.
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>, TokenizerError> {
        self.piece(id).map(|(bytes, _)| bytes.to_vec())
    }

    /// Writes decoded bytes for one token into a reusable buffer.
    ///
    /// Control and unused tokens write no bytes.
    pub fn token_bytes_into(&self, id: u32, output: &mut Vec<u8>) -> Result<(), TokenizerError> {
        let (bytes, range) = self.lookup(id)?;
        output.clear();
        output.extend_from_slice(bytes);
        range.check(id)
    }

    pub(crate) fn piece(&self, id: u32) -> Result<(&[u8], JsonPiece), TokenizerError> {
        let (bytes, range) = self.lookup(id)?;
        range.check(id)?;
        Ok((bytes, range.json))
    }

    fn lookup(&self, id: u32) -> Result<(&[u8], &PieceRange), TokenizerError> {
        let entry = usize::try_from(id)
            .ok()
            .and_then(|index| self.decoded.ranges.get(index))
            .ok_or(TokenizerError::TokenOutOfRange {
                id,
                tokens: self.len(),
            })?;
        Ok((&self.decoded.bytes[entry.range.clone()], entry))
    }

    /// Returns the largest decoded token size in bytes.
    pub fn max_token_bytes(&self) -> usize {
        self.decoded.max_len
    }

    pub(crate) fn valid_byte_pieces(&self) -> bool {
        self.decoded.valid
    }

    /// Decodes tokens to UTF-8 text and omits control and unused tokens.
    pub fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        String::from_utf8(self.decode_bytes(tokens)?).map_err(|_| TokenizerError::InvalidUtf8)
    }

    /// Concatenates token bytes and omits control and unused tokens.
    ///
    /// A token boundary can split a UTF-8 character.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut bytes = Vec::new();
        for token in tokens {
            bytes.extend_from_slice(self.piece(*token)?.0);
        }
        Ok(bytes)
    }
}

#[derive(Default)]
struct BpeWord {
    text: String,
    key: String,
    symbols: Vec<Symbol>,
    pairs: BinaryHeap<Reverse<Pair>>,
}

impl BpeWord {
    fn encode(
        &mut self,
        tokenizer: &Tokenizer,
        piece: &[char],
        output: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        self.text.clear();
        self.symbols.clear();
        for c in piece {
            for byte in c.encode_utf8(&mut [0; 4]).bytes() {
                let start = self.text.len();
                self.text.push(tokenizer.byte_encoder[usize::from(byte)]);
                let i = self.symbols.len();
                self.symbols.push(Symbol {
                    start,
                    end: self.text.len(),
                    previous: i.checked_sub(1),
                    next: Some(i + 1),
                    live: true,
                });
            }
        }
        self.symbols.last_mut().expect("nonempty BPE piece").next = None;
        for right in 1..self.symbols.len() {
            self.queue_pair(tokenizer, right - 1, right);
        }
        self.merge(tokenizer);
        for symbol in self.symbols.iter().filter(|symbol| symbol.live) {
            let piece = &self.text[symbol.start..symbol.end];
            output.push(
                *tokenizer
                    .token_to_id
                    .get(piece)
                    .ok_or_else(|| TokenizerError::MissingPiece(piece.to_owned()))?,
            );
        }
        Ok(())
    }

    fn queue_pair(&mut self, tokenizer: &Tokenizer, left: usize, right: usize) {
        let end = self.symbols[right].end;
        let split = self.symbols[right].start;
        self.key.clear();
        self.key
            .push_str(&self.text[self.symbols[left].start..split]);
        self.key.push(' ');
        self.key.push_str(&self.text[split..end]);
        if let Some(&rank) = tokenizer.merges.get(&self.key) {
            self.pairs.push(Reverse(Pair {
                rank,
                left,
                right,
                end,
            }));
        }
    }

    fn merge(&mut self, tokenizer: &Tokenizer) {
        while let Some(Reverse(Pair {
            left, right, end, ..
        })) = self.pairs.pop()
        {
            // Merges keep the left start. The right symbol can grow while the pair is queued.
            if !self.symbols[left].live
                || !self.symbols[right].live
                || self.symbols[right].end != end
            {
                continue;
            }
            debug_assert_eq!(self.symbols[left].next, Some(right));
            self.symbols[left].end = end;
            self.symbols[right].live = false;
            self.symbols[left].next = self.symbols[right].next;
            if let Some(next) = self.symbols[left].next {
                self.symbols[next].previous = Some(left);
                self.queue_pair(tokenizer, left, next);
            }
            if let Some(previous) = self.symbols[left].previous {
                self.queue_pair(tokenizer, previous, left);
            }
        }
    }
}

fn load_pre_tokenizer(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
) -> Result<PreTokenizer, TokenizerError> {
    let model = required_string(metadata, "tokenizer.ggml.model")?;
    let pre = required_string(metadata, "tokenizer.ggml.pre")?;
    match (model, pre) {
        ("gpt2", "qwen2") => Ok(PreTokenizer::Qwen2),
        ("gpt2", "qwen35") => Ok(PreTokenizer::Qwen35),
        ("gpt2", "llama-bpe") => Ok(PreTokenizer::Llama3),
        _ => Err(TokenizerError::Unsupported(format!("{model}/{pre}"))),
    }
}

// The encoder needs the original GPT-2 strings. The decoder stores one contiguous byte
// table. A malformed vocabulary entry fails only if the caller asks for that piece.
#[derive(Debug)]
struct PieceTable {
    ranges: Vec<PieceRange>,
    bytes: Vec<u8>,
    max_len: usize,
    valid: bool,
}

#[derive(Debug)]
struct PieceRange {
    range: Range<usize>,
    valid: bool,
    json: JsonPiece,
}

impl PieceRange {
    fn check(&self, id: u32) -> Result<(), TokenizerError> {
        self.valid
            .then_some(())
            .ok_or(TokenizerError::InvalidBytePiece { id })
    }
}

fn decode_pieces(
    tokens: &[String],
    kinds: &[TokenType],
    decoder: &HashMap<char, u8>,
) -> Result<PieceTable, TokenizerError> {
    let mut ranges = Vec::new();
    let mut pieces = Vec::new();
    let allocation = || TokenizerError::Allocation {
        what: "token bytes",
    };
    ranges
        .try_reserve_exact(tokens.len())
        .map_err(|_| allocation())?;
    let size = tokens
        .iter()
        .try_fold(0usize, |sum, t| sum.checked_add(t.len()))
        .ok_or_else(allocation)?;
    pieces.try_reserve_exact(size).map_err(|_| allocation())?;
    let mut max_len = 0;
    for (token, kind) in tokens.iter().zip(kinds) {
        let start = pieces.len();
        let text = match kind {
            TokenType::Control | TokenType::Unused => "",
            _ => token.as_str(),
        };
        // token_bytes_into leaves any bytes before the first invalid character.
        pieces.extend(text.chars().map_while(|c| decoder.get(&c)));
        let length = text.chars().count();
        max_len = max_len.max(length);
        ranges.push(PieceRange {
            range: start..pieces.len(),
            valid: pieces.len() - start == length,
            json: JsonPiece::new(&pieces[start..]),
        });
    }
    Ok(PieceTable {
        valid: ranges.iter().all(|piece| piece.valid),
        ranges,
        bytes: pieces,
        max_len,
    })
}

fn load_token_types(type_codes: &[i32]) -> Result<Vec<TokenType>, TokenizerError> {
    let mut token_types = Vec::new();
    token_types
        .try_reserve_exact(type_codes.len())
        .map_err(|_| TokenizerError::Allocation {
            what: "token types",
        })?;
    for (token, code) in type_codes.iter().copied().enumerate() {
        token_types.push(token_type(token, code)?);
    }
    Ok(token_types)
}

fn load_token_ids(tokens: &[String]) -> Result<HashMap<String, u32>, TokenizerError> {
    let mut token_to_id = HashMap::new();
    token_to_id
        .try_reserve(tokens.len())
        .map_err(|_| TokenizerError::Allocation { what: "token IDs" })?;
    for (id, token) in tokens.iter().enumerate() {
        let id = u32::try_from(id).map_err(|_| TokenizerError::TooManyTokens)?;
        token_to_id.insert(clone_string(token, "token ID string")?, id);
    }
    Ok(token_to_id)
}

fn load_merges(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
) -> Result<HashMap<String, u32>, TokenizerError> {
    let mut merges = HashMap::new();
    let source_merges = required_strings(metadata, "tokenizer.ggml.merges")?;
    merges
        .try_reserve(source_merges.len())
        .map_err(|_| TokenizerError::Allocation { what: "merges" })?;
    for (index, merge) in source_merges.iter().enumerate() {
        merge
            .split_once(' ')
            .ok_or(TokenizerError::InvalidMerge { index })?;
        let rank = u32::try_from(index).map_err(|_| TokenizerError::TooManyMerges)?;
        merges.insert(clone_string(merge, "merge string")?, rank);
    }
    Ok(merges)
}

fn load_special_tokens(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
    token_count: usize,
) -> Result<(Option<u32>, Option<u32>, bool, bool), TokenizerError> {
    let bos = optional_id(metadata, "tokenizer.ggml.bos_token_id", token_count)?;
    let eos = optional_id(metadata, "tokenizer.ggml.eos_token_id", token_count)?;
    let add_bos = optional_bool(metadata, "tokenizer.ggml.add_bos_token")?.unwrap_or(false);
    let add_eos = optional_bool(metadata, "tokenizer.ggml.add_eos_token")?.unwrap_or(false);
    Ok((bos, eos, add_bos, add_eos))
}

#[derive(Debug)]
struct Symbol {
    start: usize,
    end: usize,
    previous: Option<usize>,
    next: Option<usize>,
    live: bool,
}

// Lower ranks merge first. Equal ranks merge from left to right.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pair {
    rank: u32,
    left: usize,
    right: usize,
    end: usize,
}

fn pieces(
    characters: &[char],
    digit_limit: usize,
    marks_in_words: bool,
) -> impl Iterator<Item = &[char]> {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == characters.len() {
            return None;
        }
        let end = contraction_end(characters, start)
            .or_else(|| letter_end(characters, start, marks_in_words))
            .or_else(|| number_end(characters, start, digit_limit))
            .or_else(|| punctuation_end(characters, start, marks_in_words))
            .unwrap_or_else(|| whitespace_end(characters, start));
        let piece = &characters[start..end];
        start = end;
        Some(piece)
    })
}

#[cfg(test)]
fn bpe_split(text: &str, digit_limit: usize, marks_in_words: bool) -> Vec<String> {
    pieces(
        &text.chars().collect::<Vec<_>>(),
        digit_limit,
        marks_in_words,
    )
    .map(|piece| piece.iter().collect())
    .collect()
}

fn contraction_end(characters: &[char], position: usize) -> Option<usize> {
    if characters[position] != '\'' || position + 1 >= characters.len() {
        return None;
    }
    let next = contraction_case_fold(characters[position + 1]);
    if matches!(next, 's' | 't' | 'm' | 'd') {
        return Some(position + 2);
    }
    if position + 2 < characters.len() {
        let last = contraction_case_fold(characters[position + 2]);
        if matches!((next, last), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
            return Some(position + 3);
        }
    }
    None
}

fn contraction_case_fold(value: char) -> char {
    // The Unicode case-insensitive contraction rule also matches long s.
    if value == '\u{017f}' {
        's'
    } else {
        value.to_ascii_lowercase()
    }
}

fn letter_end(characters: &[char], position: usize, marks_in_words: bool) -> Option<usize> {
    let character = characters[position];
    if character == '\r'
        || character == '\n'
        || is_number(character)
        || (!is_word_character(character, marks_in_words)
            && !characters
                .get(position + 1)
                .copied()
                .is_some_and(|value| is_word_character(value, marks_in_words)))
    {
        return None;
    }
    let mut end = position + 1;
    while characters
        .get(end)
        .copied()
        .is_some_and(|value| is_word_character(value, marks_in_words))
    {
        end += 1;
    }
    Some(end)
}

fn number_end(characters: &[char], position: usize, digit_limit: usize) -> Option<usize> {
    if !is_number(characters[position]) {
        return None;
    }
    let mut end = position + 1;
    while end - position < digit_limit && characters.get(end).copied().is_some_and(is_number) {
        end += 1;
    }
    Some(end)
}

fn punctuation_end(characters: &[char], position: usize, marks_in_words: bool) -> Option<usize> {
    let start = if characters[position] == ' ' {
        position + 1
    } else {
        position
    };
    if !is_punctuation_at(characters, start, marks_in_words) {
        return None;
    }
    let mut end = start;
    while characters
        .get(end)
        .copied()
        .is_some_and(|value| is_punctuation_character(value, marks_in_words))
    {
        end += 1;
    }
    while matches!(characters.get(end), Some('\r' | '\n')) {
        end += 1;
    }
    Some(end)
}

fn is_punctuation_at(characters: &[char], position: usize, marks_in_words: bool) -> bool {
    characters
        .get(position)
        .copied()
        .is_some_and(|value| is_punctuation_character(value, marks_in_words))
}

fn is_punctuation_character(value: char, marks_in_words: bool) -> bool {
    !is_whitespace(value) && !is_word_character(value, marks_in_words) && !is_number(value)
}

fn is_word_character(value: char, marks_in_words: bool) -> bool {
    is_letter(value) || (marks_in_words && is_mark(value))
}

fn is_mark(character: char) -> bool {
    matches!(
        get_general_category(character),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

fn whitespace_end(characters: &[char], position: usize) -> usize {
    let mut end = position;
    let mut last_newline = None;
    while characters.get(end).copied().is_some_and(is_whitespace) {
        if matches!(characters[end], '\r' | '\n') {
            last_newline = Some(end + 1);
        }
        end += 1;
    }
    if let Some(newline) = last_newline {
        newline
    } else if end - position > 1 && end < characters.len() {
        end - 1
    } else if end > position {
        end
    } else {
        position + 1
    }
}

fn is_letter(character: char) -> bool {
    matches!(
        get_general_category(character),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

fn is_number(character: char) -> bool {
    matches!(
        get_general_category(character),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

fn is_whitespace(character: char) -> bool {
    character.is_whitespace()
}

fn byte_maps() -> Result<([char; 256], HashMap<char, u8>), TokenizerError> {
    let mut encoder = ['\0'; 256];
    let mut assigned = [false; 256];
    for byte in (b'!'..=b'~').chain(0xa1..=0xac).chain(0xae..=0xff) {
        encoder[usize::from(byte)] = char::from(byte);
        assigned[usize::from(byte)] = true;
    }
    let mut extra = 0_u32;
    for byte in 0_u16..=255 {
        if !assigned[usize::from(byte)] {
            encoder[usize::from(byte)] =
                char::from_u32(256 + extra).expect("GPT-2 byte map is valid Unicode");
            extra += 1;
        }
    }
    let mut decoder = HashMap::new();
    decoder
        .try_reserve(encoder.len())
        .map_err(|_| TokenizerError::Allocation {
            what: "byte decoder",
        })?;
    for (byte, character) in encoder.iter().copied().enumerate() {
        decoder.insert(character, byte as u8);
    }
    Ok((encoder, decoder))
}

fn clone_string(value: &str, what: &'static str) -> Result<String, TokenizerError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_| TokenizerError::Allocation { what })?;
    result.push_str(value);
    Ok(result)
}

// This is a checked upper bound for retained tokenizer storage. It includes
// copied strings, vector headers, and rounded hash table buckets.
fn tokenizer_host_bytes(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
) -> Result<u64, TokenizerError> {
    let sizes = tokenizer_metadata_sizes(metadata)?;
    let string_bytes = sizes
        .token_text_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(sizes.merge_text_bytes))
        .ok_or(TokenizerError::Allocation {
            what: "tokenizer strings",
        })?;
    tokenizer_table_bytes(string_bytes, sizes)
}

struct TokenizerSizes {
    token_text_bytes: u64,
    merge_text_bytes: u64,
    token_count: u64,
    type_count: u64,
    merge_count: u64,
}

struct TokenizerCollections<'a> {
    tokens: &'a [String],
    type_codes: &'a [i32],
    merges: &'a [String],
}

fn tokenizer_metadata_sizes(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
) -> Result<TokenizerSizes, TokenizerError> {
    let collections = tokenizer_collections(metadata)?;
    let token_text_bytes = strings_bytes(collections.tokens, "token text bytes")?;
    let merge_text_bytes = strings_bytes(collections.merges, "merge text bytes")?;
    Ok(TokenizerSizes {
        token_text_bytes,
        merge_text_bytes,
        token_count: collection_count(collections.tokens.len(), "token count")?,
        type_count: collection_count(collections.type_codes.len(), "token type count")?,
        merge_count: collection_count(collections.merges.len(), "merge count")?,
    })
}

fn tokenizer_collections(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
) -> Result<TokenizerCollections<'_>, TokenizerError> {
    Ok(TokenizerCollections {
        tokens: required_strings(metadata, "tokenizer.ggml.tokens")?,
        type_codes: required_i32(metadata, "tokenizer.ggml.token_type")?,
        merges: required_strings(metadata, "tokenizer.ggml.merges")?,
    })
}

fn collection_count(count: usize, what: &'static str) -> Result<u64, TokenizerError> {
    u64::try_from(count).map_err(|_| TokenizerError::Allocation { what })
}

fn tokenizer_table_bytes(mut bytes: u64, sizes: TokenizerSizes) -> Result<u64, TokenizerError> {
    bytes = add_sized_count(bytes, sizes.token_count, std::mem::size_of::<PieceRange>())?;
    bytes = add_sized_count(bytes, sizes.type_count, std::mem::size_of::<TokenType>())?;
    bytes = add_sized_count(bytes, 1, std::mem::size_of::<Vec<PieceRange>>())?;
    bytes = add_sized_count(bytes, 1, std::mem::size_of::<Vec<u8>>())?;
    bytes = add_sized_count(bytes, 1, std::mem::size_of::<Vec<TokenType>>())?;
    bytes = bytes
        .checked_add(hash_map_bytes::<(String, u32)>(
            sizes.token_count,
            "token ID map",
        )?)
        .ok_or(TokenizerError::Allocation {
            what: "tokenizer layout",
        })?;
    bytes = bytes
        .checked_add(hash_map_bytes::<(String, u32)>(
            sizes.merge_count,
            "merge map",
        )?)
        .ok_or(TokenizerError::Allocation {
            what: "tokenizer layout",
        })?;
    bytes
        .checked_add(hash_map_bytes::<(char, u8)>(256, "byte decoder")?)
        .ok_or(TokenizerError::Allocation {
            what: "tokenizer layout",
        })
}

// This bound follows the pinned hash table layout: twice the entry count,
// rounded to a power of two, plus control bytes and alignment allowance.
fn hash_map_bytes<T>(count: u64, what: &'static str) -> Result<u64, TokenizerError> {
    if count == 0 {
        return Ok(0);
    }
    let minimum_buckets = count
        .max(4)
        .checked_mul(2)
        .ok_or(TokenizerError::Allocation { what })?;
    let buckets = minimum_buckets
        .checked_next_power_of_two()
        .ok_or(TokenizerError::Allocation { what })?;
    let entry_bytes =
        u64::try_from(std::mem::size_of::<T>()).map_err(|_| TokenizerError::Allocation { what })?;
    buckets
        .checked_mul(
            entry_bytes
                .checked_add(1)
                .ok_or(TokenizerError::Allocation { what })?,
        )
        .and_then(|value| value.checked_add(64))
        .ok_or(TokenizerError::Allocation { what })
}

fn strings_bytes(values: &[String], what: &'static str) -> Result<u64, TokenizerError> {
    values.iter().try_fold(0_u64, |total, value| {
        total
            .checked_add(
                u64::try_from(value.len()).map_err(|_| TokenizerError::Allocation { what })?,
            )
            .ok_or(TokenizerError::Allocation { what })
    })
}

fn add_sized_count(bytes: u64, count: u64, size: usize) -> Result<u64, TokenizerError> {
    let size = u64::try_from(size).map_err(|_| TokenizerError::Allocation {
        what: "tokenizer layout",
    })?;
    let addition = count.checked_mul(size).ok_or(TokenizerError::Allocation {
        what: "tokenizer layout",
    })?;
    bytes
        .checked_add(addition)
        .ok_or(TokenizerError::Allocation {
            what: "tokenizer layout",
        })
}

fn token_type(token: usize, code: i32) -> Result<TokenType, TokenizerError> {
    match code {
        1 => Ok(TokenType::Normal),
        2 => Ok(TokenType::Unknown),
        3 => Ok(TokenType::Control),
        4 => Ok(TokenType::UserDefined),
        5 => Ok(TokenType::Unused),
        6 => Ok(TokenType::Byte),
        _ => Err(TokenizerError::InvalidTokenType { token, code }),
    }
}

fn required_string<'a>(
    metadata: &'a std::collections::BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<&'a str, TokenizerError> {
    metadata
        .get(key)
        .and_then(MetadataValue::as_str)
        .ok_or_else(|| match metadata.contains_key(key) {
            true => TokenizerError::WrongType {
                key: key.to_owned(),
                expected: "string",
            },
            false => TokenizerError::Missing(key.to_owned()),
        })
}

fn required_strings<'a>(
    metadata: &'a std::collections::BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<&'a [String], TokenizerError> {
    match metadata.get(key) {
        Some(MetadataValue::Array(MetadataArray::String(values))) => Ok(values),
        Some(_) => Err(TokenizerError::WrongType {
            key: key.to_owned(),
            expected: "string array",
        }),
        None => Err(TokenizerError::Missing(key.to_owned())),
    }
}

fn required_i32<'a>(
    metadata: &'a std::collections::BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<&'a [i32], TokenizerError> {
    match metadata.get(key) {
        Some(MetadataValue::Array(MetadataArray::Int32(values))) => Ok(values),
        Some(_) => Err(TokenizerError::WrongType {
            key: key.to_owned(),
            expected: "i32 array",
        }),
        None => Err(TokenizerError::Missing(key.to_owned())),
    }
}

fn optional_id(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
    key: &str,
    tokens: usize,
) -> Result<Option<u32>, TokenizerError> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let id = value.as_u64().ok_or_else(|| TokenizerError::WrongType {
        key: key.to_owned(),
        expected: "unsigned integer",
    })?;
    let token_count =
        u64::try_from(tokens).map_err(|_| TokenizerError::SpecialOutOfRange { id, tokens })?;
    if id >= token_count {
        return Err(TokenizerError::SpecialOutOfRange { id, tokens });
    }
    let id = u32::try_from(id).map_err(|_| TokenizerError::SpecialOutOfRange { id, tokens })?;
    Ok(Some(id))
}

fn optional_bool(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<bool>, TokenizerError> {
    match metadata.get(key) {
        Some(MetadataValue::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(TokenizerError::WrongType {
            key: key.to_owned(),
            expected: "boolean",
        }),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryBudget;
    use leone_gguf::Gguf;
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};

    #[test]
    fn qwen2_split_keeps_expected_boundaries() {
        assert_eq!(
            bpe_split("Hello,  world\n42's", 1, false),
            ["Hello", ",", " ", " world", "\n", "4", "2", "'s"]
        );
        assert_eq!(bpe_split("  x", 1, false), [" ", " x"]);
    }

    #[test]
    fn llama3_split_groups_at_most_three_digits() {
        assert_eq!(bpe_split("1234567", 3, false), ["123", "456", "7"]);
    }

    #[test]
    fn qwen35_split_keeps_marks_with_words() {
        assert_eq!(
            bpe_split("कि! a\u{035c}?", 1, true),
            ["कि", "!", " a\u{035c}", "?"]
        );
        assert_eq!(bpe_split("123", 1, true), ["1", "2", "3"]);
        assert_eq!(bpe_split("'ſt", 1, true), ["'ſ", "t"]);
    }

    #[test]
    fn stale_pairs_do_not_merge_a_longer_right_symbol() {
        let mut tokenizer = Tokenizer::from_metadata(&staged_metadata()).unwrap();
        tokenizer.merges = HashMap::from([("b c".into(), 0), ("a b".into(), 1), ("a a".into(), 2)]);
        tokenizer.token_to_id =
            HashMap::from([("a".into(), 1), ("bc".into(), 2), ("aa".into(), 3)]);
        assert_eq!(tokenizer.encode_piece("abc").unwrap(), [1, 2]);
        assert_eq!(tokenizer.encode_piece("aaa").unwrap(), [3, 1]);
    }

    #[test]
    fn qwen35_normalizes_plain_text_and_keeps_template_tokens_explicit() {
        let (byte_encoder, _) = byte_maps().unwrap();
        let mut metadata = staged_metadata();
        let mut tokens: Vec<String> = byte_encoder.iter().map(char::to_string).collect();
        tokens.push("<|im_end|>".to_owned());
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(MetadataArray::String(tokens)),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(MetadataArray::Int32([vec![1; 256], vec![3]].concat())),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::Uint32(256),
        );
        let tokenizer = Tokenizer::from_metadata(&metadata).unwrap();
        let encoded = tokenizer.encode_piece("a\u{0301}").unwrap();
        assert_eq!(tokenizer.decode(&encoded).unwrap(), "á");
        assert_eq!(tokenizer.token_id("<|im_end|>").unwrap(), 256);
        assert_ne!(tokenizer.encode_piece("<|im_end|>").unwrap(), [256]);
        assert!(tokenizer.token_bytes(256).unwrap().is_empty());
        assert_eq!(
            tokenizer.encode("a").unwrap(),
            tokenizer.encode_piece("a").unwrap()
        );
        assert_eq!(tokenizer.eos_token(), Some(256));
    }

    #[test]
    fn byte_map_round_trips_every_byte() {
        let (encoder, decoder) = byte_maps().unwrap();
        for byte in 0_u16..=255 {
            assert_eq!(decoder[&encoder[usize::from(byte)]], byte as u8);
        }
    }

    #[test]
    fn staged_tokenizer_denial_leaves_ledger_empty() {
        let metadata = staged_metadata();
        let staging = HostStaging::new(MemoryBudget::limited(1).unwrap());
        assert!(matches!(
            Tokenizer::from_metadata_with_host_staging(&metadata, &staging),
            Err(TokenizerError::Memory(MemoryError::BudgetExceeded { .. }))
        ));
        assert_eq!(staging.snapshot().live_bytes, 0);
        assert_eq!(staging.snapshot().reserved_bytes, 0);
    }

    #[test]
    fn staged_tokenizer_holds_its_lease_until_drop() {
        let metadata = staged_metadata();
        let staging = HostStaging::new(MemoryBudget::limited(1_000_000).unwrap());
        let tokenizer = Tokenizer::from_metadata_with_host_staging(&metadata, &staging).unwrap();
        assert!(!tokenizer.is_empty());
        assert!(staging.snapshot().reserved_bytes > 0);
        drop(tokenizer);
        assert_eq!(staging.snapshot().live_bytes, 0);
        assert_eq!(staging.snapshot().reserved_bytes, 0);
    }

    fn staged_metadata() -> BTreeMap<String, MetadataValue> {
        BTreeMap::from([
            (
                "tokenizer.ggml.model".to_owned(),
                MetadataValue::String("gpt2".to_owned()),
            ),
            (
                "tokenizer.ggml.pre".to_owned(),
                MetadataValue::String("qwen2".to_owned()),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                MetadataValue::Array(MetadataArray::String(vec!["a".to_owned()])),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                MetadataValue::Array(MetadataArray::Int32(vec![1])),
            ),
            (
                "tokenizer.ggml.merges".to_owned(),
                MetadataValue::Array(MetadataArray::String(Vec::new())),
            ),
        ])
    }

    #[test]
    #[ignore = "requires the Qwen3 model and llama-tokenize oracle"]
    fn qwen3_tokenizer_matches_llama_cpp_on_fixed_corpus() -> Result<(), Box<dyn Error>> {
        let model = model_path();
        let gguf = Gguf::open(&model)?;
        let tokenizer = Tokenizer::from_metadata(gguf.metadata())?;
        let oracle = oracle_path();
        let cases = vec![
            "".to_owned(),
            "a".to_owned(),
            "Hello, world!".to_owned(),
            "The quick brown fox jumps over 13 lazy dogs.".to_owned(),
            " leading".to_owned(),
            "trailing ".to_owned(),
            "  two   spaces    here".to_owned(),
            "tabs\tand\nnewlines\r\n".to_owned(),
            "don't I'LL we're".to_owned(),
            "1234567890".to_owned(),
            "naive café".to_owned(),
            "smørbrød på blåbærtur".to_owned(),
            "Hei verden".to_owned(),
            "中文测试".to_owned(),
            "日本語の文".to_owned(),
            "Привет, мир".to_owned(),
            "مرحبا بالعالم".to_owned(),
            "emoji: 😀🚀🧪".to_owned(),
            "a\n\n\n b".to_owned(),
            "leone ".repeat(512),
        ];
        for text in cases {
            let expected = oracle_tokens(&oracle, &model, &text)?;
            let actual = tokenizer.encode(&text)?;
            assert_eq!(actual, expected, "token mismatch for {text:?}");
            assert_eq!(tokenizer.decode(&actual)?, text);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the llama-bpe vocabulary and llama-tokenize oracle"]
    fn llama3_tokenizer_matches_llama_cpp_on_fixed_corpus() -> Result<(), Box<dyn Error>> {
        let model = llama_model_path();
        let gguf = Gguf::open(&model)?;
        let tokenizer = Tokenizer::from_metadata(gguf.metadata())?;
        let oracle = oracle_path();
        let cases = [
            "",
            "Hello, world!",
            "1234567890",
            "Llama 3 groups 123 digits, then 456.",
            "don't I'LL we're",
            "  two   spaces    here",
            "tabs\tand\nnewlines\r\n",
            "smørbrød på blåbærtur",
            "中文测试",
            "emoji: 😀🚀🧪",
        ];
        for text in cases {
            let expected = oracle_tokens(&oracle, &model, text)?;
            let actual = tokenizer.encode_piece(text)?;
            assert_eq!(actual, expected, "token mismatch for {text:?}");
            assert_eq!(tokenizer.decode(&actual)?, text);
        }
        Ok(())
    }

    fn oracle_tokens(oracle: &Path, model: &Path, text: &str) -> Result<Vec<u32>, Box<dyn Error>> {
        let mut child = Command::new(oracle)
            .args(["-m", model.to_str().ok_or("non-UTF-8 model path")?])
            .args(["--stdin", "--ids", "--no-escape", "--no-bos"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        child
            .stdin
            .take()
            .ok_or("missing oracle stdin")?
            .write_all(text.as_bytes())?;
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(format!("llama-tokenize exited with {}", output.status).into());
        }
        let stdout = String::from_utf8(output.stdout)?;
        let ids = stdout.trim().trim_start_matches('[').trim_end_matches(']');
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        ids.split(',')
            .map(|value| value.trim().parse().map_err(Into::into))
            .collect()
    }

    fn model_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-8B-Q4_K_M.gguf")
    }

    fn llama_model_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../external/llama.cpp/models/ggml-vocab-llama-bpe.gguf")
    }

    /// Returns the path of the `llama-tokenize` oracle.
    ///
    /// The default is the pinned build that `scripts/fetch-llama-cpp.sh`
    /// produces. Set `LLAMA_TOKENIZE` to point at another build.
    fn oracle_path() -> PathBuf {
        std::env::var_os("LLAMA_TOKENIZE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../external/llama.cpp/build/bin/llama-tokenize")
            })
    }
}
