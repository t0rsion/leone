//! Applies byte-exact output constraints before token sampling.

use crate::{BackendError, StopTokenSet, Temperature, Tokenizer, TokenizerError};
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fmt;
use thiserror::Error;

/// A supported output-language constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputConstraint {
    /// Emits one JSON object with optional surrounding whitespace.
    JsonObject,
}

/// An error returned when an output constraint cannot admit a token.
#[derive(Debug, Error)]
pub enum ConstraintError {
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error("the output constraint admits no vocabulary token")]
    NoValidToken,
    #[error("the selected token violates the output constraint")]
    InvalidTransition,
    #[error("the output constraint exceeds its admitted byte capacity")]
    Capacity,
}

#[derive(Debug)]
pub(crate) struct JsonObjectConstraint {
    bytes: Vec<u8>,
    remaining: usize,
}

impl JsonObjectConstraint {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            remaining: usize::MAX,
        }
    }

    pub(crate) fn with_capacity(capacity: usize) -> Result<Self, BackendError> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|error| BackendError::operation("reserve output constraint bytes", error))?;
        Ok(Self {
            bytes,
            remaining: capacity,
        })
    }

    pub(crate) fn mask(
        &mut self,
        logits: &mut [f32],
        tokenizer: &Tokenizer,
        stops: StopTokenSet,
        temperature: Temperature,
    ) -> Result<(), ConstraintError> {
        let string_state = self.compact();
        let greedy = can_skip_losing_tokens(temperature, tokenizer, logits.len());
        let complete = self.is_complete();
        let mut best = f32::NEG_INFINITY;
        for (index, logit) in logits.iter_mut().enumerate() {
            // Greedy ties go to the earlier token. Only a higher logit can change the winner.
            if greedy && *logit <= best {
                *logit = f32::NEG_INFINITY;
                continue;
            }
            let token = u32::try_from(index).map_err(|_| ConstraintError::NoValidToken)?;
            if self.admits(token, tokenizer, stops, complete, string_state)? && logit.is_finite() {
                best = best.max(*logit);
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        if best.is_finite() {
            Ok(())
        } else {
            Err(ConstraintError::NoValidToken)
        }
    }

    fn admits(
        &mut self,
        token: u32,
        tokenizer: &Tokenizer,
        stops: StopTokenSet,
        complete: bool,
        string_state: JsonStringPrefix,
    ) -> Result<bool, ConstraintError> {
        if stops.contains(token) {
            return Ok(complete);
        }
        let (bytes, piece) = tokenizer.piece(token)?;
        Ok(self.allows_bytes(bytes, piece, string_state))
    }

    pub(crate) fn replay(
        &mut self,
        tokens: &[u32],
        tokenizer: &Tokenizer,
        stops: StopTokenSet,
    ) -> Result<(), ConstraintError> {
        for &token in tokens {
            // A later exponent can hide overflow at an earlier token boundary.
            self.compact();
            self.accept(token, tokenizer, stops)?;
        }
        Ok(())
    }

    pub(crate) fn accept(
        &mut self,
        token: u32,
        tokenizer: &Tokenizer,
        stops: StopTokenSet,
    ) -> Result<(), ConstraintError> {
        if stops.contains(token) {
            return self
                .is_complete()
                .then_some(())
                .ok_or(ConstraintError::InvalidTransition);
        }
        let (bytes, _) = tokenizer.piece(token)?;
        if bytes.len() > self.remaining {
            return Err(ConstraintError::Capacity);
        }
        let before = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        if bytes.is_empty() || !valid_object_prefix(&self.bytes) {
            self.bytes.truncate(before);
            return Err(ConstraintError::InvalidTransition);
        }
        self.remaining -= bytes.len();
        Ok(())
    }

    // Only compact admitted prefixes. Keep one member before a comma
    // so a trailing comma stays invalid.
    fn compact(&mut self) -> JsonStringPrefix {
        // serde_json admits at most 127 open containers.
        let mut stack = [0; 128];
        let mut depth = 0;
        let (mut read, mut write) = (0, 0);
        while read < self.bytes.len() {
            let next = read + 1;
            match self.bytes[read] {
                b'"' => match quoted_len(&self.bytes[next..]) {
                    Ok(len) => {
                        // CheckedValue ignores string values and allows duplicate keys.
                        self.bytes[write..write + 2].fill(b'"');
                        write += 2;
                        read = next + len;
                        continue;
                    }
                    Err(state) => return self.compact_open_string(read, write, state),
                },
                b'[' | b'{' => {
                    stack[depth] = write;
                    depth += 1;
                }
                b']' | b'}' => {
                    depth -= 1;
                    write = stack[depth] + 1;
                }
                b',' => {
                    let open = stack[depth - 1];
                    let member = if self.bytes[open] == b'[' {
                        b"0".as_slice()
                    } else {
                        br#""":0"#
                    };
                    write = open + 1 + member.len();
                    self.bytes[open + 1..write].copy_from_slice(member);
                }
                _ => {}
            }
            self.bytes[write] = self.bytes[read];
            write += 1;
            read = next;
        }
        self.bytes.truncate(write);
        JsonStringPrefix::Outside
    }

    fn compact_open_string(
        &mut self,
        read: usize,
        write: usize,
        state: JsonStringPrefix,
    ) -> JsonStringPrefix {
        if self.remaining > 0
            && self.bytes.len() > read + 1
            && self.bytes.len() < self.bytes.capacity()
        {
            // A closing quote proves UTF-8 and escapes are complete. EOF cannot.
            self.bytes.push(b'"');
            let closed = serde_json::from_slice::<CheckedValue>(&self.bytes[read..]).is_ok();
            self.bytes.pop();
            if closed {
                self.bytes[write] = b'"';
                self.bytes.truncate(write + 1);
                return JsonStringPrefix::Raw;
            }
        }
        self.bytes.copy_within(read.., write);
        self.bytes.truncate(write + self.bytes.len() - read);
        state
    }

    fn allows_bytes(
        &mut self,
        bytes: &[u8],
        piece: JsonPiece,
        string_state: JsonStringPrefix,
    ) -> bool {
        if bytes.is_empty() {
            return false;
        }
        match string_state {
            JsonStringPrefix::Outside if !piece.outside => return false,
            // Serde checks raw UTF-8 at the closing quote.
            JsonStringPrefix::Raw if piece.raw => return true,
            _ => {}
        }
        let before = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        let valid = valid_object_prefix(&self.bytes);
        self.bytes.truncate(before);
        valid
    }

    fn is_complete(&self) -> bool {
        self.bytes
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace())
            == Some(b'{')
            && serde_json::from_slice::<CheckedValue>(&self.bytes).is_ok()
    }
}

// Skipping a malformed piece would hide a tokenizer error.
fn can_skip_losing_tokens(temperature: Temperature, tokenizer: &Tokenizer, width: usize) -> bool {
    matches!(temperature, Temperature::Greedy)
        && width == tokenizer.len()
        && tokenizer.valid_byte_pieces()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonStringPrefix {
    Outside,
    Raw,
    Other,
}

// The opening quote is consumed. A partial Unicode escape can contain
// punctuation until serde_json has four bytes to check.
fn quoted_len(bytes: &[u8]) -> Result<usize, JsonStringPrefix> {
    let mut incomplete = JsonStringPrefix::Raw;
    let mut iter = bytes.iter();
    while let Some(byte) = iter.next() {
        match byte {
            b'"' => return Ok(bytes.len() - iter.len()),
            b'\\' => match iter.next() {
                None => return Err(JsonStringPrefix::Other),
                Some(b'u') => {
                    incomplete = JsonStringPrefix::Other;
                    iter.nth(3);
                }
                _ => {}
            },
            _ => {}
        }
    }
    Err(incomplete)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct JsonPiece {
    raw: bool,
    outside: bool,
}

impl JsonPiece {
    pub(crate) fn new(bytes: &[u8]) -> Self {
        Self {
            raw: bytes
                .iter()
                .all(|b| !b.is_ascii_control() && !matches!(*b, b'"' | b'\\')),
            outside: outside_candidate_may_start(bytes),
        }
    }
}

fn outside_candidate_may_start(bytes: &[u8]) -> bool {
    let bytes = bytes.trim_ascii_start();
    let Some(&first) = bytes.first() else {
        return true;
    };
    // A leading word can straddle token boundaries in a literal or exponent.
    if first.is_ascii_alphabetic() {
        let letters = bytes.iter().take_while(|b| b.is_ascii_alphabetic()).count();
        return [b"true".as_slice(), b"false", b"null", b"E"]
            .iter()
            .any(|literal| {
                literal
                    .windows(letters)
                    .any(|word| word == &bytes[..letters])
            });
    }
    matches!(
        first,
        b'{' | b'}' | b'[' | b']' | b',' | b':' | b'"' | b'-' | b'+' | b'.' | b'0'..=b'9'
    )
}

fn valid_object_prefix(bytes: &[u8]) -> bool {
    let Some(first) = bytes
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
    else {
        return true;
    };
    if first != b'{' {
        return false;
    }
    match serde_json::from_slice::<CheckedValue>(bytes) {
        Ok(_) => true,
        Err(error) => error.is_eof(),
    }
}

// The visitor preserves serde_json validation without retaining a Value tree.
struct CheckedValue;

impl<'de> Deserialize<'de> for CheckedValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> Visitor<'de> for CheckedValue {
    type Value = Self;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_bool<E>(self, _: bool) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_str<E>(self, _: &str) -> Result<Self, E> {
        Ok(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self, A::Error> {
        while sequence.next_element::<Self>()?.is_some() {}
        Ok(self)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self, A::Error> {
        while map.next_key::<Self>()?.is_some() {
            map.next_value::<Self>()?;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leone_gguf::{MetadataArray, MetadataValue};
    use std::collections::BTreeMap;

    fn token_fixture() -> Tokenizer {
        fixture_with_last_token("<other>", 3)
    }

    fn fixture_with_last_token(last: &str, kind: i32) -> Tokenizer {
        fixture(
            ["{", "}", "<|im_end|>", "<|endoftext|>", last],
            vec![1, 1, 3, 3, kind],
        )
    }

    fn fixture<const N: usize>(pieces: [&str; N], kinds: Vec<i32>) -> Tokenizer {
        let metadata = BTreeMap::from([
            (
                "tokenizer.ggml.model".to_owned(),
                MetadataValue::String("gpt2".to_owned()),
            ),
            (
                "tokenizer.ggml.pre".to_owned(),
                MetadataValue::String("qwen35".to_owned()),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                MetadataValue::Array(MetadataArray::String(pieces.map(str::to_owned).to_vec())),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                MetadataValue::Array(MetadataArray::Int32(kinds)),
            ),
            (
                "tokenizer.ggml.merges".to_owned(),
                MetadataValue::Array(MetadataArray::String(Vec::new())),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_owned(),
                MetadataValue::Uint32(2),
            ),
        ]);
        Tokenizer::from_metadata(&metadata).expect("constraint tokenizer")
    }

    #[test]
    fn object_prefixes_remain_admissible() {
        for prefix in [
            b"".as_slice(),
            b"  ",
            b"{",
            br#"{"key""#,
            br#"{"key":[1,true,null,{"nested":"value"}]}"#,
            br#"{"unicode":"\u20ac"}"#,
        ] {
            assert!(valid_object_prefix(prefix), "{prefix:?}");
        }
    }

    #[test]
    fn non_objects_and_broken_syntax_are_rejected() {
        for prefix in [
            b"[".as_slice(),
            b"true",
            br#"{"key":]"#,
            br#"{"key":01"#,
            br#"{"key":"\x""#,
        ] {
            assert!(!valid_object_prefix(prefix), "{prefix:?}");
        }
    }

    #[test]
    fn completion_requires_one_object() {
        let mut constraint = JsonObjectConstraint::new();
        assert!(!constraint.is_complete());
        constraint.bytes.extend_from_slice(br#"{"ok":true}"#);
        assert!(constraint.is_complete());
        constraint.bytes.push(b'x');
        assert!(!constraint.is_complete());
    }

    #[test]
    fn both_stop_tokens_require_complete_json() {
        let tokenizer = token_fixture();
        let stops = StopTokenSet::Pair([2, 3]);
        let mut constraint = JsonObjectConstraint::new();
        let mut logits = vec![0.0; tokenizer.len()];
        constraint
            .mask(&mut logits, &tokenizer, stops, Temperature::Scaled(1.0))
            .unwrap();
        assert!(logits[2].is_infinite() && logits[2].is_sign_negative());
        assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
        assert!(matches!(
            constraint.accept(3, &tokenizer, stops),
            Err(ConstraintError::InvalidTransition)
        ));

        constraint.accept(0, &tokenizer, stops).unwrap();
        constraint.accept(1, &tokenizer, stops).unwrap();
        logits.fill(0.0);
        constraint
            .mask(&mut logits, &tokenizer, stops, Temperature::Scaled(1.0))
            .unwrap();
        assert_eq!(logits[2], 0.0);
        assert_eq!(logits[3], 0.0);
        assert!(logits[4].is_infinite() && logits[4].is_sign_negative());
        constraint.accept(2, &tokenizer, stops).unwrap();
        constraint.accept(3, &tokenizer, stops).unwrap();
        assert!(matches!(
            constraint.accept(4, &tokenizer, stops),
            Err(ConstraintError::InvalidTransition)
        ));
    }

    #[test]
    fn dense_single_stop_does_not_admit_other_control_tokens() {
        let tokenizer = token_fixture();
        let stops = StopTokenSet::Single(2);
        let mut constraint = JsonObjectConstraint::new();
        constraint.accept(0, &tokenizer, stops).unwrap();
        constraint.accept(1, &tokenizer, stops).unwrap();
        let mut logits = vec![0.0; tokenizer.len()];
        constraint
            .mask(&mut logits, &tokenizer, stops, Temperature::Scaled(1.0))
            .unwrap();
        assert_eq!(logits[2], 0.0);
        assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
        assert!(matches!(
            constraint.accept(3, &tokenizer, stops),
            Err(ConstraintError::InvalidTransition)
        ));
    }
    #[test]
    fn greedy_json_matches_full_mask_on_ties_nonfinite_logits_and_stops() {
        let tokenizer = token_fixture();
        let stops = StopTokenSet::Pair([2, 3]);
        let values = [f32::NEG_INFINITY, -1.0, 0.0, f32::INFINITY, f32::NAN];
        let mut constraint = JsonObjectConstraint::new();
        for prefix in ["", "{", "{}", r#"{"k":""#] {
            constraint.bytes = prefix.as_bytes().to_vec();
            for mut n in 0..values.len().pow(5) {
                let row: [f32; 5] = std::array::from_fn(|_| {
                    let value = values[n % values.len()];
                    n /= values.len();
                    value
                });
                let mut select = |temperature| {
                    let mut masked = row;
                    match constraint.mask(&mut masked, &tokenizer, stops, temperature) {
                        Ok(()) => Some(crate::argmax(&masked).unwrap()),
                        Err(ConstraintError::NoValidToken) => None,
                        Err(error) => panic!("{error}"),
                    }
                };
                assert_eq!(
                    select(Temperature::Greedy),
                    select(Temperature::Scaled(1.0)),
                    "{prefix:?} {row:?}"
                );
            }
        }
    }

    #[test]
    fn invalid_byte_piece_keeps_only_the_decodable_prefix() {
        let tokenizer = fixture_with_last_token("abc🦁tail", 1);
        let mut output = vec![0; 4];
        assert!(matches!(
            tokenizer.token_bytes_into(4, &mut output),
            Err(TokenizerError::InvalidBytePiece { id: 4 })
        ));
        assert_eq!(output, b"abc");
        assert!(matches!(
            tokenizer.token_bytes_into(5, &mut output),
            Err(TokenizerError::TokenOutOfRange { .. })
        ));
        assert_eq!(output, b"abc");
    }

    #[test]
    fn greedy_json_reports_malformed_pieces_below_the_winning_logit() {
        let tokenizer = fixture_with_last_token("🦁", 1);
        let mut constraint = JsonObjectConstraint::new();
        let mut row = [1.0, 0.0, 0.0, 0.0, 0.0];
        assert!(matches!(
            constraint.mask(
                &mut row,
                &tokenizer,
                StopTokenSet::Pair([2, 3]),
                Temperature::Greedy
            ),
            Err(ConstraintError::Tokenizer(
                TokenizerError::InvalidBytePiece { id: 4 }
            ))
        ));
    }

    fn value_prefix(bytes: &[u8]) -> bool {
        let Some(first) = bytes
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace())
        else {
            return true;
        };
        if first != b'{' {
            return false;
        }
        match serde_json::from_slice::<serde_json::Value>(bytes) {
            Ok(serde_json::Value::Object(_)) => true,
            Ok(_) => false,
            Err(error) => error.is_eof(),
        }
    }

    #[test]
    fn non_materializing_parser_matches_value_prefix_validation() {
        let cases = [
            r#" {"text":"a\u20ac\uD834\uDD1E","array":[null,true,-1,2.5e-3],"nested":{"x":1}} "#,
            r#"{"float":1e400}"#,
            r#"{"float":-1e-400}"#,
            r#"{"integer":184467440737095516160}"#,
            r#"{"key":0,"key":[1,2,3],"unicode":"é"}"#,
            r#"{"broken":"\uD800x"}"#,
            r#"{"broken":[01]}"#,
        ];
        for case in cases {
            for end in 0..=case.len() {
                let prefix = &case.as_bytes()[..end];
                assert_eq!(
                    valid_object_prefix(prefix),
                    value_prefix(prefix),
                    "{prefix:?}"
                );
            }
        }
        for bytes in [b"{\"x\":\"\xff\"}".as_slice(), b"{\"\xfe\":0}"] {
            assert_eq!(valid_object_prefix(bytes), value_prefix(bytes));
        }
        for depth in [126, 127, 128, 129] {
            let bytes = format!("{{\"a\":{}0{}}}", "[".repeat(depth), "]".repeat(depth));
            assert_eq!(
                valid_object_prefix(bytes.as_bytes()),
                value_prefix(bytes.as_bytes())
            );
        }
    }

    #[test]
    fn replay_checks_overflow_before_an_exponent_can_hide_it() {
        let zeros = "0".repeat(309);
        let tokenizer = fixture([r#"{"n":1"#, &zeros, "<eos>", "e-309}"], vec![1, 1, 3, 1]);
        let ids = [0, 1, 3];
        let bytes = tokenizer.decode_bytes(&ids).unwrap();
        assert!(serde_json::from_slice::<serde_json::Value>(&bytes).is_ok());
        let mut state = JsonObjectConstraint::with_capacity(bytes.len()).unwrap();
        assert!(matches!(
            state.replay(&ids, &tokenizer, StopTokenSet::Single(2)),
            Err(ConstraintError::InvalidTransition)
        ));
    }

    #[test]
    fn replay_preserves_masks_and_byte_charges_across_split_strings() {
        let tokenizer = fixture(
            [r#"{"a":[1,2,{"b":"Ã"#, "©", "<eos>", r#"\u20"#, r#"ac"}]}"#],
            vec![1, 1, 3, 1, 1],
        );
        let stops = StopTokenSet::Single(2);
        let ids = [0, 1, 3, 4, 2];
        let capacity = tokenizer.decode_bytes(&ids[..4]).unwrap().len();
        for end in 0..=ids.len() {
            let mut full = JsonObjectConstraint::with_capacity(capacity).unwrap();
            for &token in &ids[..end] {
                full.accept(token, &tokenizer, stops).unwrap();
            }
            let mut replay = JsonObjectConstraint::with_capacity(capacity).unwrap();
            replay.replay(&ids[..end], &tokenizer, stops).unwrap();
            assert_eq!(full.remaining, replay.remaining);
            let mask = |mut state: JsonObjectConstraint| {
                let mut row = [0.0; 5];
                state
                    .mask(&mut row, &tokenizer, stops, Temperature::Scaled(0.8))
                    .unwrap();
                row
            };
            assert_eq!(mask(full), mask(replay));
        }
    }

    fn check_candidate(prefix: &[u8], candidate: &[u8]) {
        let mut constraint =
            JsonObjectConstraint::with_capacity(prefix.len() + candidate.len()).unwrap();
        constraint.bytes.extend_from_slice(prefix);
        let string = constraint.compact();
        let allowed = constraint.allows_bytes(candidate, JsonPiece::new(candidate), string);
        let full = [prefix, candidate].concat();
        assert_eq!(allowed, value_prefix(&full), "{prefix:?} + {candidate:?}");
    }

    #[test]
    fn candidate_mask_matches_value_parser_at_every_byte_boundary() {
        for source in [
            r#"{"a":[1,2,{"x":3,"y":true}],"a":[-1.5e3,[],null],"":0}"#,
            r#"{"ü":{"a":{"b":0,"b":["c,]",",",1,{"c":1,"d":2}]}}}"#,
            r#"{"a":"\"},\\","b":"\uD834\uDD1E,\u0022","c":1e400}"#,
            r#"{"a":1,"b":0,"c":false,"d":"text","e":"한글"} "#,
            r#"{"a":1,"b":[1,2,]}"#,
            r#"{"a":true,"b":"\uD800x"}"#,
            r#"{"a":"\u"}"#,
            r#"{"a":"\u",""#,
            r#" {"key":"value","array":[null,true,false,123,-1,2.5e-3,{"nested":"é"}]} "#,
            r#"{"key":"line\nplain\"and\\more\u20ac\uD834\uDD1E"}"#,
            r#"{"key":{"nested":false}}"#,
            r#"{"key":[null,{"nested":"value"}]}"#,
            r#"{"key":true}"#,
            r#"{"key":123}"#,
            r#"{"key":"value"}"#,
        ] {
            for end in 0..=source.len() {
                let prefix = &source.as_bytes()[..end];
                if !value_prefix(prefix) {
                    continue;
                }
                let mut state = JsonObjectConstraint::with_capacity(prefix.len() + 2).unwrap();
                state.bytes.extend_from_slice(prefix);
                let string = state.compact();
                assert_eq!(
                    state.is_complete(),
                    serde_json::from_slice::<serde_json::Value>(prefix).is_ok(),
                    "{prefix:?}"
                );
                for byte in 0..=u8::MAX {
                    for bytes in [[byte].as_slice(), &[b' ', byte]] {
                        let full = [prefix, bytes].concat();
                        assert_eq!(
                            state.allows_bytes(bytes, JsonPiece::new(bytes), string),
                            value_prefix(&full),
                            "{full:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compact_strings_preserve_escape_boundaries_and_charge_original_bytes() {
        let piece = r#"{"longkey":"\u20ac\uD834\uDD1Etext"#;
        let tokenizer = fixture_with_last_token(piece, 1);
        let stops = StopTokenSet::Single(2);
        let mut state = JsonObjectConstraint::with_capacity(piece.len() + 1).unwrap();
        state.accept(4, &tokenizer, stops).unwrap();
        assert_eq!(state.compact(), JsonStringPrefix::Raw);
        assert_eq!(state.bytes, br#"{"":""#);
        assert!(matches!(
            state.accept(4, &tokenizer, stops),
            Err(ConstraintError::Capacity)
        ));
        let mut full = JsonObjectConstraint::with_capacity(piece.len()).unwrap();
        full.accept(4, &tokenizer, stops).unwrap();
        let capacity = full.bytes.capacity();
        full.compact();
        assert_eq!(full.bytes.capacity(), capacity);
        assert_eq!(full.remaining, 0);
    }

    #[test]
    fn string_candidates_match_value_parser_across_escapes_and_partial_utf8() {
        let alphabet = [b'a', b'0', b'"', b'\\', b'\n', 0xff];
        for prefix in [
            br#"{"key":"plain"#.as_slice(),
            br#"{"key":"line\nplain"#,
            b"{\"key\":\"\xff",
            b"{\"key\":\"\xe2\x82",
            br#"{"key":"plain\"#,
            br#"{"key":"\u20ac"#,
            br#"{"key":"\uD834"#,
            br#"{"key":"\uD834\uD"#,
            br#"{"key":"\u","#,
            br#"{"key":"plain""#,
        ] {
            for a in alphabet {
                check_candidate(prefix, &[a]);
                for b in alphabet {
                    check_candidate(prefix, &[a, b]);
                    for c in alphabet {
                        check_candidate(prefix, &[a, b, c]);
                    }
                }
            }
        }
        check_candidate(b"{\"key\":\"\xe2\x82", b"\xac\",\"key\":2}");
        check_candidate(br#"{"key":"\uD834"#, br#"\uDD1E","key":2}"#);
    }

    #[test]
    fn partial_literal_and_exponent_candidates_match_the_parser() {
        for literal in ["true", "false", "null", "1e-3", "1E+7"] {
            let source = format!(r#"{{"field":[{literal},null]}}"#);
            for start in 0..source.len() {
                let (prefix, rest) = source.as_bytes().split_at(start);
                for end in 1..=rest.len() {
                    check_candidate(prefix, &rest[..end]);
                }
                for pair in [b"aa", b"ue", b"nu", b"ee", b"Ef", b"nE"] {
                    check_candidate(prefix, pair);
                }
            }
        }
    }

    #[test]
    fn repeated_compaction_preserves_nesting_limit_and_logical_prefix() {
        for depth in [1, 2, 125, 126, 127] {
            let source = format!(
                r#"{{"a":{}1,2,{{"😀":true,"b":"}},\u20ac\uD834\uDD1E"}}{}}}"#,
                "[".repeat(depth),
                "]".repeat(depth)
            );
            let mut state = JsonObjectConstraint::new();
            for (i, byte) in source.bytes().enumerate() {
                let string = state.compact();
                let allowed = state.allows_bytes(&[byte], JsonPiece::new(&[byte]), string);
                assert_eq!(
                    allowed,
                    value_prefix(&source.as_bytes()[..=i]),
                    "{depth} {i}"
                );
                if !allowed {
                    break;
                }
                state.bytes.push(byte);
            }
            state.compact();
            assert_eq!(
                state.is_complete(),
                serde_json::from_str::<serde_json::Value>(&source).is_ok()
            );
        }
    }

    #[test]
    fn closing_a_container_keeps_the_original_byte_budget() {
        let piece = r#"{"many":[1,2,3,4],"#;
        let tokenizer = fixture_with_last_token(piece, 1);
        let stops = StopTokenSet::Single(2);
        let mut state = JsonObjectConstraint::with_capacity(piece.len()).unwrap();
        state.accept(4, &tokenizer, stops).unwrap();
        state.compact();
        assert!(state.bytes.len() < piece.len());
        assert!(matches!(
            state.accept(0, &tokenizer, stops),
            Err(ConstraintError::Capacity)
        ));
    }
}
