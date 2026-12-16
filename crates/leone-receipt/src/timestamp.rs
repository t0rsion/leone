use jiff::Timestamp;
use serde::{Deserialize, Deserializer, Serializer};

pub(crate) fn serialize<S>(timestamp: &Timestamp, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    // Signed receipts use whole groups of three digits, including trailing zeros.
    let precision = match timestamp.subsec_nanosecond() {
        0 => 0,
        ns if ns % 1_000_000 == 0 => 3,
        ns if ns % 1_000 == 0 => 6,
        _ => 9,
    };
    serializer.collect_str(&format_args!("{timestamp:.precision$}"))
}

pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Timestamp, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    // Jiff maps leap seconds to :59. A signed timestamp must name one instant.
    if !matches!(
        value.as_bytes().get(10..19),
        Some([b'T' | b't' | b' ', _, _, b':', _, _, b':', b'0'..=b'5', _])
    ) {
        return Err(serde::de::Error::custom(
            "expected a timestamp with seconds from 00 to 59",
        ));
    }
    value.parse().map_err(serde::de::Error::custom)
}
