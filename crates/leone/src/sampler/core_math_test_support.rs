use rug::Float;

pub(super) fn parse_hex(input: &str) -> f64 {
    if input.ends_with("snan") {
        let sign = u64::from(input.starts_with('-')) << 63;
        return f64::from_bits(sign | 0x7ff0_0000_0000_0001);
    }
    if !input.contains("0x") {
        return input.parse().unwrap();
    }
    let (mantissa, exponent) = input.split_once('p').unwrap_or((input, "0"));
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa
        .trim_start_matches(['-', '+'])
        .strip_prefix("0x")
        .unwrap();
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let integer = u64::from_str_radix(&digits, 16).unwrap();
    let exponent = exponent.parse::<i32>().unwrap() - 4 * fraction.len() as i32;
    let value = Float::with_val(53, integer) << exponent;
    let value = value.to_f64();
    if negative {
        -value
    } else {
        value
    }
}

#[test]
fn upstream_hex_syntax() {
    for (input, expected) in [
        ("0x1", 1.0_f64),
        ("+0x1p-1074", f64::from_bits(1)),
        ("-0x.fffffffffffffp-1022", -f64::MIN_POSITIVE.next_down()),
        ("-0x0p+0", -0.0),
    ] {
        assert_eq!(parse_hex(input).to_bits(), expected.to_bits());
    }
}

pub(super) fn decode_subset(fixture: &str) -> Vec<f64> {
    assert!(fixture.len() < 1_000_000, "subset must stay below 1 MB");
    let mut bits = 0_i128;
    fixture
        .lines()
        .map(|line| line.split('#').next().unwrap().trim())
        .filter(|line| !line.is_empty())
        .map(|line| {
            bits += i128::from_str_radix(line, 36).expect("subset delta must be signed base 36");
            f64::from_bits(u64::try_from(bits).expect("subset bit pattern must fit in u64"))
        })
        .collect()
}

#[test]
fn subset_deltas_preserve_order_and_skip_comments() {
    let values = decode_subset("# header\n1 # smallest subnormal\n\n2\n-1\n0\n");
    let bits: Vec<_> = values.into_iter().map(f64::to_bits).collect();
    assert_eq!(bits, [1, 3, 2, 2]);
}

pub(super) fn assert_result(x: f64, actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan());
        assert_ne!(actual.to_bits() & (1 << 51), 0);
        return;
    }
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "x={x:?}, bits={:016x}",
        x.to_bits()
    );
}
