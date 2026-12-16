pub(crate) const LANES: usize = 8;
const OFFSET_BITS: u64 = 0x4338_0000_0000_0000;
const OFFSET: f64 = f64::from_bits(OFFSET_BITS);
const FAST_LOW: f64 = -700.0;
const FAST_HIGH: f64 = -f64::EPSILON;

#[derive(Clone, Copy)]
struct ReducedBatch {
    t: [f64; LANES],
    ie: [i64; LANES],
    th: [f64; LANES],
    tl: [f64; LANES],
}

#[inline]
fn fast_range(x: f64) -> bool {
    (FAST_LOW..=FAST_HIGH).contains(&x)
}

/// Evaluates a batch of exponentials with the scalar rounding contract.
#[inline]
pub(crate) fn exp_batch(values: [f64; LANES]) -> [f64; LANES] {
    if values.iter().copied().all(fast_range) {
        return fast_batch(values);
    }
    values.map(super::cr_exp)
}

#[inline]
fn reduce_batch(values: [f64; LANES]) -> ReducedBatch {
    let mut rounded = [0.0; LANES];
    for index in 0..LANES {
        rounded[index] = values[index] * super::SCALE + OFFSET;
    }

    let mut t = [0.0; LANES];
    for index in 0..LANES {
        t[index] = rounded[index] - OFFSET;
    }

    let mut ie = [0_i64; LANES];
    let mut th = [0.0; LANES];
    let mut tl = [0.0; LANES];
    for index in 0..LANES {
        let jt = rounded[index].to_bits().wrapping_sub(OFFSET_BITS) as i64;
        ie[index] = jt >> 12;
        [th[index], tl[index]] = super::REDUCTION_TABLE[(jt & 0xfff) as usize];
    }
    ReducedBatch { t, ie, th, tl }
}

#[inline]
fn fast_batch(values: [f64; LANES]) -> [f64; LANES] {
    let reduced = reduce_batch(values);
    let (lower, upper) = vector_batch(values, reduced.t, reduced.th, reduced.tl);

    let mut result = [0.0; LANES];
    for index in 0..LANES {
        result[index] = if lower[index] == upper[index] {
            super::scale_exponent(lower[index], reduced.ie[index])
        } else {
            super::exp_accurate(values[index])
        };
    }
    result
}

// The helper keeps vectorizable passes together and leaves table access scalar.
#[inline(never)]
fn vector_batch(
    values: [f64; LANES],
    t: [f64; LANES],
    th: [f64; LANES],
    tl: [f64; LANES],
) -> ([f64; LANES], [f64; LANES]) {
    let mut dx = [0.0; LANES];
    for index in 0..LANES {
        dx[index] = (values[index] - super::L2H * t[index]) + super::L2L * t[index];
    }

    let mut fl = [0.0; LANES];
    for index in 0..LANES {
        let dx2 = dx[index] * dx[index];
        let p = (1.0 + dx[index] * 0.5) + dx2 * (super::POLY2 + dx[index] * super::POLY3);
        let tx = th[index] * dx[index];
        fl[index] = tl[index] + tx * p;
    }
    // The fast range excludes subnormal results, so exponent scaling is exact.
    let mut lower = [0.0; LANES];
    let mut upper = [0.0; LANES];
    for index in 0..LANES {
        lower[index] = th[index] + (fl[index] - super::FAST_ERROR);
        upper[index] = th[index] + (fl[index] + super::FAST_ERROR);
    }
    (lower, upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_matches_scalar(values: [f64; 4]) {
        let values = std::array::from_fn::<_, LANES, _>(|index| values[index % 4]);
        let expected = values.map(super::super::cr_exp);
        let actual = exp_batch(values);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
    }

    fn next_state(state: &mut u64) -> u64 {
        *state ^= *state << 7;
        *state ^= *state >> 9;
        *state ^= *state << 8;
        *state
    }

    fn fast_value(state: &mut u64) -> f64 {
        let unit = (next_state(state) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        FAST_HIGH - unit * (FAST_HIGH - FAST_LOW)
    }

    #[test]
    fn random_fast_range_matches_scalar() {
        let mut state = 0x6261_7463_685f_6578;
        for _ in 0..1024 {
            assert_matches_scalar([
                fast_value(&mut state),
                fast_value(&mut state),
                fast_value(&mut state),
                fast_value(&mut state),
            ]);
        }
    }

    #[test]
    fn table_boundaries_match_scalar() {
        for index in 0..4096_i64 {
            let x = -(4096 + index) as f64 / super::super::SCALE;
            assert_matches_scalar([x.next_down(), x, x.next_up(), x.next_up().next_up()]);
        }
    }

    #[test]
    fn fast_range_endpoints_match_scalar() {
        assert_matches_scalar([
            FAST_LOW,
            FAST_LOW.next_up(),
            FAST_HIGH.next_down(),
            FAST_HIGH,
        ]);
    }

    #[test]
    fn hard_rounding_cases_match_scalar() {
        for [value, _, _] in super::super::DB {
            assert_matches_scalar([value.next_down(), value, value.next_up(), -1.0]);
        }
    }

    #[test]
    fn fallback_ranges_match_scalar() {
        let values = [
            [-0.0, 0.0, f64::NEG_INFINITY, f64::INFINITY],
            [
                f64::NAN,
                f64::from_bits(0x7ff0_0000_0000_0001),
                FAST_LOW.next_down(),
                FAST_HIGH.next_up(),
            ],
            [
                f64::from_bits(0xc087_4910_d52d_3052),
                f64::from_bits(0xc086_232b_dd7a_bcd2),
                f64::MIN,
                f64::MAX,
            ],
            [FAST_LOW, FAST_HIGH, -1.0, 0.0],
        ];
        for values in values {
            assert_matches_scalar(values);
        }
    }

    #[test]
    fn random_fallback_matches_scalar() {
        let mut state = 0x6661_6c6c_6261_636b;
        for _ in 0..1024 {
            assert_matches_scalar([f64::from_bits(next_state(&mut state)), -0.0, 0.0, f64::NAN]);
        }
    }
}
