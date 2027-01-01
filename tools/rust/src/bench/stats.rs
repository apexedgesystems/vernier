//! Basic statistics: median, percentiles, and Mann-Whitney U test.
//!
//! Hand-rolled to avoid pulling in a stats crate for 3 functions.
//! All functions operate on `&[f64]` slices and allocate only for sorting.

/* ----------------------------- Descriptive Stats ----------------------------- */

/// Compute the median of a slice. Returns 0.0 for empty input.
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}

/// Compute the p-th percentile (0..100) using linear interpolation.
/// Returns 0.0 for empty input.
pub fn percentile(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = (pct / 100.0) * (n as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/* ----------------------------- Mann-Whitney U ----------------------------- */

/// Two-tailed Mann-Whitney U test of two samples of observations. Returns an
/// approximate p-value.
///
/// Uses the normal approximation with continuity correction, meant for 8 or
/// more observations a side; its variance is not corrected for ties. Equal
/// observations tie, and no others do, so a change of unit that keeps them
/// apart leaves the p-value as it is.
///
/// An empty sample gives 1. With both samples nonempty, a value that is not
/// finite gives NaN. For finite values the result is 1 where U lies within 0.5,
/// the continuity correction, of its mean, as it does for two equal samples.
///
/// A results CSV holds a summary of each test's observations and not the
/// observations, so `bench compare` does not use this test.
pub fn mann_whitney_u(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 1.0;
    }
    if a.iter().chain(b).any(|v| !v.is_finite()) {
        return f64::NAN;
    }

    // Both samples in one order, each value with whether it is one of a's.
    let mut combined: Vec<(f64, bool)> = a.iter().map(|&v| (v, true)).collect();
    combined.extend(b.iter().map(|&v| (v, false)));
    combined.sort_by(|x, y| x.0.total_cmp(&y.0));

    // Sum the 1-based ranks of a's values; tied values share their average.
    let mut rank_sum_a = 0.0;
    let mut i = 0;
    while i < combined.len() {
        let mut j = i;
        while j < combined.len() && combined[j].0 == combined[i].0 {
            j += 1;
        }
        let of_a = combined[i..j].iter().filter(|(_, is_a)| *is_a).count();
        rank_sum_a += of_a as f64 * (i + j + 1) as f64 / 2.0;
        i = j;
    }

    // How far U lies from its mean, less the continuity correction.
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let u = rank_sum_a - na * (na + 1.0) / 2.0;
    let distance = (u - na * nb / 2.0).abs() - 0.5;
    if distance <= 0.0 {
        return 1.0;
    }
    two_tailed_p(distance / (na * nb * (na + nb + 1.0) / 12.0).sqrt())
}

/// Two-tailed p-value of a z-score above 0, within 1.5e-7, by the Abramowitz &
/// Stegun rational approximation (formula 26.2.17).
fn two_tailed_p(z: f64) -> f64 {
    if z > 8.0 {
        return 0.0; // Effectively zero
    }

    const B1: f64 = 0.319381530;
    const B2: f64 = -0.356563782;
    const B3: f64 = 1.781477937;
    const B4: f64 = -1.821255978;
    const B5: f64 = 1.330274429;
    const P: f64 = 0.2316419;

    let t = 1.0 / (1.0 + P * z);
    let pdf = (-z * z / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let cdf = 1.0 - pdf * t * (B1 + t * (B2 + t * (B3 + t * (B4 + t * B5))));
    let one_tail = 1.0 - cdf;

    (2.0 * one_tail).min(1.0)
}

/* ----------------------------- Tests ----------------------------- */

#[cfg(test)]
mod tests {
    use super::*;

    /// @test Median of odd-length array.
    #[test]
    fn median_odd() {
        assert!((median(&[3.0, 1.0, 2.0]) - 2.0).abs() < 1e-10);
    }

    /// @test Median of even-length array.
    #[test]
    fn median_even() {
        assert!((median(&[4.0, 1.0, 3.0, 2.0]) - 2.5).abs() < 1e-10);
    }

    /// @test Median of single element.
    #[test]
    fn median_single() {
        assert!((median(&[42.0]) - 42.0).abs() < 1e-10);
    }

    /// @test Median of empty slice returns 0.
    #[test]
    fn median_empty() {
        assert!((median(&[]) - 0.0).abs() < 1e-10);
    }

    /// @test 50th percentile equals median.
    #[test]
    fn percentile_50_is_median() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile(&data, 50.0) - median(&data)).abs() < 1e-10);
    }

    /// @test 0th percentile is minimum.
    #[test]
    fn percentile_0_is_min() {
        let data = [5.0, 3.0, 1.0, 4.0, 2.0];
        assert!((percentile(&data, 0.0) - 1.0).abs() < 1e-10);
    }

    /// @test 100th percentile is maximum.
    #[test]
    fn percentile_100_is_max() {
        let data = [5.0, 3.0, 1.0, 4.0, 2.0];
        assert!((percentile(&data, 100.0) - 5.0).abs() < 1e-10);
    }

    /// @test Samples apart, overlapping and tied get the normal
    /// approximation's p-value (worked out with erfc), whichever comes first.
    #[test]
    fn mann_whitney_is_the_normal_approximation() {
        let low = [10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8];
        let apart = [12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 12.7, 12.8];
        let over = [10.1, 10.9, 10.3, 11.4, 10.5, 11.6, 10.7, 10.8];
        let lapping = [10.2, 11.2, 12.3, 11.1, 12.5, 11.3, 12.7, 11.0];
        let ones = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0];
        let twos = [2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        for (a, b, expected) in [
            (low, apart, 0.000939),
            (over, lapping, 0.083123),
            (ones, twos, 0.103562),
        ] {
            let p = mann_whitney_u(&a, &b);
            assert!((p - expected).abs() < 1e-6, "{p}, expected {expected}");
            assert_eq!(mann_whitney_u(&b, &a), p);
        }
    }

    /// @test Equal observations tie, and only those, in any unit: 1 to 8 against
    /// 9 to 16, and against 8 to 15 with its one tie, give the p-value worked out
    /// with erfc, and give it again when every value is multiplied by 2^-57.
    #[test]
    fn mann_whitney_ties_equal_observations_alone() {
        for unit in [1.0, 2f64.powi(-57)] {
            let eight =
                |first| -> Vec<f64> { (first..first + 8).map(|v| f64::from(v) * unit).collect() };
            for (first, expected) in [(9, 0.000939), (8, 0.001131)] {
                let p = mann_whitney_u(&eight(1), &eight(first));
                assert!((p - expected).abs() < 1e-6, "{first}, {unit:e}: {p}");
            }
        }
    }

    /// @test Two equal samples, of one value or of several, and an empty one
    /// beside any other give 1.
    #[test]
    fn mann_whitney_of_equal_or_empty_samples_is_one() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_eq!(mann_whitney_u(&a, &a), 1.0);
        assert_eq!(mann_whitney_u(&[7.0; 8], &[7.0; 8]), 1.0);
        assert_eq!(mann_whitney_u(&[], &a), 1.0);
        assert_eq!(mann_whitney_u(&[f64::NAN], &[]), 1.0);
    }

    /// @test A value that is not finite, in either of two samples that hold
    /// values, gives NaN.
    #[test]
    fn mann_whitney_of_a_value_not_finite_is_nan() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(mann_whitney_u(&[1.0, value], &[1.0, 2.0]).is_nan());
            assert!(mann_whitney_u(&[1.0, 2.0], &[1.0, value]).is_nan());
        }
    }
}
