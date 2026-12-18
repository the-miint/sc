//! Best-split search over a CSC [`FeatureMatrix`] with implicit zeros.
//!
//! This is the crux of the grow path (design §10, `_splitter.pyx`). For a node's
//! sorted sample list and a candidate feature it gathers the feature values with
//! a merge-join against the column's stored entries — every node sample not
//! stored in the column reads `0.0`, exactly like an implicit zero. Because
//! stored values may legitimately be `0.0` (a summed-to-zero explicit entry), we
//! never assume "stored ⇒ nonzero"; the zero block therefore lands wherever
//! `0.0` sorts, which is **mid-scan when negatives are present**.
//!
//! The grow path is the property tier: it is unit-tested for its invariants, not
//! matched byte-for-byte to sklearn (feature sampling and tie-breaks are our own
//! deterministic rules). Split selection maximizes the weighted impurity
//! decrease, breaking ties by lowest feature index then lowest threshold.

use crate::data::FeatureMatrix;

use super::criterion::{impurity_from_counts, variance};
use super::grow::Weights;
use super::params::Criterion;

/// Per-sample target access plus the node's precomputed totals, so the scan can
/// derive each child's impurity as `total − left` without a second pass.
pub(crate) enum Totals<'a> {
    /// Classification: `codes[sample]` is the class; `counts` are node totals.
    Class {
        codes: &'a [usize],
        counts: &'a [f64],
    },
    /// Regression: `y[sample]` is the target; `sum`/`sumsq` are node totals.
    Reg { y: &'a [f64], sum: f64, sumsq: f64 },
}

/// The winning split at a node.
pub(crate) struct BestSplit {
    pub feature: usize,
    pub threshold: f64,
    /// Fully-scaled weighted impurity decrease `(N_t/N)·(imp − …)`, ready to
    /// compare against `min_impurity_decrease`.
    pub weighted_decrease: f64,
}

/// Gather feature `feature`'s values for `samples` (sorted ascending, unique)
/// into a vector aligned to `samples`, casting each to f32. Unmatched samples
/// read `0.0`. `O(|samples| + nnz(column))` via a merge-join — no dense pass.
pub(crate) fn gather_column_f32(x: &FeatureMatrix, feature: usize, samples: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; samples.len()];
    let mut col = x.column(feature).peekable();
    for (i, &s) in samples.iter().enumerate() {
        // Column rows are strictly ascending and `samples` is too, so any row
        // below the current sample is below every later sample: consume it.
        while col.peek().is_some_and(|&(r, _)| r < s) {
            col.next();
        }
        if let Some(&(r, v)) = col.peek() {
            if r == s {
                // A matched entry is left in place, not consumed here: since
                // `samples` is strictly ascending, this row is < every later
                // sample, so the `< s` guard above discards it next iteration.
                out[i] = v as f32;
            }
        }
    }
    out
}

/// Find the best split for a node over the given `candidate_features`.
///
/// `w_node` is the node's total weight. Leaf sizes are checked by count against
/// `min_samples_leaf` and by weight against `min_weight_leaf`; impurities and
/// the decrease are weighted, scaled by the node's share of `weights.total`.
///
/// Each feature's values are scanned in ascending order, equal values as one
/// block, each block's samples in node order. Only the stored entries that are
/// nonzero as f32 are sorted: the rest of the node reads `0.0` and is one
/// block, scanned between the negative and the positive values.
///
/// Returns `None` if no feature yields a valid split (every candidate is
/// constant, or every partition violates the leaf-size / leaf-weight minimums).
/// The returned `weighted_decrease` is *not* yet checked against
/// `min_impurity_decrease` — the caller does that.
#[allow(clippy::too_many_arguments)]
pub(crate) fn best_split(
    x: &FeatureMatrix,
    samples: &[usize],
    totals: &Totals,
    weights: &Weights,
    w_node: f64,
    node_impurity: f64,
    criterion: Criterion,
    candidate_features: &[usize],
    min_samples_leaf: usize,
    min_weight_leaf: f64,
) -> Option<BestSplit> {
    let n_t = samples.len();
    assert!(u32::try_from(n_t).is_ok(), "a node of {n_t} samples");
    // Evaluate features in ascending index order so ties resolve to the lowest
    // feature index (then, within a feature, to the lowest threshold).
    let mut features = candidate_features.to_vec();
    features.sort_unstable();

    let mut best: Option<BestSplit> = None;
    let mut nonzero: Vec<(u32, f32)> = Vec::new();
    let mut last_zero: Option<(u32, f32)> = None;
    let mut keys: Vec<u64> = Vec::new();
    let mut acc = Accumulator::new(totals);
    for &f in &features {
        gather_nonzero(x, f, samples, &mut nonzero, &mut last_zero);
        if nonzero.is_empty() {
            continue; // all zero: constant
        }
        // value order, then node order: a stable sort by value
        keys.clear();
        keys.extend(
            nonzero
                .iter()
                .map(|&(i, v)| (u64::from(order_bits(v)) << 32) | u64::from(i)),
        );
        keys.sort_unstable();
        let n_negative = keys.partition_point(|&k| k >> 63 == 0);

        acc.reset();
        let mut scan = Scan {
            pushed: 0,
            prev: None,
        };
        let mut boundary = |acc: &mut Accumulator, pushed: usize, prev: f32, cur: f32| {
            // unweighted, w_left counts the samples exactly, as the count did
            let w_left = acc.left_weight();
            let w_right = w_node - w_left;
            if pushed >= min_samples_leaf
                && n_t - pushed >= min_samples_leaf
                && w_left >= min_weight_leaf
                && w_right >= min_weight_leaf
            {
                let imp_left = acc.left_impurity(w_left, criterion);
                let imp_right = acc.right_impurity(w_right, criterion);
                let decrease = (w_node / weights.total)
                    * (node_impurity
                        - (w_right / w_node) * imp_right
                        - (w_left / w_node) * imp_left);
                // Strict `>` keeps the earliest candidate on ties.
                if best.as_ref().is_none_or(|b| decrease > b.weighted_decrease) {
                    best = Some(BestSplit {
                        feature: f,
                        threshold: midpoint(prev, cur),
                        weighted_decrease: decrease,
                    });
                }
            }
        };
        let mut push = |acc: &mut Accumulator, i: usize| {
            let s = samples[i];
            acc.push(s, weights.of(s));
        };

        scan.blocks(&keys[..n_negative], &mut acc, &mut boundary, &mut push);
        if nonzero.len() < n_t {
            // The zero block. Its first value's sign never reaches a threshold
            // (the midpoint with a nonzero neighbour is the same for 0.0 and
            // -0.0), but its last one's can: midpoint falls back to it when
            // the next value is +inf.
            if let Some(prev) = scan.prev {
                boundary(&mut acc, scan.pushed, prev, 0.0);
            }
            let mut stored = nonzero.iter().map(|&(i, _)| i as usize).peekable();
            let mut last = 0;
            for i in 0..n_t {
                if stored.peek() == Some(&i) {
                    stored.next();
                } else {
                    push(&mut acc, i);
                    last = i;
                }
            }
            scan.pushed += n_t - nonzero.len();
            scan.prev = Some(match last_zero {
                Some((i, v)) if i as usize == last => v,
                _ => 0.0,
            });
        }
        scan.blocks(&keys[n_negative..], &mut acc, &mut boundary, &mut push);
    }
    best
}

/// Where a feature's ascending scan is: samples moved left, last block's value.
struct Scan {
    pushed: usize,
    prev: Option<f32>,
}

impl Scan {
    /// Scan sorted `keys` block by block: a candidate boundary before each
    /// block that follows another, then the block's samples moved left.
    fn blocks(
        &mut self,
        keys: &[u64],
        acc: &mut Accumulator,
        boundary: &mut impl FnMut(&mut Accumulator, usize, f32, f32),
        push: &mut impl FnMut(&mut Accumulator, usize),
    ) {
        let mut j = 0;
        while j < keys.len() {
            let bits = keys[j] >> 32;
            let cur = from_order_bits(bits as u32);
            if let Some(prev) = self.prev {
                boundary(acc, self.pushed, prev, cur);
            }
            while j < keys.len() && keys[j] >> 32 == bits {
                push(acc, (keys[j] & 0xffff_ffff) as usize);
                self.pushed += 1;
                j += 1;
            }
            self.prev = Some(cur);
        }
    }
}

/// `feature`'s stored entries among `samples` (sorted ascending, unique) that
/// are nonzero as f32, as (position in `samples`, value), ascending by
/// position, into `out`; the last stored entry that is zero as f32 (0.0 or
/// -0.0) into `last_zero`. A short node in a long column binary-searches the
/// column; otherwise the two are merged.
fn gather_nonzero(
    x: &FeatureMatrix,
    feature: usize,
    samples: &[usize],
    out: &mut Vec<(u32, f32)>,
    last_zero: &mut Option<(u32, f32)>,
) {
    out.clear();
    *last_zero = None;
    let (rows, values) = x.column_parts(feature);
    let mut keep = |i: usize, v: f64| {
        let v = v as f32;
        assert!(!v.is_nan(), "finite feature values");
        if v != 0.0 {
            out.push((i as u32, v));
        } else {
            *last_zero = Some((i as u32, v));
        }
    };
    let log_nnz = (usize::BITS - rows.len().leading_zeros()) as usize;
    if samples.len().saturating_mul(log_nnz) < rows.len() {
        let mut lo = 0;
        for (i, &s) in samples.iter().enumerate() {
            lo += rows[lo..].partition_point(|&r| r < s);
            if lo == rows.len() {
                break;
            }
            if rows[lo] == s {
                keep(i, values[lo]);
                lo += 1;
            }
        }
    } else {
        let mut k = 0;
        for (i, &s) in samples.iter().enumerate() {
            while k < rows.len() && rows[k] < s {
                k += 1;
            }
            if k == rows.len() {
                break;
            }
            if rows[k] == s {
                keep(i, values[k]);
                k += 1;
            }
        }
    }
}

/// A nonzero, non-NaN f32's bits, mapped so unsigned order is numeric order
/// (negatives below positives, as their top bit is then 0).
fn order_bits(v: f32) -> u32 {
    let b = v.to_bits();
    if b >> 31 == 1 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// The inverse of [`order_bits`].
fn from_order_bits(k: u32) -> f32 {
    f32::from_bits(if k >> 31 == 1 { k & 0x7fff_ffff } else { !k })
}

/// Threshold between two distinct sorted f32 values, computed as sklearn does
/// (`prev/2 + cur/2` in f64), clamped down to `prev` if rounding lands it on
/// `cur` or produces a non-finite value.
fn midpoint(prev: f32, cur: f32) -> f64 {
    let (prev, cur) = (prev as f64, cur as f64);
    let mid = prev / 2.0 + cur / 2.0;
    if mid == cur || !mid.is_finite() {
        prev
    } else {
        mid
    }
}

/// Incremental left-side accumulator; the right side is `total − left`.
enum Accumulator<'a> {
    Class {
        codes: &'a [usize],
        total: &'a [f64],
        left: Vec<f64>,
        /// Scratch for the right side's counts, `total − left`
        right: Vec<f64>,
        left_weight: f64,
    },
    Reg {
        y: &'a [f64],
        total_sum: f64,
        total_sumsq: f64,
        left_sum: f64,
        left_sumsq: f64,
        left_weight: f64,
    },
}

impl<'a> Accumulator<'a> {
    fn new(totals: &Totals<'a>) -> Self {
        match *totals {
            Totals::Class { codes, counts } => Accumulator::Class {
                codes,
                total: counts,
                left: vec![0.0; counts.len()],
                right: vec![0.0; counts.len()],
                left_weight: 0.0,
            },
            Totals::Reg { y, sum, sumsq } => Accumulator::Reg {
                y,
                total_sum: sum,
                total_sumsq: sumsq,
                left_sum: 0.0,
                left_sumsq: 0.0,
                left_weight: 0.0,
            },
        }
    }

    /// Every sample back on the right side.
    fn reset(&mut self) {
        match self {
            Accumulator::Class {
                left, left_weight, ..
            } => {
                left.fill(0.0);
                *left_weight = 0.0;
            }
            Accumulator::Reg {
                left_sum,
                left_sumsq,
                left_weight,
                ..
            } => {
                *left_sum = 0.0;
                *left_sumsq = 0.0;
                *left_weight = 0.0;
            }
        }
    }

    /// Move one sample of weight `w` from the right side to the left side.
    fn push(&mut self, sample: usize, w: f64) {
        match self {
            Accumulator::Class {
                codes,
                left,
                left_weight,
                ..
            } => {
                left[codes[sample]] += w;
                *left_weight += w;
            }
            Accumulator::Reg {
                y,
                left_sum,
                left_sumsq,
                left_weight,
                ..
            } => {
                // w * v is v exactly when w is 1, as in grow's node sums
                let wv = w * y[sample];
                *left_sum += wv;
                *left_sumsq += wv * y[sample];
                *left_weight += w;
            }
        }
    }

    fn left_weight(&self) -> f64 {
        match self {
            Accumulator::Class { left_weight, .. } | Accumulator::Reg { left_weight, .. } => {
                *left_weight
            }
        }
    }

    fn left_impurity(&self, n_left: f64, criterion: Criterion) -> f64 {
        match self {
            Accumulator::Class { left, .. } => impurity_from_counts(left, n_left, criterion),
            Accumulator::Reg {
                left_sum,
                left_sumsq,
                ..
            } => variance(*left_sum, *left_sumsq, n_left),
        }
    }

    fn right_impurity(&mut self, n_right: f64, criterion: Criterion) -> f64 {
        match self {
            Accumulator::Class {
                total, left, right, ..
            } => {
                for ((r, t), l) in right.iter_mut().zip(total.iter()).zip(left.iter()) {
                    *r = t - l;
                }
                impurity_from_counts(right, n_right, criterion)
            }
            Accumulator::Reg {
                total_sum,
                total_sumsq,
                left_sum,
                left_sumsq,
                ..
            } => variance(*total_sum - *left_sum, *total_sumsq - *left_sumsq, n_right),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The splitter as it was before it sorted only the stored nonzeros: every
    // split it finds must come out the same, to the bit.
    #[allow(clippy::too_many_arguments)]
    fn best_split_reference(
        x: &FeatureMatrix,
        samples: &[usize],
        totals: &Totals,
        weights: &Weights,
        w_node: f64,
        node_impurity: f64,
        criterion: Criterion,
        candidate_features: &[usize],
        min_samples_leaf: usize,
        min_weight_leaf: f64,
    ) -> Option<BestSplit> {
        let n_t = samples.len();
        // Evaluate features in ascending index order so ties resolve to the lowest
        // feature index (then, within a feature, to the lowest threshold).
        let mut features = candidate_features.to_vec();
        features.sort_unstable();

        let mut best: Option<BestSplit> = None;
        for &f in &features {
            let vals = gather_column_f32(x, f, samples);
            let mut order: Vec<usize> = (0..samples.len()).collect();
            order.sort_by(|&a, &b| {
                vals[a]
                    .partial_cmp(&vals[b])
                    .expect("finite feature values")
            });

            // Running left-side accumulators; the right side is derived as total − left.
            let mut acc = Accumulator::new(totals);
            let mut i = 0;
            while i < order.len() {
                let cur = vals[order[i]];
                if i > 0 {
                    // Candidate boundary between the previous block and this one.
                    let prev = vals[order[i - 1]];
                    // unweighted, w_left counts the samples exactly, as the count did
                    let w_left = acc.left_weight();
                    let w_right = w_node - w_left;
                    if i >= min_samples_leaf
                        && n_t - i >= min_samples_leaf
                        && w_left >= min_weight_leaf
                        && w_right >= min_weight_leaf
                    {
                        let imp_left = acc.left_impurity(w_left, criterion);
                        let imp_right = acc.right_impurity(w_right, criterion);
                        let decrease = (w_node / weights.total)
                            * (node_impurity
                                - (w_right / w_node) * imp_right
                                - (w_left / w_node) * imp_left);
                        let threshold = midpoint(prev, cur);
                        // Strict `>` keeps the earliest candidate on ties.
                        if best.as_ref().is_none_or(|b| decrease > b.weighted_decrease) {
                            best = Some(BestSplit {
                                feature: f,
                                threshold,
                                weighted_decrease: decrease,
                            });
                        }
                    }
                }
                // Absorb the whole equal-value block into the left side.
                let block_val = cur;
                while i < order.len() && vals[order[i]] == block_val {
                    let s = samples[order[i]];
                    acc.push(s, weights.of(s));
                    i += 1;
                }
            }
        }
        best
    }

    /// A random node: matrix, samples, targets, weights and candidates, with
    /// ties, negatives, explicit zeros of both signs, and values that round
    /// to zero or overflow to infinity in f32.
    #[allow(clippy::type_complexity)]
    fn random_case(
        rng: &mut crate::rng::DetRng,
    ) -> (
        FeatureMatrix,
        Vec<usize>,
        Vec<usize>,
        Vec<f64>,
        Option<Vec<f64>>,
        Vec<usize>,
        usize,
        f64,
        bool,
    ) {
        let mut draw = |k: u64| rng.uniform_u64(k) as usize;
        let n = 1 + draw(60);
        let m = 1 + draw(8);
        let palette = [
            -1e39, -2.0, -1.0, -0.5, -1e-50, 0.0, -0.0, -0.0, 1e-50, 0.25, 1.0, 3.0, 7.5, 1e39,
        ];
        let density = draw(5); // 0..=4 out of 4
        let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
        for c in 0..m {
            for r in 0..n {
                if draw(4) < density {
                    rows.push(r as i64);
                    cols.push(c as i64);
                    vals.push(if draw(3) == 0 {
                        palette[draw(palette.len() as u64)]
                    } else {
                        (draw(7) as f64 - 2.0) * 0.5
                    });
                }
            }
        }
        let x = FeatureMatrix::from_coo(n, m, &rows, &cols, &vals).unwrap();
        let samples: Vec<usize> = (0..n).filter(|_| draw(4) > 0).collect();
        let n_classes = 2 + draw(3);
        let codes: Vec<usize> = (0..n).map(|_| draw(n_classes as u64)).collect();
        let y: Vec<f64> = (0..n).map(|_| draw(100) as f64 / 7.0).collect();
        let w = (draw(2) == 0).then(|| (0..n).map(|_| 0.1 + draw(50) as f64 / 13.0).collect());
        let candidates: Vec<usize> = (0..m).rev().filter(|_| draw(3) > 0).collect();
        let min_leaf = 1 + draw(3);
        let min_weight = [0.0, 0.5, 2.0][draw(3)];
        let regression = draw(3) == 0;
        let _ = n_classes;
        (
            x, samples, codes, y, w, candidates, min_leaf, min_weight, regression,
        )
    }

    #[test]
    fn splits_match_the_full_sort_to_the_bit() {
        let mut rng = crate::rng::DetRng::from_seed(11);
        let mut found = 0;
        for case in 0..4000 {
            let (x, samples, codes, y, w, candidates, min_leaf, min_weight, regression) =
                random_case(&mut rng);
            if samples.is_empty() {
                continue;
            }
            let weights = Weights {
                w: w.as_deref(),
                total: w.as_ref().map_or(x.n_samples() as f64, |w| w.iter().sum()),
            };
            let w_node = weights.sum(&samples);
            let n_classes = codes.iter().max().unwrap() + 1;
            let mut counts = vec![0.0; n_classes];
            let (mut sum, mut sumsq) = (0.0, 0.0);
            for &s in &samples {
                counts[codes[s]] += weights.of(s);
                let wv = weights.of(s) * y[s];
                sum += wv;
                sumsq += wv * y[s];
            }
            let (totals, criterion, imp) = if regression {
                (
                    Totals::Reg { y: &y, sum, sumsq },
                    Criterion::SquaredError,
                    variance(sum, sumsq, w_node),
                )
            } else {
                (
                    Totals::Class {
                        codes: &codes,
                        counts: &counts,
                    },
                    Criterion::Gini,
                    impurity_from_counts(&counts, w_node, Criterion::Gini),
                )
            };
            let key = |s: Option<BestSplit>| {
                s.map(|s| {
                    (
                        s.feature,
                        s.threshold.to_bits(),
                        s.weighted_decrease.to_bits(),
                    )
                })
            };
            let want = key(best_split_reference(
                &x,
                &samples,
                &totals,
                &weights,
                w_node,
                imp,
                criterion,
                &candidates,
                min_leaf,
                min_weight,
            ));
            let got = key(best_split(
                &x,
                &samples,
                &totals,
                &weights,
                w_node,
                imp,
                criterion,
                &candidates,
                min_leaf,
                min_weight,
            ));
            assert_eq!(got, want, "case {case}");
            found += usize::from(want.is_some());
        }
        assert!(found > 1000, "only {found} cases split");
    }

    #[test]
    fn zero_block_threshold_keeps_its_last_sign() {
        // [implicit 0, -0.0, +inf]: the boundary's midpoint is not finite, so
        // the threshold falls back to the zero block's last value, -0.0
        let x = FeatureMatrix::from_coo(3, 1, &[1, 2], &[0, 0], &[-0.0, 1e39]).unwrap();
        let (codes, counts) = ([0usize, 0, 1], [2.0, 1.0]);
        let totals = Totals::Class {
            codes: &codes,
            counts: &counts,
        };
        let weights = Weights {
            w: None,
            total: 3.0,
        };
        let imp = impurity_from_counts(&counts, 3.0, Criterion::Gini);
        let args = (&[0usize, 1, 2][..], &[0usize][..]);
        let want = best_split_reference(
            &x,
            args.0,
            &totals,
            &weights,
            3.0,
            imp,
            Criterion::Gini,
            args.1,
            1,
            0.0,
        )
        .unwrap();
        let got = best_split(
            &x,
            args.0,
            &totals,
            &weights,
            3.0,
            imp,
            Criterion::Gini,
            args.1,
            1,
            0.0,
        )
        .unwrap();
        assert_eq!(want.threshold.to_bits(), (-0.0f64).to_bits());
        assert_eq!(got.threshold.to_bits(), want.threshold.to_bits());
    }

    #[test]
    fn gather_merges_implicit_and_explicit_zeros() {
        // 4 samples x 1 feature; rows 0 and 3 stored (one an explicit 0.0),
        // rows 1 and 2 implicit zeros.
        let x = FeatureMatrix::from_coo(4, 1, &[0, 3], &[0, 0], &[-1.0, 0.0]).unwrap();
        let got = gather_column_f32(&x, 0, &[0, 1, 2, 3]);
        assert_eq!(got, vec![-1.0, 0.0, 0.0, 0.0]);
        // A subset of samples still gathers correctly.
        assert_eq!(gather_column_f32(&x, 0, &[1, 3]), vec![0.0, 0.0]);
    }

    #[test]
    fn split_picks_clean_binary_boundary() {
        // Feature 0 = [0, 0, 1, 1]; classes = [0, 0, 1, 1]. Best split thr 0.5.
        let x = FeatureMatrix::from_coo(4, 1, &[2, 3], &[0, 0], &[1.0, 1.0]).unwrap();
        let codes = [0usize, 0, 1, 1];
        let counts = [2.0, 2.0];
        let totals = Totals::Class {
            codes: &codes,
            counts: &counts,
        };
        let node_imp = 0.5; // gini of [.5,.5]
        let s = best_split(
            &x,
            &[0, 1, 2, 3],
            &totals,
            &Weights {
                w: None,
                total: 4.0,
            },
            4.0,
            node_imp,
            Criterion::Gini,
            &[0],
            1,
            0.0,
        )
        .unwrap();
        assert_eq!(s.feature, 0);
        assert_eq!(s.threshold, 0.5);
        // Perfect split: both children pure, decrease = full node impurity.
        assert!((s.weighted_decrease - 0.5).abs() < 1e-12);
    }

    #[test]
    fn constant_feature_yields_no_split() {
        let x = FeatureMatrix::from_coo(3, 1, &[], &[], &[]).unwrap(); // all-zero column
        let codes = [0usize, 1, 0];
        let counts = [2.0, 1.0];
        let totals = Totals::Class {
            codes: &codes,
            counts: &counts,
        };
        assert!(best_split(
            &x,
            &[0, 1, 2],
            &totals,
            &Weights {
                w: None,
                total: 3.0
            },
            3.0,
            0.44,
            Criterion::Gini,
            &[0],
            1,
            0.0,
        )
        .is_none());
    }

    #[test]
    fn zero_block_lands_mid_scan_with_negatives() {
        // Feature = [-1, implicit 0, 2] for samples [0,1,2]. Sorted: -1, 0, 2.
        // The single best split separates {-1} from {0, 2}. classes 0,1,1.
        let x = FeatureMatrix::from_coo(3, 1, &[0, 2], &[0, 0], &[-1.0, 2.0]).unwrap();
        let codes = [0usize, 1, 1];
        let counts = [1.0, 2.0];
        let totals = Totals::Class {
            codes: &codes,
            counts: &counts,
        };
        let node_imp = 1.0 - ((1.0f64 / 3.0).powi(2) + (2.0f64 / 3.0).powi(2));
        let s = best_split(
            &x,
            &[0, 1, 2],
            &totals,
            &Weights {
                w: None,
                total: 3.0,
            },
            3.0,
            node_imp,
            Criterion::Gini,
            &[0],
            1,
            0.0,
        )
        .unwrap();
        // Threshold between -1 and 0 => midpoint -0.5.
        assert_eq!(s.threshold, -0.5);
    }
}
