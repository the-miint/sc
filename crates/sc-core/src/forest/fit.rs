//! The grow path (AGGREGATE tier): [`RandomForest::fit`] and its private
//! per-tree build seam.
//!
//! This path is NOT byte-matched to sklearn — the bootstrap draw and per-node
//! feature subsampling are our own deterministic [`DetRng`] rules, not numpy's
//! MT19937 or sklearn's splitter RNG. It is instead validated statistically
//! (test scores land inside sklearn's own seed-to-seed band; see the aggregate
//! oracle) and for **thread-count invariance**: because each tree's RNG is
//! seeded by the pure `tree_seed(master_seed, i)` (independent of build order)
//! and the per-tree build is a pure function, a forest grown with 1 vs N threads
//! is byte-identical (`tests/determinism.rs`).

use crate::data::{FeatureMatrix, Targets};
use crate::exec::try_indexed_map;
use crate::rng::DetRng;
use crate::tree::{grow_rows, grow_weighted, Task, Tree};
use crate::{Error, Result};

use super::model::RandomForest;
use super::params::{ClassWeight, RandomForestParams};

impl RandomForest {
    /// Fit a forest to `x`/`y` under `params`, seeding all randomness from
    /// `master_seed`.
    ///
    /// Each tree `i` trains on its own bootstrap sample (drawn with replacement
    /// when `params.bootstrap`) and grows with per-node feature subsampling, both
    /// driven by a single [`DetRng`] seeded from `tree_seed(master_seed, i)`.
    /// The build fans out over the [`try_indexed_map`] shim, so the result is
    /// identical regardless of thread count.
    ///
    /// Errors (`InvalidInput`): `x` and `y` disagree on sample count; the
    /// criterion does not match the task; [`RandomForestParams::validate`] or
    /// [`RandomForestParams::resolve_n_bootstrap`] reject the parameters;
    /// `n_estimators` trees cannot even be allocated; a per-tree [`grow`]
    /// fails; or a grown tree holds a value the loader would reject (see
    /// [`check_loadable`]).
    pub fn fit(
        x: &FeatureMatrix,
        y: &Targets,
        params: &RandomForestParams,
        master_seed: u64,
    ) -> Result<RandomForest> {
        let n = x.n_samples();
        if y.n_samples() != n {
            return Err(Error::InvalidInput(format!(
                "fit: x has {n} samples but y has {}",
                y.n_samples()
            )));
        }
        let (task, classes) = match y {
            Targets::Categorical { classes, .. } => (
                Task::Classification {
                    n_classes: classes.len(),
                },
                Some(classes.clone()),
            ),
            Targets::Numeric(_) => (Task::Regression, None),
        };
        let is_classification = matches!(task, Task::Classification { .. });
        params.validate(is_classification)?;
        let n_boot = params.resolve_n_bootstrap(n)?;
        let n_features = x.n_features();
        let weights = match params.class_weight {
            ClassWeight::None => None,
            ClassWeight::Balanced => balanced_sample_weights(y),
        };

        // The closure is pure (captures only shared refs + Copy scalars), so it
        // is Send+Sync and `try_indexed_map` returns trees in 0..n_estimators
        // order regardless of the thread count. Its fallible reservation turns
        // an unallocatable `n_estimators` into this error instead of an abort.
        let built: Vec<Result<Tree>> = try_indexed_map(params.n_estimators, |i| {
            build_tree(x, y, weights.as_deref(), params, master_seed, i, n_boot)
        })
        .map_err(|e| {
            Error::InvalidInput(format!(
                "fit: n_estimators {} is too large to allocate ({e})",
                params.n_estimators
            ))
        })?;
        let trees = built.into_iter().collect::<Result<Vec<Tree>>>()?;
        Ok(RandomForest::from_parts(trees, task, n_features, classes))
    }
}

/// sklearn's `compute_sample_weight("balanced", y)`: each sample weighs
/// `n / (k · n_c)`, with `k` the classes `y` holds samples of and `n_c` its
/// class's count. `None` for numeric targets.
pub(crate) fn balanced_sample_weights(y: &Targets) -> Option<Vec<f64>> {
    let (codes, n_classes) = match y {
        Targets::Categorical { codes, classes } => (codes, classes.len()),
        Targets::Numeric(_) => return None,
    };
    let mut count = vec![0usize; n_classes];
    for &c in codes {
        count[c] += 1;
    }
    let present = count.iter().filter(|&&c| c > 0).count();
    let n = codes.len() as f64;
    Some(
        codes
            .iter()
            .map(|&c| n / (present * count[c]) as f64)
            .collect(),
    )
}

/// Grow tree `i`: draw its bootstrap sample and grow it, both from one per-tree
/// [`DetRng`]. Pure in its inputs (no shared mutable state), which is what makes
/// [`RandomForest::fit`] thread-count invariant. As sklearn does, the tree
/// grows on the rows drawn at least once, each weighted by its draw count
/// times its weight in `weights` (one per row of `x`).
fn build_tree(
    x: &FeatureMatrix,
    y: &Targets,
    weights: Option<&[f64]>,
    params: &RandomForestParams,
    master_seed: u64,
    i: usize,
    n_boot: usize,
) -> Result<Tree> {
    let n = x.n_samples();
    let mut rng = DetRng::for_tree(master_seed, i as u64);
    let tree = if params.bootstrap {
        // Draw n_boot row indices with replacement; the same rng subsequently
        // drives grow's per-node feature subsampling.
        let mut counts = vec![0u32; n];
        for _ in 0..n_boot {
            counts[rng.uniform_u64(n as u64) as usize] += 1;
        }
        let rows: Vec<usize> = (0..n).filter(|&r| counts[r] > 0).collect();
        let w: Vec<f64> = counts
            .iter()
            .enumerate()
            .map(|(r, &c)| f64::from(c) * weights.map_or(1.0, |w| w[r]))
            .collect();
        grow_rows(x, y, Some(&w), rows, &params.tree, &mut rng)?
    } else {
        // No resampling: grow on all rows in order (no RNG consumed for sampling).
        grow_weighted(x, y, weights, &params.tree, &mut rng)?
    };
    check_loadable(&tree, i)?;
    Ok(tree)
}

/// Refuse a grown tree the loader ([`Tree::from_sklearn`]) would reject, so fit
/// never stores a model that cannot be read back. The loader requires every
/// node value, impurity and threshold to be finite. Finite data still overflows
/// them: a regression node's mean or variance once the targets pass about 1e154
/// in magnitude, and a split threshold on a feature at or below `-f32::MAX`,
/// since the splitter compares features in float32 (as sklearn does).
fn check_loadable(tree: &Tree, i: usize) -> Result<()> {
    for node in 0..tree.n_nodes() {
        // Only a regression node's mean or variance can overflow.
        let stat = match tree.value(node).iter().find(|v| !v.is_finite()) {
            Some(&v) => Some(("value", v)),
            None => Some(("impurity", tree.impurity(node))).filter(|(_, v)| !v.is_finite()),
        };
        if let Some((what, v)) = stat {
            return Err(Error::InvalidInput(format!(
                "fit: tree {i} node {node} {what} is {v}: the targets are too large in \
                 magnitude for f64 node statistics; rescale them"
            )));
        }
        let threshold = tree.threshold(node);
        if !threshold.is_finite() {
            return Err(Error::InvalidInput(format!(
                "fit: tree {i} node {node} split threshold is {threshold}: a feature value lies \
                 beyond the float32 range (±{:e}) the splitter compares in; rescale the features",
                f32::MAX
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forest::params::{ClassWeight, MaxSamples};
    use crate::tree::MaxFeatures;

    fn dense(rows: &[&[f64]]) -> FeatureMatrix {
        let (n, m) = (rows.len(), rows[0].len());
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (i, row) in rows.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                if val != 0.0 {
                    r.push(i as i64);
                    c.push(j as i64);
                    v.push(val);
                }
            }
        }
        FeatureMatrix::from_coo(n, m, &r, &c, &v).unwrap()
    }

    // A cleanly separable 2-feature, 2-class problem.
    fn separable() -> (FeatureMatrix, Targets) {
        let x = dense(&[
            &[0.0, 0.0],
            &[0.0, 1.0],
            &[1.0, 0.0],
            &[3.0, 3.0],
            &[3.0, 4.0],
            &[4.0, 3.0],
        ]);
        let y = Targets::categorical(&["a", "a", "a", "b", "b", "b"]).unwrap();
        (x, y)
    }

    #[test]
    fn fit_classifier_learns_separable_data() {
        let (x, y) = separable();
        let mut p = RandomForestParams::classifier_defaults();
        p.n_estimators = 8;
        let forest = RandomForest::fit(&x, &y, &p, 0).unwrap();
        assert_eq!(forest.n_trees(), 8);
        assert_eq!(forest.task(), Task::Classification { n_classes: 2 });
        assert_eq!(
            forest.classes(),
            Some(["a".to_string(), "b".into()].as_slice())
        );
        // Predicts the training data perfectly, proba rows sum to 1.
        let pred = forest.predict_class_indices(&x).unwrap();
        assert_eq!(pred, y.codes().unwrap());
        for row in forest.predict_proba(&x).unwrap() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn fit_is_reproducible_for_a_fixed_seed() {
        let (x, y) = separable();
        let mut p = RandomForestParams::classifier_defaults();
        p.n_estimators = 5;
        let a = RandomForest::fit(&x, &y, &p, 42).unwrap();
        let b = RandomForest::fit(&x, &y, &p, 42).unwrap();
        assert_eq!(a, b, "same seed must give an identical forest");
    }

    #[test]
    fn fit_regressor_predicts_in_range() {
        let x = dense(&[&[0.0], &[1.0], &[2.0], &[3.0], &[4.0], &[5.0]]);
        let y = Targets::numeric(&[1.0, 1.5, 2.0, 8.0, 8.5, 9.0]).unwrap();
        let mut p = RandomForestParams::regressor_defaults();
        p.n_estimators = 10;
        let forest = RandomForest::fit(&x, &y, &p, 0).unwrap();
        assert_eq!(forest.task(), Task::Regression);
        assert!(forest.classes().is_none());
        for v in forest.predict_values(&x).unwrap() {
            assert!(
                (1.0..=9.0).contains(&v),
                "prediction {v} out of target range"
            );
        }
    }

    /// Finite data whose node statistics or thresholds overflow is refused with
    /// a message naming the cause, rather than fit into a model the loader
    /// rejects (tests/persist.rs checks the round trip).
    #[test]
    fn fit_refuses_data_whose_tree_would_not_load() {
        let x = dense(&[&[0.0], &[1.0], &[2.0], &[3.0]]);
        let mut rp = RandomForestParams::regressor_defaults();
        rp.n_estimators = 4;
        for y in [
            [1.7e308, 1.7e308, -1.7e308, -1.7e308], // the mean overflows
            [1e200, 2e200, -1e200, 3e200],          // the variance overflows
        ] {
            let y = Targets::numeric(&y).unwrap();
            let err = RandomForest::fit(&x, &y, &rp, 7).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidInput(m) if m.contains("targets are too large")),
                "got {err:?}"
            );
        }

        let x = dense(&[&[-1e39], &[-1e39], &[1.0], &[1.0]]);
        let y = Targets::categorical(&["a", "a", "b", "b"]).unwrap();
        let mut cp = RandomForestParams::classifier_defaults();
        cp.n_estimators = 4;
        let err = RandomForest::fit(&x, &y, &cp, 7).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains("float32 range")),
            "got {err:?}"
        );
    }

    #[test]
    fn bootstrap_off_uses_all_rows() {
        // Without bootstrap every tree sees identical data + identical features
        // (max_features=All consumes no RNG), so all trees are equal.
        let (x, y) = separable();
        let mut p = RandomForestParams::classifier_defaults();
        p.n_estimators = 4;
        p.bootstrap = false;
        p.tree.max_features = MaxFeatures::All;
        let forest = RandomForest::fit(&x, &y, &p, 7).unwrap();
        for i in 1..forest.n_trees() {
            assert_eq!(forest.tree(0), forest.tree(i), "trees should be identical");
        }
    }

    #[test]
    fn fit_rejects_bad_inputs() {
        let (x, _) = separable();
        // x/y sample mismatch.
        let y_short = Targets::categorical(&["a", "b"]).unwrap();
        assert!(
            RandomForest::fit(&x, &y_short, &RandomForestParams::classifier_defaults(), 0).is_err()
        );
        // Regressor params on categorical target (criterion/task mismatch).
        let (_, y) = separable();
        assert!(RandomForest::fit(&x, &y, &RandomForestParams::regressor_defaults(), 0).is_err());
        // max_samples count exceeding n.
        let mut p = RandomForestParams::classifier_defaults();
        p.max_samples = MaxSamples::Count(999);
        assert!(RandomForest::fit(&x, &y, &p, 0).is_err());
        // max_samples count of zero must be a clean Err, not a panic inside grow.
        p.max_samples = MaxSamples::Count(0);
        assert!(RandomForest::fit(&x, &y, &p, 0).is_err());
    }

    /// `n_estimators` sizes the per-tree output buffer before any tree is grown.
    /// Reserved infallibly, an unallocatable count reaches the alloc-error
    /// handler, which aborts the process: no `Result`, and no `catch_unwind` at
    /// the C API, can stop it (in duckdb-miint, `n_estimators := 4000000000000`
    /// killed the host this way). It must be a clean `InvalidInput` instead.
    #[test]
    fn unallocatable_n_estimators_is_an_error_not_an_abort() {
        let (x, y) = separable();
        let mut p = RandomForestParams::classifier_defaults();
        // The largest count whose byte size is still a valid layout, so the
        // request reaches the allocator (whose failure is the abort) instead of
        // tripping the capacity check; ~2^63 bytes on the 64-bit hosts these
        // tests run on. Then a count whose byte size overflows outright, as any
        // large count does on a 32-bit target such as wasm.
        let at_allocator = isize::MAX as usize / std::mem::size_of::<Result<Tree>>();
        for n in [at_allocator, usize::MAX] {
            p.n_estimators = n;
            match RandomForest::fit(&x, &y, &p, 0) {
                Err(Error::InvalidInput(msg)) => {
                    assert!(msg.contains("n_estimators"), "n_estimators={n}: {msg}")
                }
                other => panic!("n_estimators={n}: expected InvalidInput, got {other:?}"),
            }
        }
    }

    /// `class_weight = Balanced` gives every class the same total weight: a stump
    /// on all rows predicts each class with equal probability however unequal
    /// the classes are.
    #[test]
    fn balanced_class_weight_equalizes_the_classes() {
        let x = dense(&[&[0.0], &[1.0], &[2.0], &[3.0], &[4.0], &[5.0], &[6.0]]);
        let y = Targets::categorical(&["a", "a", "a", "a", "b", "b", "c"]).unwrap();
        let mut p = RandomForestParams::classifier_defaults();
        p.n_estimators = 2;
        p.bootstrap = false;
        p.tree.max_depth = Some(0);
        p.class_weight = ClassWeight::Balanced;
        let forest = RandomForest::fit(&x, &y, &p, 3).unwrap();
        let root = forest.tree(0).value(0);
        for v in root {
            assert!((v - 1.0 / 3.0).abs() < 1e-15, "{root:?}");
        }
        assert!((forest.tree(0).weighted_n_node_samples_slice()[0] - 7.0).abs() < 1e-12);
        // unweighted, the root is the class shares
        p.class_weight = ClassWeight::None;
        let forest = RandomForest::fit(&x, &y, &p, 3).unwrap();
        assert_eq!(forest.tree(0).value(0), &[4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]);
    }

    /// With equal class sizes every balanced weight is exactly 1, so the forest is
    /// the unweighted one, bootstrap and all.
    #[test]
    fn balanced_class_weight_on_equal_classes_is_unweighted() {
        let (x, y) = separable();
        let mut p = RandomForestParams::classifier_defaults();
        p.n_estimators = 6;
        let plain = RandomForest::fit(&x, &y, &p, 9).unwrap();
        p.class_weight = ClassWeight::Balanced;
        assert_eq!(RandomForest::fit(&x, &y, &p, 9).unwrap(), plain);
    }

    /// The weights count only the classes the training targets hold (sklearn
    /// fits a fold on the classes it sees); a class with no samples weighs nothing.
    #[test]
    fn balanced_weights_skip_absent_classes() {
        let all = Targets::categorical(&["a", "b", "c", "a"]).unwrap();
        let y = all.select(&[0, 3, 1]); // a, a, b; c absent
        assert_eq!(balanced_sample_weights(&y).unwrap(), vec![0.75, 0.75, 1.5]);
        assert!(balanced_sample_weights(&Targets::numeric(&[1.0]).unwrap()).is_none());
    }

    #[test]
    fn balanced_class_weight_is_for_classifiers() {
        let x = dense(&[&[0.0], &[1.0]]);
        let y = Targets::numeric(&[1.0, 2.0]).unwrap();
        let mut p = RandomForestParams::regressor_defaults();
        p.class_weight = ClassWeight::Balanced;
        let err = RandomForest::fit(&x, &y, &p, 0).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains("class_weight")),
            "{err:?}"
        );
    }
}
