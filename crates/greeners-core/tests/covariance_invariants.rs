use greeners_core::{CovarianceEstimator, GreenersError};
use ndarray::array;

#[test]
fn sample_covariance_matches_manual_definition() {
    // Rows are observations, columns are assets.
    let data = array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]];
    let cov = CovarianceEstimator::sample(&data, 252.0).unwrap();
    assert!((cov[[0, 0]] - 420.0).abs() < 1e-10);
    assert!((cov[[0, 1]] - 840.0).abs() < 1e-10);
    assert!((cov[[1, 1]] - 1680.0).abs() < 1e-10);
    let corr = CovarianceEstimator::sample_correlation(&data).unwrap();
    assert!((corr[[0, 1]] - 1.0).abs() < 1e-10);
}

#[test]
fn ewma_and_rolling_estimators_are_consistent() {
    let data = array![[0.01, 0.02], [-0.01, 0.0], [0.02, 0.01], [0.0, -0.01]];
    let ewma = CovarianceEstimator::ewma(&data, 0.5, 252.0).unwrap();
    let window = CovarianceEstimator::ewma_window(&data, 1, 3, 0.5, 252.0).unwrap();
    assert_eq!(ewma.nrows(), 2);
    assert_eq!(window.nrows(), 2);
    let rolling = CovarianceEstimator::rolling_sample(&data, 3, 252.0).unwrap();
    assert_eq!(rolling.len(), 2);
    let rolling_ewma = CovarianceEstimator::rolling_ewma(&data, 3, 0.5, 252.0).unwrap();
    assert_eq!(rolling_ewma.len(), 2);
    let corr = CovarianceEstimator::ewma_correlation(&data, 0.5).unwrap();
    assert!((corr[[0, 0]] - 1.0).abs() < 1e-10);
}

#[test]
fn covariance_rejects_invalid_inputs() {
    let data = array![[1.0, 2.0], [2.0, 4.0]];
    assert!(matches!(
        CovarianceEstimator::ewma(&data, 1.0, 252.0),
        Err(GreenersError::InvalidOperation(_))
    ));
    assert!(matches!(
        CovarianceEstimator::rolling_sample(&data, 3, 1.0),
        Err(GreenersError::ShapeMismatch(_))
    ));
    let bad = array![[1.0, f64::NAN], [2.0, 4.0]];
    assert!(CovarianceEstimator::sample(&bad, 1.0).is_err());
}
