//! Generic covariance and correlation estimators for asset-return panels.
//!
//! Observations are rows and assets are columns. Rolling estimators return one
//! matrix per complete window of length `window`.

use crate::error::GreenersError;
use ndarray::{Array1, Array2};

/// Covariance/correlation estimators over observations-by-assets panels.
pub struct CovarianceEstimator;

fn validate_panel(data: &Array2<f64>) -> Result<(), GreenersError> {
    if data.nrows() == 0 || data.ncols() == 0 {
        return Err(GreenersError::InvalidOperation(
            "covariance: data must be non-empty".into(),
        ));
    }
    if data.iter().any(|value| !value.is_finite()) {
        return Err(GreenersError::InvalidOperation(
            "covariance: data contains non-finite values".into(),
        ));
    }
    Ok(())
}

fn validate_window(
    data: &Array2<f64>,
    window_start: usize,
    window_len: usize,
) -> Result<(), GreenersError> {
    if window_len < 2 {
        return Err(GreenersError::InvalidOperation(
            "covariance: window must have at least 2 observations".into(),
        ));
    }
    if window_start
        .checked_add(window_len)
        .is_none_or(|end| end > data.nrows())
    {
        return Err(GreenersError::ShapeMismatch(format!(
            "covariance: window start={window_start} len={window_len} exceeds n_obs={}",
            data.nrows()
        )));
    }
    Ok(())
}

fn validate_lambda(lambda: f64) -> Result<(), GreenersError> {
    if !lambda.is_finite() || !(0.0..1.0).contains(&lambda) {
        return Err(GreenersError::InvalidOperation(
            "covariance: lambda must be in [0, 1)".into(),
        ));
    }
    Ok(())
}

fn sample_from_rows(rows: &Array2<f64>, annualization: f64) -> Array2<f64> {
    let n = rows.nrows();
    let k = rows.ncols();
    let means: Array1<f64> = (0..k)
        .map(|j| rows.column(j).iter().sum::<f64>() / n as f64)
        .collect::<Array1<f64>>();
    let mut cov = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in i..k {
            let mut sum = 0.0;
            for t in 0..n {
                sum += (rows[[t, i]] - means[i]) * (rows[[t, j]] - means[j]);
            }
            let value = sum / (n - 1) as f64 * annualization;
            cov[[i, j]] = value;
            cov[[j, i]] = value;
        }
    }
    cov
}

fn ewma_from_rows(
    rows: &Array2<f64>,
    lambda: f64,
    annualization: f64,
) -> Result<Array2<f64>, GreenersError> {
    let n = rows.nrows();
    let k = rows.ncols();
    let mut weights = vec![0.0_f64; n];
    let mut current = 1.0_f64;
    let mut sum = 0.0_f64;
    for weight in weights.iter_mut().rev() {
        *weight = current;
        sum += current;
        current *= lambda;
    }
    if sum <= 0.0 {
        return Err(GreenersError::InvalidOperation(
            "covariance: invalid EWMA weights".into(),
        ));
    }
    for weight in weights.iter_mut() {
        *weight /= sum;
    }
    let means: Array1<f64> = (0..k)
        .map(|j| (0..n).map(|t| weights[t] * rows[[t, j]]).sum::<f64>())
        .collect::<Array1<f64>>();
    let mut cov = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in i..k {
            let mut sum = 0.0;
            for t in 0..n {
                sum += weights[t] * (rows[[t, i]] - means[i]) * (rows[[t, j]] - means[j]);
            }
            let value = sum * annualization;
            cov[[i, j]] = value;
            cov[[j, i]] = value;
        }
    }
    Ok(cov)
}

fn matrix_slice(data: &Array2<f64>, start: usize, len: usize) -> Array2<f64> {
    data.slice(ndarray::s![start..start + len, ..]).to_owned()
}

impl CovarianceEstimator {
    /// Sample covariance for a whole panel (rows observations, cols assets).
    pub fn sample(data: &Array2<f64>, annualization: f64) -> Result<Array2<f64>, GreenersError> {
        validate_panel(data)?;
        if data.nrows() < 2 {
            return Err(GreenersError::InvalidOperation(
                "covariance: sample covariance needs at least 2 observations".into(),
            ));
        }
        if !annualization.is_finite() || annualization < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "covariance: annualization must be non-negative".into(),
            ));
        }
        Ok(sample_from_rows(data, annualization))
    }

    /// EWMA covariance for a whole panel, with the most recent row weighted most.
    pub fn ewma(
        data: &Array2<f64>,
        lambda: f64,
        annualization: f64,
    ) -> Result<Array2<f64>, GreenersError> {
        validate_panel(data)?;
        validate_lambda(lambda)?;
        if !annualization.is_finite() || annualization < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "covariance: annualization must be non-negative".into(),
            ));
        }
        ewma_from_rows(data, lambda, annualization)
    }

    /// Sample covariance for an arbitrary window of a panel.
    pub fn sample_window(
        data: &Array2<f64>,
        window_start: usize,
        window_len: usize,
        annualization: f64,
    ) -> Result<Array2<f64>, GreenersError> {
        validate_panel(data)?;
        validate_window(data, window_start, window_len)?;
        if !annualization.is_finite() || annualization < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "covariance: annualization must be non-negative".into(),
            ));
        }
        Ok(sample_from_rows(
            &matrix_slice(data, window_start, window_len),
            annualization,
        ))
    }

    /// EWMA covariance for an arbitrary window of a panel.
    pub fn ewma_window(
        data: &Array2<f64>,
        window_start: usize,
        window_len: usize,
        lambda: f64,
        annualization: f64,
    ) -> Result<Array2<f64>, GreenersError> {
        validate_panel(data)?;
        validate_window(data, window_start, window_len)?;
        validate_lambda(lambda)?;
        if !annualization.is_finite() || annualization < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "covariance: annualization must be non-negative".into(),
            ));
        }
        ewma_from_rows(
            &matrix_slice(data, window_start, window_len),
            lambda,
            annualization,
        )
    }

    /// Rolling sample covariance matrices for every complete window.
    pub fn rolling_sample(
        data: &Array2<f64>,
        window: usize,
        annualization: f64,
    ) -> Result<Vec<Array2<f64>>, GreenersError> {
        validate_panel(data)?;
        if window < 2 {
            return Err(GreenersError::InvalidOperation(
                "covariance: rolling window must have at least 2 observations".into(),
            ));
        }
        if window > data.nrows() {
            return Err(GreenersError::ShapeMismatch(format!(
                "covariance: window={window} exceeds n_obs={}",
                data.nrows()
            )));
        }
        let mut out = Vec::with_capacity(data.nrows() - window + 1);
        for start in 0..=data.nrows() - window {
            out.push(Self::sample_window(data, start, window, annualization)?);
        }
        Ok(out)
    }

    /// Rolling EWMA covariance matrices for every complete window.
    pub fn rolling_ewma(
        data: &Array2<f64>,
        window: usize,
        lambda: f64,
        annualization: f64,
    ) -> Result<Vec<Array2<f64>>, GreenersError> {
        validate_panel(data)?;
        validate_lambda(lambda)?;
        if window < 2 {
            return Err(GreenersError::InvalidOperation(
                "covariance: rolling window must have at least 2 observations".into(),
            ));
        }
        if window > data.nrows() {
            return Err(GreenersError::ShapeMismatch(format!(
                "covariance: window={window} exceeds n_obs={}",
                data.nrows()
            )));
        }
        let mut out = Vec::with_capacity(data.nrows() - window + 1);
        for start in 0..=data.nrows() - window {
            out.push(Self::ewma_window(
                data,
                start,
                window,
                lambda,
                annualization,
            )?);
        }
        Ok(out)
    }

    /// Correlation matrix implied by a covariance matrix.
    pub fn correlation_from_covariance(cov: &Array2<f64>) -> Result<Array2<f64>, GreenersError> {
        if cov.nrows() == 0 || cov.nrows() != cov.ncols() {
            return Err(GreenersError::ShapeMismatch(
                "correlation: covariance must be a non-empty square matrix".into(),
            ));
        }
        let k = cov.nrows();
        let mut corr = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            for j in 0..k {
                let denom = (cov[[i, i]] * cov[[j, j]]).sqrt();
                corr[[i, j]] = if denom > 0.0 && denom.is_finite() {
                    cov[[i, j]] / denom
                } else if i == j {
                    1.0
                } else {
                    f64::NAN
                };
            }
        }
        Ok(corr)
    }

    /// Sample correlation matrix for a panel.
    pub fn sample_correlation(data: &Array2<f64>) -> Result<Array2<f64>, GreenersError> {
        let cov = Self::sample(data, 1.0)?;
        Self::correlation_from_covariance(&cov)
    }

    /// EWMA correlation matrix for a panel.
    pub fn ewma_correlation(data: &Array2<f64>, lambda: f64) -> Result<Array2<f64>, GreenersError> {
        let cov = Self::ewma(data, lambda, 1.0)?;
        Self::correlation_from_covariance(&cov)
    }
}
