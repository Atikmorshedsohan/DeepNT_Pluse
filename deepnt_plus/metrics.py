"""Regression and calibration metrics. RTT metrics are always reported in milliseconds."""
import math
import numpy as np
from scipy.stats import norm as _norm

LEVELS = (0.5, 0.8, 0.9, 0.95)


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        'n': int(len(y_true)),
        'MAE': float(np.mean(np.abs(err))),
        'MSE': float(np.mean(err ** 2)),
        'RMSE': float(np.sqrt(np.mean(err ** 2))),
        'MAPE': float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-9)) * 100),
        'R2': float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float('nan'),
        'MedAE': float(np.median(np.abs(err))),
        'sMAPE': float(np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)) * 100),
        'MdAPE': float(np.median(np.abs(err) / np.maximum(np.abs(y_true), 1e-9)) * 100),
        'MAE_log': float(np.mean(np.abs(np.log1p(np.clip(y_pred, 0, None)) - np.log1p(y_true)))),
    }


def calibration_metrics(y_true_ms, mu_log, sigma_log, dist='gaussian'):
    """Predictive distribution: log1p(RTT) ~ Laplace or Normal(mu_log, sigma_log^2). Returns mean NLL (log space),
    sharpness, empirical coverage of central intervals, and the mean absolute coverage error (regression ECE)."""
    z = np.log1p(np.asarray(y_true_ms, float))
    mu, sd = np.asarray(mu_log, float), np.maximum(np.asarray(sigma_log, float), 1e-6)

    if dist == 'laplace':
        b = sd / np.sqrt(2.0)
        h90 = -b * np.log(0.10)
        lo_ms = np.expm1(np.maximum(0.0, mu - h90))
        hi_ms = np.expm1(np.minimum(12.0, mu + h90))
        out = {'NLL': float(np.mean(np.abs(z - mu) / b + np.log(2.0 * b))),
               'sharpness_log': float(sd.mean()),
               'MPIW_90_ms': float(np.mean(hi_ms - lo_ms))}
        gaps = []
        for level in LEVELS:
            k = -b * np.log(1.0 - level)
            cov = float(np.mean(np.abs(z - mu) <= k))
            out[f'coverage_{int(level * 100)}'] = cov
            gaps.append(abs(cov - level))
        out['ECE_reg'] = float(np.mean(gaps))
    else:
        k90 = _norm.ppf(0.95)
        lo_ms = np.expm1(np.maximum(0.0, mu - k90 * sd))
        hi_ms = np.expm1(np.minimum(12.0, mu + k90 * sd))
        out = {'NLL': float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + (z - mu) ** 2 / (2 * sd ** 2))),
               'sharpness_log': float(sd.mean()),
               'MPIW_90_ms': float(np.mean(hi_ms - lo_ms))}
        gaps = []
        for level in LEVELS:
            k = _norm.ppf(0.5 + level / 2)
            cov = float(np.mean(np.abs(z - mu) <= k * sd))
            out[f'coverage_{int(level * 100)}'] = cov
            gaps.append(abs(cov - level))
        out['ECE_reg'] = float(np.mean(gaps))
    return out


def reliability_curve(y_true_ms, mu_log, sigma_log, levels=np.linspace(0.05, 0.95, 19), dist='gaussian'):
    z = np.log1p(np.asarray(y_true_ms, float))
    mu, sd = np.asarray(mu_log, float), np.maximum(np.asarray(sigma_log, float), 1e-6)
    if dist == 'laplace':
        b = sd / np.sqrt(2.0)
        return levels, np.array([np.mean(np.abs(z - mu) <= -b * np.log(1.0 - l)) for l in levels])
    return levels, np.array([np.mean(np.abs(z - mu) <= _norm.ppf(0.5 + l / 2) * sd) for l in levels])


def conformal_quantile(scores, alpha=0.10):
    """Exact finite-sample split conformal order statistic: ceil((n + 1) * (1 - alpha))-th smallest score."""
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        return 1.0
    k = min(max(math.ceil((n + 1) * (1.0 - alpha)), 1), n)
    return float(np.sort(scores)[k - 1])


def fit_sigma_scale(y_true_ms, mu_log, sigma_log, dist='laplace', target_level=0.90):
    """Fit a positive scalar conformal multiplier on validation sigma_log using exact
    finite-sample order statistics so empirical coverage at `target_level` matches nominal coverage
    without altering point predictions."""
    z = np.log1p(np.asarray(y_true_ms, float))
    mu = np.asarray(mu_log, float)
    sd = np.maximum(np.asarray(sigma_log, float), 1e-6)
    if len(z) < 5:
        return 1.0
    if dist == 'laplace':
        denom = -(sd / np.sqrt(2.0)) * np.log(1.0 - target_level)
    else:
        denom = _norm.ppf(0.5 + target_level / 2.0) * sd
    scores = np.abs(z - mu) / np.maximum(denom, 1e-6)
    return float(np.clip(conformal_quantile(scores, alpha=1.0 - target_level), 0.5, 10.0))
