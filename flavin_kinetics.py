"""Rate laws, fits and statistics for the flavin reduction analysis."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import wrightomega
from scipy.stats import chi2
from scipy.stats import f as f_distribution

C0_UM = 4000.0
TIMES = (300.0, 900.0, 7200.0)
SYSTEMS = [("FAD", 8), ("FMN", 8), ("FAD", 10), ("FMN", 10)]
FLAVINS = ("FAD", "FMN")
GROUPS = {
    "flavin": [[s for s in SYSTEMS if s[0] == fl] for fl in FLAVINS],
    "system": [[s] for s in SYSTEMS],
    "overall": [SYSTEMS],
}

K_GRID = np.logspace(np.log10(2e-5), np.log10(5e-2), 1500)
SATURATION_GRID = np.logspace(-3, 1.5, 46)
OFFSET_GRID = np.arange(-300.0, 601.0, 5.0)
TWO_STEP_GRID = np.logspace(-4.6, -1, 60)

NI_MASS_G = 1.06e-3
NI_DENSITY_G_M3 = 8.9e6
NI_DIAMETER_M = 100e-9
FLAVIN_AMOUNT_MOL = 4e-6
AVOGADRO = 6.02214076e23


def load_reduced_fractions(path):
    """Return the reduced fractions at pH 8 and pH 10 as {(flavin, pH): {time: replicates}}."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))["records"]
    data = {s: {t: [] for t in TIMES} for s in SYSTEMS}
    for record in records:
        system = (record["flavin"], record["pH"])
        if system in data:
            data[system][float(record["time_s"])].append(record["reduced_fraction"])
    return {s: {t: np.array(values) for t, values in times.items()} for s, times in data.items()}


def make_weights(data):
    """Return the least-squares weights used for the sensitivity analysis."""
    pooled_sd = {t: np.sqrt(np.mean([data[s][t].var(ddof=1) for s in SYSTEMS])) for t in TIMES}
    return {
        "OLS": lambda t: 1.0,
        "Pooled SD": lambda t: 1.0 / pooled_sd[t],
        "Early": lambda t: 0.0 if t > 7000 else 1.0,
    }


def ordinary(t):
    return 1.0


def zero_order(t, k):
    return np.clip(k * t, 0.0, 1.0)


def first_order(t, k):
    return 1 - np.exp(-k * t)


def saturable(t, k, K):
    return 1 - K * wrightomega((1 - k * t) / K - np.log(K))


def two_step(t, k1, k2):
    return 1 - (k2 * np.exp(-k1 * t) - k1 * np.exp(-k2 * t)) / (k2 - k1)


def _pairs(systems, skip):
    return [(s, t) for s in systems for t in TIMES if (s, t) != skip]


def scan(systems, shape, samples, weight=ordinary, skip=None):
    """Find the global least-squares rate of one group on a grid and refine it."""
    selected = _pairs(systems, skip)
    values = np.zeros_like(K_GRID)
    for s, t in selected:
        values += weight(t) ** 2 * np.sum((shape(t, K_GRID)[:, None] - samples[s][t][None, :]) ** 2, axis=1)
    i = int(values.argmin())

    def objective(k):
        return sum(weight(t) ** 2 * np.sum((shape(t, k) - samples[s][t]) ** 2) for s, t in selected)

    low, high = K_GRID[max(i - 1, 0)], K_GRID[min(i + 1, len(K_GRID) - 1)]
    refined = minimize_scalar(objective, bounds=(low, high), method="bounded", options={"xatol": 1e-11})
    return (refined.x, refined.fun) if refined.fun < values[i] else (K_GRID[i], values[i])


def fit_groups(grouping, shape, samples, weight=ordinary, skip=None):
    """Fit one rate per group and return the residual sum of squares, predictor and rates."""
    fits = [scan(group, shape, samples, weight, skip) for group in GROUPS[grouping]]
    rates = {s: fit[0] for group, fit in zip(GROUPS[grouping], fits) for s in group}
    return sum(fit[1] for fit in fits), (lambda s, t: shape(t, rates[s])), rates


def fit_saturable(samples, weight=ordinary, skip=None):
    """Fit a saturable rate law with one saturation constant shared by both flavins."""
    results = []
    for K in SATURATION_GRID:
        rss, predict, rates = fit_groups("flavin", lambda t, k: saturable(t, k, K), samples, weight, skip)
        results.append((rss, K, predict, rates))
    rss, K, predict, rates = min(results, key=lambda r: r[0])
    return rss, predict, {"K": K, "rates": rates, "profile": np.array([r[0] for r in results])}


def fit_two_step(samples, weight=ordinary, skip=None):
    """Fit a two-step sequential model with two rate constants per flavin."""
    fitted, total = {}, 0.0
    for group in GROUPS["flavin"]:
        selected = _pairs(group, skip)

        def residuals(p):
            return np.concatenate([weight(t) * (two_step(t, *np.exp(p)) - samples[s][t]) for s, t in selected])

        starts = sorted(
            (float(np.sum(residuals(np.log([a, b])) ** 2)), a, b)
            for i, a in enumerate(TWO_STEP_GRID)
            for b in TWO_STEP_GRID[i + 1:]
        )[:3]
        fits = [least_squares(residuals, np.log([a, b]), bounds=(np.log(1e-7), np.log(10.0))) for _, a, b in starts]
        best = min(fits, key=lambda r: r.cost)
        total += 2 * best.cost
        fitted.update({s: np.exp(best.x) for s in group})
    return total, (lambda s, t: two_step(t, *fitted[s])), fitted


def fit_offset(samples, weight=ordinary, skip=None):
    """Fit the zero-order model with one constant time offset shared by all samples."""
    results = []
    for offset in OFFSET_GRID:
        rss, predict, rates = fit_groups("flavin", lambda t, k: zero_order(t + offset, k), samples, weight, skip)
        results.append((rss, offset, predict, rates))
    rss, offset, predict, rates = min(results, key=lambda r: r[0])
    return rss, predict, {"offset": offset, "rates": rates, "profile": np.array([r[0] for r in results])}


MODELS = {
    "Zero order, one r per flavin": (2, lambda *a, **kw: fit_groups("flavin", zero_order, *a, **kw)),
    "Zero order, one r per flavin and pH": (4, lambda *a, **kw: fit_groups("system", zero_order, *a, **kw)),
    "Zero order, one r for both flavins": (1, lambda *a, **kw: fit_groups("overall", zero_order, *a, **kw)),
    "Zero order with a time offset": (3, fit_offset),
    "Saturable rate law": (3, fit_saturable),
    "First order": (2, lambda *a, **kw: fit_groups("flavin", first_order, *a, **kw)),
    "Two-step sequential": (4, fit_two_step),
}


def n_points(data):
    return sum(len(data[s][t]) for s in SYSTEMS for t in TIMES)


def aicc(rss, p, n):
    """Return the corrected Akaike information criterion of a least-squares fit."""
    K = p + 1
    return n * np.log(rss / n) + 2 * K + 2 * K * (K + 1) / (n - K - 1)


def compare_models(data):
    """Compare all models and return the comparison table and the fit details."""
    n = n_points(data)
    weights = make_weights(data)
    comparison, details = {}, {}
    for name, (p, fit) in MODELS.items():
        rss, _, details[name] = fit(data)
        errors = 0.0
        for s in SYSTEMS:
            for t in TIMES:
                _, held_out, _ = fit(data, skip=(s, t))
                errors += np.sum((held_out(s, t) - data[s][t]) ** 2)
        weighted_rss = fit(data, weight=weights["Pooled SD"])[0]
        comparison[name] = {
            "p": p,
            "rmse": float(100 * np.sqrt(rss / n)),
            "aicc": float(aicc(rss, p, n)),
            "cv_rmse": float(100 * np.sqrt(errors / n)),
            "aicc_weighted": float(aicc(weighted_rss, p, n)),
        }
    reference = comparison["Zero order, one r per flavin"]
    for row in comparison.values():
        row["delta_aicc"] = row["aicc"] - reference["aicc"]
        row["delta_aicc_weighted"] = row["aicc_weighted"] - reference["aicc_weighted"]
    return comparison, details


def flavin_rates(rates):
    """Return one fitted value per flavin from a per-system mapping."""
    return {fl: rates[next(s for s in SYSTEMS if s[0] == fl)] for fl in FLAVINS}


def bootstrap_rates(data, n_resamples=2000, seed=20261118):
    """Resample the replicates and return the fractional zero-order rates of FAD and FMN."""
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_resamples):
        resampled = {s: {t: rng.choice(data[s][t], 3) for t in TIMES} for s in SYSTEMS}
        fitted = flavin_rates(fit_groups("flavin", zero_order, resampled)[2])
        boot.append([fitted[fl] for fl in FLAVINS])
    return np.array(boot)


def lack_of_fit(data, shape):
    """Compare the lack of fit of a model with the pure error between replicates."""
    rss = fit_groups("flavin", shape, data)[0]
    pure_error = sum(np.sum((data[s][t] - data[s][t].mean()) ** 2) for s in SYSTEMS for t in TIMES)
    df_pure, df_lack = n_points(data) - len(SYSTEMS) * len(TIMES), len(SYSTEMS) * len(TIMES) - len(FLAVINS)
    F = ((rss - pure_error) / df_lack) / (pure_error / df_pure)
    return {
        "F": float(F),
        "p": float(f_distribution.sf(F, df_lack, df_pure)),
        "df_lack": df_lack,
        "df_pure": df_pure,
        "replicate_sd": float(100 * np.sqrt(pure_error / df_pure)),
    }


def monolayer_capacity():
    """Estimate the monolayer capacity for ideal Ni spheres and 1 nm2 per flavin."""
    area_nm2 = 6 * NI_MASS_G / (NI_DENSITY_G_M3 * NI_DIAMETER_M) * 1e18
    monolayer_mol = area_nm2 / AVOGADRO
    return monolayer_mol, FLAVIN_AMOUNT_MOL / monolayer_mol


def _profile_interval(grid, profile, n):
    return grid[n * np.log(profile / profile.min()) <= chi2.ppf(0.95, 1)]


def summarize(data, comparison, details, boot):
    """Collect every reported value in one dictionary."""
    n = n_points(data)
    weights = make_weights(data)
    k_fit = flavin_rates(fit_groups("flavin", zero_order, data)[2])
    ratio_boot = boot[:, 0] / boot[:, 1]

    rates = {}
    for i, fl in enumerate(FLAVINS):
        low, high = np.percentile(boot[:, i] * C0_UM, [2.5, 97.5])
        rates[fl] = {"r": float(k_fit[fl] * C0_UM), "low": float(low), "high": float(high), "completion_min": float(1 / k_fit[fl] / 60)}

    sensitivity = {}
    for name, weight in weights.items():
        fitted = flavin_rates(fit_groups("flavin", zero_order, data, weight=weight)[2])
        values = {fl: fitted[fl] * C0_UM for fl in FLAVINS}
        sensitivity[name] = {"FAD": float(values["FAD"]), "FMN": float(values["FMN"]), "ratio": float(values["FAD"] / values["FMN"])}

    offset = details["Zero order with a time offset"]
    allowed = _profile_interval(OFFSET_GRID, offset["profile"], n)
    upper = flavin_rates(fit_groups("flavin", lambda t, k: zero_order(t + allowed.max(), k), data)[2])

    saturation = details["Saturable rate law"]
    saturation_allowed = _profile_interval(SATURATION_GRID, saturation["profile"], n)

    early = flavin_rates(fit_groups("flavin", first_order, data, weight=weights["Early"])[2])
    first_order_2h = {}
    for fl, group in zip(FLAVINS, GROUPS["flavin"]):
        first_order_2h[fl] = {
            "predicted": float(100 * first_order(7200.0, early[fl])),
            "observed": float(100 * np.mean([data[s][7200.0].mean() for s in group])),
        }

    monolayer_mol, excess = monolayer_capacity()
    return {
        "n": n,
        "lack_of_fit": {"zero_order": lack_of_fit(data, zero_order), "first_order": lack_of_fit(data, first_order)},
        "first_order_2h": first_order_2h,
        "excess": float(excess),
        "monolayer_nmol": float(monolayer_mol * 1e9),
        "comparison": comparison,
        "rates": rates,
        "ratio": {
            "value": float(k_fit["FAD"] / k_fit["FMN"]),
            "low": float(np.percentile(ratio_boot, 2.5)),
            "high": float(np.percentile(ratio_boot, 97.5)),
            "p_greater": float(np.mean(ratio_boot > 1)),
        },
        "sensitivity": sensitivity,
        "offset": {
            "best_min": float(offset["offset"] / 60),
            "low_min": float(allowed.min() / 60),
            "high_min": float(allowed.max() / 60),
            "rates": {fl: float(v * C0_UM) for fl, v in flavin_rates(offset["rates"]).items()},
            "rates_at_high": {fl: float(v * C0_UM) for fl, v in upper.items()},
        },
        "saturation": {
            "K_mM": float(saturation["K"] * 4),
            "low_mM": float(saturation_allowed.min() * 4),
            "high_mM": float(saturation_allowed.max() * 4),
            "grid_low_mM": float(SATURATION_GRID[0] * 4),
        },
        "observed_2h": [
            float(100 * min(data[s][7200.0].mean() for s in SYSTEMS)),
            float(100 * max(data[s][7200.0].mean() for s in SYSTEMS)),
        ],
    }
