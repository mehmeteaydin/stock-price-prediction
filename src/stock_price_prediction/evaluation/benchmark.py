"""Leak-free repeated benchmark runner (walk-forward and multi-seed protocols)."""

import math
from collections.abc import Callable

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.evaluation.feature_filter import (
    DEFAULT_MAX_CORRELATION,
    DEFAULT_MIN_VARIANCE,
    VarianceCorrelationFilter,
    validate_filter_thresholds,
)
from stock_price_prediction.evaluation.metrics import compute_metrics
from stock_price_prediction.evaluation.runner import _align_reference_closes
from stock_price_prediction.evaluation.split import split_train_val_test, split_walk_forward
from stock_price_prediction.evaluation.stats import (
    compute_diebold_mariano_pairs,
    compute_directional_binomial,
    compute_distribution_stats,
    compute_friedman_test,
    compute_pairwise_wilcoxon,
    compute_shapiro_wilk,
)
from stock_price_prediction.models import (
    HistGradientBoostingForecastModel,
    MLPForecastModel,
    NaiveSupervisedModel,
    RandomForestForecastModel,
    RidgeForecastModel,
    SupervisedForecastModel,
)
from stock_price_prediction.types import (
    BenchmarkRunRecord,
    ModelBenchmarkSummary,
    PriceSeries,
    StatisticalBenchmarkReport,
    SupervisedDataset,
)

DEFAULT_BENCHMARK_RUNS: int = 30
MIN_BENCHMARK_RUNS: int = 5
DEFAULT_BENCHMARK_ALPHA: float = 0.05
VALID_BENCHMARK_MODES: tuple[str, ...] = ("walk-forward", "multi-seed")


def validate_benchmark_params(
    n_runs: int,
    mode: str,
    alpha: float,
) -> tuple[int, str, float]:
    """Validate repeated benchmark count, mode identifier, and significance level."""
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < MIN_BENCHMARK_RUNS:
        raise DataValidationError(
            f"benchmark_runs must be an integer >= {MIN_BENCHMARK_RUNS}, got {n_runs}."
        )
    if mode not in VALID_BENCHMARK_MODES:
        raise DataValidationError(
            f"benchmark_mode must be one of {VALID_BENCHMARK_MODES}, got '{mode}'."
        )
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise DataValidationError(f"alpha must be finite and in (0, 1), got {alpha}.")
    return int(n_runs), str(mode), float(alpha)


def _model_factories(seed: int) -> tuple[Callable[[], SupervisedForecastModel], ...]:
    return (
        NaiveSupervisedModel,
        lambda: RidgeForecastModel(random_state=seed),
        lambda: HistGradientBoostingForecastModel(random_state=seed),
        lambda: RandomForestForecastModel(random_state=seed),
        lambda: MLPForecastModel(random_state=seed),
    )


def _filter_split(
    x_train_raw: tuple[tuple[float, ...], ...],
    y_train: tuple[float, ...],
    x_eval_raw: tuple[tuple[float, ...], ...],
    *,
    feature_names: tuple[str, ...],
    feature_groups: tuple[str, ...],
    enable_feature_filter: bool,
    min_variance: float,
    max_correlation: float,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    if not enable_feature_filter:
        return x_train_raw, x_eval_raw
    flt = VarianceCorrelationFilter(
        min_variance=min_variance,
        max_correlation=max_correlation,
    ).fit(
        x_train_raw,
        y_train,
        feature_names=feature_names,
        feature_groups=feature_groups,
    )
    return flt.transform(x_train_raw), flt.transform(x_eval_raw)


def run_statistical_benchmark(
    dataset: SupervisedDataset,
    close_series: PriceSeries,
    *,
    n_runs: int = DEFAULT_BENCHMARK_RUNS,
    mode: str = "walk-forward",
    alpha: float = DEFAULT_BENCHMARK_ALPHA,
    random_state: int = 42,
    enable_feature_filter: bool = True,
    min_variance: float = DEFAULT_MIN_VARIANCE,
    max_correlation: float = DEFAULT_MAX_CORRELATION,
) -> StatisticalBenchmarkReport:
    """Run leak-free repeated model evaluation and full statistical hypothesis testing."""
    validated_runs, validated_mode, validated_alpha = validate_benchmark_params(n_runs, mode, alpha)
    if isinstance(random_state, bool) or random_state < 0:
        raise DataValidationError(f"random_state must be non-negative, got {random_state}.")
    validated_min_var, validated_max_corr = validate_filter_thresholds(
        min_variance, max_correlation
    )
    aligned_closes, _ = _align_reference_closes(dataset, close_series)

    probe_models = tuple(factory() for factory in _model_factories(random_state))
    model_names = tuple(model.model_name for model in probe_models)
    runs_by_model: dict[str, list[BenchmarkRunRecord]] = {name: [] for name in model_names}

    daily_actuals: list[float] = []
    daily_refs: list[float] = []
    daily_preds_by_model: dict[str, list[float]] = {name: [] for name in model_names}

    if validated_mode == "walk-forward":
        folds = split_walk_forward(len(dataset.features), validated_runs)
        for fold in folds:
            seed = random_state + fold.fold_index
            x_tr_raw = dataset.features[: fold.train_end]
            y_tr = dataset.targets[: fold.train_end]
            x_te_raw = dataset.features[fold.test_start : fold.test_end]
            y_te = dataset.targets[fold.test_start : fold.test_end]
            ref_te = aligned_closes[fold.test_start : fold.test_end]

            x_tr, x_te = _filter_split(
                x_tr_raw,
                y_tr,
                x_te_raw,
                feature_names=dataset.feature_names,
                feature_groups=dataset.feature_groups,
                enable_feature_filter=enable_feature_filter,
                min_variance=validated_min_var,
                max_correlation=validated_max_corr,
            )

            daily_actuals.extend(y_te)
            daily_refs.extend(ref_te)
            for factory in _model_factories(seed):
                model = factory()
                model.fit(x_tr, y_tr)
                preds = model.predict(x_te, reference_closes=ref_te)
                metrics = compute_metrics(y_te, preds, ref_te)
                runs_by_model[model.model_name].append(
                    BenchmarkRunRecord(
                        run_index=fold.fold_index,
                        seed=seed,
                        train_size=len(x_tr),
                        test_size=len(x_te),
                        metrics=metrics,
                    )
                )
                daily_preds_by_model[model.model_name].extend(preds)
    else:
        split = split_train_val_test(len(dataset.features))
        x_tr_raw = dataset.features[: split.val_end]
        y_tr = dataset.targets[: split.val_end]
        x_te_raw = dataset.features[split.val_end :]
        y_te = dataset.targets[split.val_end :]
        ref_te = aligned_closes[split.val_end :]

        x_tr, x_te = _filter_split(
            x_tr_raw,
            y_tr,
            x_te_raw,
            feature_names=dataset.feature_names,
            feature_groups=dataset.feature_groups,
            enable_feature_filter=enable_feature_filter,
            min_variance=validated_min_var,
            max_correlation=validated_max_corr,
        )

        # Average daily predictions across seeds so DM & Binomial tests keep true sample size T.
        daily_actuals.extend(y_te)
        daily_refs.extend(ref_te)
        seed_sums: dict[str, list[float]] = {name: [0.0] * len(y_te) for name in model_names}
        for run_idx in range(validated_runs):
            seed = random_state + run_idx
            for factory in _model_factories(seed):
                model = factory()
                model.fit(x_tr, y_tr)
                preds = model.predict(x_te, reference_closes=ref_te)
                metrics = compute_metrics(y_te, preds, ref_te)
                runs_by_model[model.model_name].append(
                    BenchmarkRunRecord(
                        run_index=run_idx,
                        seed=seed,
                        train_size=len(x_tr),
                        test_size=len(x_te),
                        metrics=metrics,
                    )
                )
                sums = seed_sums[model.model_name]
                for day_idx, val in enumerate(preds):
                    sums[day_idx] += val
        for name in model_names:
            daily_preds_by_model[name] = [val / validated_runs for val in seed_sums[name]]

    summaries: list[ModelBenchmarkSummary] = []
    mae_vectors: list[tuple[float, ...]] = []
    pred_vectors: list[tuple[float, ...]] = []
    for name in model_names:
        records = tuple(runs_by_model[name])
        mae_vals = tuple(rec.metrics.mae for rec in records)
        rmse_vals = tuple(rec.metrics.rmse for rec in records)
        mape_vals = tuple(rec.metrics.mape for rec in records)
        dir_vals = tuple(rec.metrics.directional_accuracy for rec in records)
        preds_vec = tuple(daily_preds_by_model[name])

        mae_vectors.append(mae_vals)
        pred_vectors.append(preds_vec)
        summaries.append(
            ModelBenchmarkSummary(
                model_name=name,
                runs=records,
                mae_stats=compute_distribution_stats(mae_vals, alpha=validated_alpha),
                rmse_stats=compute_distribution_stats(rmse_vals, alpha=validated_alpha),
                mape_stats=compute_distribution_stats(mape_vals, alpha=validated_alpha),
                directional_accuracy_stats=compute_distribution_stats(
                    dir_vals, alpha=validated_alpha
                ),
                shapiro_mae=compute_shapiro_wilk(mae_vals, alpha=validated_alpha),
                directional_binomial=compute_directional_binomial(
                    daily_actuals, preds_vec, daily_refs, alpha=validated_alpha
                ),
            )
        )

    friedman = compute_friedman_test(mae_vectors, alpha=validated_alpha)
    pairwise_wilcoxon = compute_pairwise_wilcoxon(model_names, mae_vectors, alpha=validated_alpha)
    diebold_mariano = compute_diebold_mariano_pairs(
        model_names, daily_actuals, pred_vectors, alpha=validated_alpha
    )
    best_model = min(summaries, key=lambda item: item.mae_stats.mean).model_name

    return StatisticalBenchmarkReport(
        ticker=dataset.ticker,
        last_trading_date=dataset.inference_date,
        mode=validated_mode,
        n_runs=validated_runs,
        alpha=validated_alpha,
        base_random_state=random_state,
        feature_groups=tuple(dict.fromkeys(dataset.feature_groups)),
        feature_filter_enabled=enable_feature_filter,
        min_variance=validated_min_var,
        max_correlation=validated_max_corr,
        best_model_by_mean_mae=best_model,
        models=tuple(summaries),
        friedman=friedman,
        pairwise_wilcoxon=pairwise_wilcoxon,
        diebold_mariano=diebold_mariano,
    )
