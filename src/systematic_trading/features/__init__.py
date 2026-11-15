"""Causal transforms on supplied observations, with explicit units and warm-up."""

from .bands import add_bollinger_bands as bollinger_bands
from .momentum import (
    compute_rsi as rsi,
    compute_price_momentum as price_momentum,
    compute_return_momentum as return_momentum,
    compute_roc as roc,
    compute_schaff_trend_cycle as schaff_trend_cycle,
    compute_stoch_k as stochastic_k,
    compute_stoch_d as stochastic_d,
    compute_stochastic_rsi as stochastic_rsi,
    compute_vol_normalized_momentum as vol_normalized_momentum,
)
from .moving_averages import (
    compute_ema as ema,
    compute_sma as sma,
    compute_twap as twap,
    wilder_smooth,
)
from .returns import compute_returns as returns
from .trend import compute_adx as adx, compute_macd as macd, compute_ppo as ppo
from .volatility import (
    compute_atr as atr,
    compute_true_range as true_range,
    compute_rolling_vol as rolling_volatility,
    compute_ewma_vol as ewma_volatility,
)
from .volume import (
    compute_mfi as mfi,
    compute_vwap as vwap,
    compute_volume_zscore as volume_zscore,
    compute_volume_over_atr as volume_over_atr,
)

from .rolling import (
    compute_rolling_mean as rolling_mean,
    compute_rolling_sum as rolling_sum,
    compute_rolling_std as rolling_std,
    compute_rolling_zscore as rolling_zscore,
    compute_rolling_clip as rolling_clip,
    compute_rolling_linear_regression as rolling_linear_regression,
    compute_rms as rms,
    compute_slope as slope,
)
from .normalizations import (
    atr_scaled_distance,
    atr_fraction,
    volatility_scaled_return,
    range_position,
    rolling_percent_rank,
    robust_zscore,
    relative_volume,
    rolling_beta_residual,
)

from .efficiency import efficiency_ratio
from .returns import lagged_return
from .rolling import rolling_stat, rolling_count
from .transforms import (
    affine,
    difference,
    lag,
    log_transform,
    product,
    ratio,
    reciprocal,
    threshold_flag,
    rising_flag,
    between_flag,
    crossing_flag,
)

from .cycles import (
    autocorrelation_periodogram,
    center_of_gravity,
    cyber_cycle,
    dominant_cycle_period,
    dominant_cycle_phase,
    even_better_sinewave,
    fama,
    fisher_transform,
    frama,
    homodyne_discriminator,
    instantaneous_trendline,
    inverse_fisher_transform,
    laguerre_rsi,
    mama,
    sinewave_indicator,
)
from .entropy import permutation_entropy, shannon_entropy
from .filters import decycler, decycler_oscillator, roofing_filter, supersmoother
from .statistics import (
    hurst_exponent,
    katz_fractal_dimension,
    path_efficiency,
    rolling_autocorrelation,
    rolling_extrema,
    zscore_momentum,
)
from .volatility import (
    garman_klass_volatility,
    parkinson_volatility,
    trend_slope_volatility,
    volatility_of_volatility,
    yang_zhang_volatility,
)

from .trend import macd_from_ema, ppo_from_ema
from .cycles import mesa_components

from .events import bars_since_event, event_pulses, signed_run_lengths, cusum_scores
from .path import rolling_max_drawdown, rolling_max_drawup
from .extrema import confirmed_extrema
from .entropy import sample_entropy

from .flow import (
    trade_flow_components,
    book_flow_components,
    rolling_flow_imbalance,
    vpin,
)

from .quotes import quote_midpoint, quote_metrics, microprice
from .order_book import book_depth
from .candles import candle_geometry
from .flow import volume_from_pressure

from .variation import realized_semivariance, realized_variation_components
from .statistics import (
    variance_ratio_components,
    rolling_mean_reversion,
    rolling_trend_correlation,
)

from .transforms import cyclical_encoding

from .changes import standardized_change, scaled_change
from .moving_averages import ewm_mean
from .volatility import ohlc_variance_components
from .state_space import kalman_local_linear, kalman_mean_reverting
from .har import har_design

__all__ = [
    "ohlc_variance_components",
    "ewm_mean",
    "standardized_change",
    "scaled_change",
    "kalman_local_linear",
    "kalman_mean_reverting",
    "har_design",
    "book_depth",
    "microprice",
    "cyclical_encoding",
    "realized_semivariance",
    "realized_variation_components",
    "variance_ratio_components",
    "rolling_mean_reversion",
    "rolling_trend_correlation",
    "quote_midpoint",
    "quote_metrics",
    "candle_geometry",
    "volume_from_pressure",
    "trade_flow_components",
    "book_flow_components",
    "rolling_flow_imbalance",
    "vpin",
    "bars_since_event",
    "event_pulses",
    "signed_run_lengths",
    "cusum_scores",
    "rolling_max_drawdown",
    "rolling_max_drawup",
    "confirmed_extrema",
    "sample_entropy",
    "macd_from_ema",
    "ppo_from_ema",
    "mesa_components",
    "adx",
    "affine",
    "atr",
    "atr_fraction",
    "atr_scaled_distance",
    "autocorrelation_periodogram",
    "between_flag",
    "bollinger_bands",
    "center_of_gravity",
    "crossing_flag",
    "cyber_cycle",
    "decycler",
    "decycler_oscillator",
    "difference",
    "dominant_cycle_period",
    "dominant_cycle_phase",
    "efficiency_ratio",
    "ema",
    "even_better_sinewave",
    "ewma_volatility",
    "fama",
    "fisher_transform",
    "frama",
    "garman_klass_volatility",
    "homodyne_discriminator",
    "hurst_exponent",
    "instantaneous_trendline",
    "inverse_fisher_transform",
    "katz_fractal_dimension",
    "lag",
    "lagged_return",
    "laguerre_rsi",
    "log_transform",
    "macd",
    "mama",
    "mfi",
    "parkinson_volatility",
    "path_efficiency",
    "permutation_entropy",
    "ppo",
    "price_momentum",
    "product",
    "range_position",
    "ratio",
    "reciprocal",
    "relative_volume",
    "return_momentum",
    "returns",
    "rising_flag",
    "rms",
    "robust_zscore",
    "roc",
    "rolling_autocorrelation",
    "rolling_beta_residual",
    "rolling_clip",
    "rolling_count",
    "rolling_extrema",
    "rolling_linear_regression",
    "rolling_mean",
    "rolling_percent_rank",
    "rolling_stat",
    "rolling_std",
    "rolling_sum",
    "rolling_volatility",
    "rolling_zscore",
    "roofing_filter",
    "rsi",
    "schaff_trend_cycle",
    "shannon_entropy",
    "sinewave_indicator",
    "slope",
    "sma",
    "stochastic_d",
    "stochastic_k",
    "stochastic_rsi",
    "supersmoother",
    "threshold_flag",
    "trend_slope_volatility",
    "true_range",
    "twap",
    "vol_normalized_momentum",
    "volatility_of_volatility",
    "volatility_scaled_return",
    "volume_over_atr",
    "volume_zscore",
    "vwap",
    "wilder_smooth",
    "yang_zhang_volatility",
    "zscore_momentum",
]
