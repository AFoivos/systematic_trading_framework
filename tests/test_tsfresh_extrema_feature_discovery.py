from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments.orchestration import artifacts as artifacts_mod
from src.experiments.support.tsfresh_extrema_feature_discovery import (
    _build_long_window_frame,
    _build_pit_window_manifest,
    _resolve_source_feature_columns,
    train_tsfresh_extrema_feature_discovery,
)
from src.utils.config import load_experiment_config
from src.utils.config_validation import ConfigValidationError, validate_model_block, validate_resolved_config


def _discovery_frame(periods: int = 64) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")
    phase = np.arange(periods, dtype=float)
    close = 100.0 + 3.0 * np.sin(phase / 2.5) + 1.2 * np.cos(phase / 5.0)
    df = pd.DataFrame(index=idx)
    df["close"] = close
    df["open"] = pd.Series(close, index=idx).shift(1).fillna(close[0] - 0.1)
    df["high"] = df["close"] + 0.35 + 0.05 * np.sin(phase / 3.0)
    df["low"] = df["close"] - 0.35 - 0.05 * np.cos(phase / 4.0)
    df["volume"] = 10_000.0 + phase * 10.0
    df["close_logret"] = np.log(df["close"]).diff()
    df["vol_rolling_4"] = df["close_logret"].rolling(4).std()
    df["osc"] = np.sin(phase / 3.0)
    return df


def test_feature_window_manifest_never_uses_future_timestamps() -> None:
    df = _discovery_frame(periods=24)
    manifest = _build_pit_window_manifest(df.index, window_size=6, label_horizon=4)

    for row in manifest.itertuples(index=False):
        feature_timestamps = df.index[int(row.feature_start_position) : int(row.feature_end_position) + 1]
        assert feature_timestamps[-1] == row.anchor_timestamp
        assert feature_timestamps.max() <= row.anchor_timestamp


def test_label_horizon_positions_are_excluded_from_feature_windows() -> None:
    df = _discovery_frame(periods=24)
    manifest = _build_pit_window_manifest(df.index, window_size=5, label_horizon=3)

    for row in manifest.itertuples(index=False):
        feature_positions = set(range(int(row.feature_start_position), int(row.feature_end_position) + 1))
        label_positions = set(range(int(row.label_start_position), int(row.label_end_position) + 1))
        assert feature_positions.isdisjoint(label_positions)
        assert int(row.label_start_position) > int(row.feature_end_position)


def test_long_window_frame_excludes_nan_values_from_feature_windows() -> None:
    df = _discovery_frame(periods=24)
    manifest = _build_pit_window_manifest(df.index, window_size=5, label_horizon=3)

    long_frame = _build_long_window_frame(
        df,
        source_cols=["close_logret", "vol_rolling_4", "osc"],
        window_manifest=manifest,
    )

    assert not long_frame.empty
    assert not bool(long_frame["value"].isna().any())


def test_tsfresh_extrema_discovery_smoke_config_loads() -> None:
    cfg = load_experiment_config("config/experiments/tsfresh_extrema_discovery.yaml")

    assert cfg["model"]["kind"] == "tsfresh_extrema_feature_discovery"
    assert cfg["model"]["params"]["window_size"] == 48
    assert cfg["model"]["params"]["feature_preset"] == "comprehensive"
    assert cfg["model"]["params"]["include_raw_ohlcv"] is True
    assert sorted(cfg["model"]["params"]["kind_to_fc_parameters"]) == [
        "stoch_rsi_fall_from_overbought",
        "stoch_rsi_recover_from_oversold",
    ]
    assert cfg["model"]["params"]["export_feature_dataset"] is True
    assert cfg["model"]["params"]["export_dataset_path"] == "data/proccesed/tsfrash/asset_datetime.csv"
    assert len(cfg["model"]["feature_cols"]) >= 20
    assert cfg["signals"]["params"]["signal_col"] == "eda_flat_signal"
    validate_resolved_config(cfg)


def test_validate_model_block_rejects_tsfresh_target_override() -> None:
    with pytest.raises(ConfigValidationError, match="manages its own future-horizon labels"):
        validate_model_block(
            {
                "kind": "tsfresh_extrema_feature_discovery",
                "params": {
                    "window_size": 8,
                    "label_horizon": 3,
                },
                "target": {"kind": "forward_return", "horizon": 3},
                "split": {"method": "walk_forward", "train_size": 32, "test_size": 8},
            }
        )


def test_validate_model_block_rejects_tsfresh_export_without_path() -> None:
    with pytest.raises(ConfigValidationError, match="export_dataset_path must be provided"):
        validate_model_block(
            {
                "kind": "tsfresh_extrema_feature_discovery",
                "params": {
                    "window_size": 8,
                    "label_horizon": 3,
                    "export_feature_dataset": True,
                },
                "split": {"method": "walk_forward", "train_size": 32, "test_size": 8},
            }
        )


def test_validate_model_block_rejects_invalid_kind_to_fc_parameters_shape() -> None:
    with pytest.raises(ConfigValidationError, match="kind_to_fc_parameters values must be mappings"):
        validate_model_block(
            {
                "kind": "tsfresh_extrema_feature_discovery",
                "params": {
                    "window_size": 8,
                    "label_horizon": 3,
                    "kind_to_fc_parameters": {
                        "close": ["mean"],
                    },
                },
                "split": {"method": "walk_forward", "train_size": 32, "test_size": 8},
            }
        )


def test_validate_model_block_rejects_invalid_include_raw_ohlcv_type() -> None:
    with pytest.raises(ConfigValidationError, match="include_raw_ohlcv must be boolean"):
        validate_model_block(
            {
                "kind": "tsfresh_extrema_feature_discovery",
                "params": {
                    "window_size": 8,
                    "label_horizon": 3,
                    "include_raw_ohlcv": "yes",
                },
                "split": {"method": "walk_forward", "train_size": 32, "test_size": 8},
            }
        )


def test_tsfresh_source_feature_resolution_uses_broad_numeric_fallback() -> None:
    df = _discovery_frame()
    df["swing_raw_local_high"] = 1.0
    cols = _resolve_source_feature_columns(
        df,
        model_cfg={"kind": "tsfresh_extrema_feature_discovery"},
        protected_cols={"open", "high", "low", "close", "volume"},
    )

    assert "close_logret" in cols
    assert "vol_rolling_4" in cols
    assert "osc" in cols
    assert "open" not in cols
    assert "high" not in cols
    assert "swing_raw_local_high" not in cols


def test_train_tsfresh_extrema_discovery_runs_per_fold_and_returns_augmented_research_frame(
    monkeypatch,
) -> None:
    df = _discovery_frame()
    source_df = df.copy(deep=True)
    calls = {
        "select_features": 0,
        "calculate_relevance_table": 0,
    }
    captured: dict[str, object] = {}

    def fake_extract_features(
        long_frame: pd.DataFrame,
        *,
        column_id: str,
        column_sort: str,
        column_kind: str,
        column_value: str,
        default_fc_parameters,
        kind_to_fc_parameters=None,
        **_: object,
    ) -> pd.DataFrame:
        captured["default_fc_parameters"] = default_fc_parameters
        captured["kind_to_fc_parameters"] = kind_to_fc_parameters
        captured["observed_kinds"] = sorted(set(long_frame[column_kind].astype(str)))
        rows: list[dict[str, float]] = []
        ids: list[int] = []
        grouped = long_frame.sort_values([column_id, column_kind, column_sort]).groupby(column_id)
        for sample_id, group in grouped:
            row: dict[str, float] = {}
            for kind, kind_group in group.groupby(column_kind):
                values = pd.to_numeric(kind_group[column_value], errors="coerce").astype(float)
                row[f"{kind}__mean"] = float(values.mean())
                row[f"{kind}__last"] = float(values.iloc[-1])
            ids.append(int(sample_id))
            rows.append(row)
        return pd.DataFrame(rows, index=ids).sort_index()

    def fake_select_features(
        X: pd.DataFrame,
        y: pd.Series,
        **_: object,
    ) -> pd.DataFrame:
        del y
        calls["select_features"] += 1
        selected = [col for col in X.columns if col.endswith("__last")][:2]
        return X.loc[:, selected]

    def fake_calculate_relevance_table(
        X: pd.DataFrame,
        y: pd.Series,
        **_: object,
    ) -> pd.DataFrame:
        del y
        calls["calculate_relevance_table"] += 1
        rows = []
        for idx, feature in enumerate(X.columns):
            selected = str(feature).endswith("__last")
            rows.append(
                {
                    "feature": str(feature),
                    "p_value_0": 0.30 + idx * 0.01,
                    "p_value_1": 0.01 + idx * 0.001 if selected else 0.35 + idx * 0.01,
                    "p_value_2": 0.02 + idx * 0.001 if selected else 0.40 + idx * 0.01,
                    "relevant_0": False,
                    "relevant_1": selected,
                    "relevant_2": selected,
                }
            )
        return pd.DataFrame(rows)

    monkeypatch.setattr(
        "src.experiments.support.tsfresh_extrema_feature_discovery._load_tsfresh_bindings",
        lambda: {
            "extract_features": fake_extract_features,
            "select_features": fake_select_features,
            "calculate_relevance_table": fake_calculate_relevance_table,
            "feature_preset_factories": {
                "minimal": lambda: {"preset": "minimal"},
                "efficient": lambda: {"preset": "efficient"},
                "comprehensive": lambda: {"preset": "comprehensive"},
            },
            "version": "test-double",
        },
    )

    out, model, meta = train_tsfresh_extrema_feature_discovery(
        df,
        {
            "kind": "tsfresh_extrema_feature_discovery",
            "feature_cols": ["close_logret", "vol_rolling_4", "osc"],
            "params": {
                "high_col": "high",
                "low_col": "low",
                "window_size": 6,
                "label_horizon": 3,
                "feature_preset": "comprehensive",
                "include_raw_ohlcv": True,
                "kind_to_fc_parameters": {
                    "osc": {
                        "quantile": [{"q": 0.1}, {"q": 0.9}],
                    }
                },
                "n_jobs": 1,
                "n_significant": 1,
            },
            "split": {
                "method": "walk_forward",
                "train_size": 18,
                "test_size": 8,
                "step_size": 8,
                "expanding": True,
                "max_folds": 3,
            },
        },
    )

    assert model is None
    pd.testing.assert_frame_equal(out[source_df.columns], source_df)
    assert "close_logret__mean" in out.columns
    assert "osc__last" in out.columns
    assert "tsfresh_extrema_label" in out.columns
    assert "tsfresh_extrema_label_code" in out.columns
    assert "tsfresh_extrema_eligible" in out.columns
    assert meta["feature_selection"]["auto_apply_selected_features"] is False
    assert meta["feature_selection"]["selected_feature_count"] > 0
    assert meta["anti_leakage"]["feature_window_uses_future"] is False
    assert meta["anti_leakage"]["label_horizon_excluded_from_feature_windows"] is True
    assert calls["select_features"] == meta["n_folds"]
    assert calls["calculate_relevance_table"] == meta["n_folds"]
    assert meta["feature_importance"]["available"] is True
    assert meta["feature_selection"]["selected_feature_details"]
    assert meta["feature_dataset"]["available"] is True
    assert meta["feature_dataset"]["feature_count"] >= 1
    assert all(
        row["selection_count"] >= 1
        for row in meta["feature_selection"]["selected_feature_details"]
    )
    assert meta["feature_selection"]["feature_preset"] == "comprehensive"
    assert meta["feature_selection"]["include_raw_ohlcv"] is True
    assert meta["feature_selection"]["configured_custom_kinds"] == ["osc"]
    assert meta["feature_selection"]["extracted_feature_details"]
    assert isinstance(meta["feature_selection"]["fold_feature_cleaning"], list)
    assert captured["kind_to_fc_parameters"] == {"osc": {"quantile": [{"q": 0.1}, {"q": 0.9}]}}
    assert set(["open", "high", "low", "close", "volume"]).issubset(set(captured["observed_kinds"]))


def test_model_diagnostic_artifacts_write_selected_feature_files(tmp_path) -> None:
    _, artifact_paths = artifacts_mod._write_model_diagnostic_artifacts(
        run_dir=tmp_path,
        model_meta={
            "feature_importance": {
                "top_features": [
                    {
                        "feature": "osc__last",
                        "mean_importance": 2.0,
                        "rank": 1,
                    }
                ]
            },
            "feature_selection": {
                "extracted_feature_details": [
                    {
                        "feature": "osc__last",
                        "source_kind": "osc",
                        "calculator": "last",
                    }
                ],
                "selected_feature_details": [
                    {
                        "feature": "osc__last",
                        "selection_count": 2,
                        "selection_rate": 1.0,
                        "mean_importance": 2.0,
                        "mean_min_p_value": 0.01,
                        "mean_rank": 1.0,
                        "best_rank": 1,
                        "rank": 1,
                    }
                ],
                "dropped_feature_details": [
                    {
                        "feature": "osc__mean",
                        "source_kind": "osc",
                        "calculator": "mean",
                        "drop_reason": "constant_in_train",
                        "drop_count": 1,
                        "drop_rate": 1.0,
                        "folds": "0",
                    }
                ],
                "fold_feature_cleaning": [
                    {
                        "fold": 0,
                        "raw_feature_count": 2,
                        "dropped_all_nan_count": 0,
                        "dropped_constant_count": 1,
                        "dropped_all_nan_features": [],
                        "dropped_constant_features": ["osc__mean"],
                        "dropped_still_nan_features": [],
                    }
                ],
            },
            "folds": [
                {
                    "fold": 0,
                    "selected_features": [
                        {
                            "feature": "osc__last",
                            "rank": 1,
                            "importance": 2.0,
                            "min_p_value": 0.01,
                        }
                    ],
                }
            ],
        },
    )

    assert artifact_paths["selected_features"].endswith("selected_features.csv")
    assert artifact_paths["fold_selected_features"].endswith("fold_selected_features.csv")
    assert artifact_paths["extracted_features"].endswith("extracted_features.csv")
    assert artifact_paths["dropped_features"].endswith("dropped_features.csv")
    assert artifact_paths["fold_feature_cleaning"].endswith("fold_feature_cleaning.csv")
    assert (tmp_path / "selected_features.csv").exists()
    assert (tmp_path / "fold_selected_features.csv").exists()
    assert (tmp_path / "extracted_features.csv").exists()
    assert (tmp_path / "dropped_features.csv").exists()
    assert (tmp_path / "fold_feature_cleaning.csv").exists()


def test_tsfresh_feature_dataset_artifacts_write_run_copy_and_processed_export(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [1.0, 2.0, 3.0, 4.0],
            "high": [1.1, 2.1, 3.1, 4.1],
            "low": [0.9, 1.9, 2.9, 3.9],
            "close": [1.0, 2.0, 3.0, 4.0],
            "volume": [10.0, 11.0, 12.0, 13.0],
            "osc__mean": [np.nan, 0.1, 0.2, np.nan],
            "osc__last": [np.nan, 0.2, 0.3, np.nan],
            "tsfresh_extrema_label": [pd.NA, "local_top", "neither", pd.NA],
            "tsfresh_extrema_label_code": [np.nan, 1.0, 0.0, np.nan],
            "tsfresh_extrema_eligible": [False, True, True, False],
        },
        index=idx,
    )

    artifact_paths = artifacts_mod._write_tsfresh_feature_dataset_artifacts(
        run_dir=tmp_path / "run",
        data=frame,
        model_meta={
            "feature_dataset": {
                "available": True,
                "export_enabled": True,
                "export_dataset_path": "data/proccesed/tsfrash/asset_datetime.csv",
                "feature_name_prefixes": ["osc"],
                "label_col": "tsfresh_extrema_label",
                "label_code_col": "tsfresh_extrema_label_code",
                "eligible_col": "tsfresh_extrema_eligible",
            }
        },
    )

    assert artifact_paths["tsfresh_feature_dataset"] == "tsfresh_feature_dataset.csv"
    assert (tmp_path / "run" / "tsfresh_feature_dataset.csv").exists()
    assert (tmp_path / "data" / "proccesed" / "tsfrash" / "asset_datetime.csv").exists()
