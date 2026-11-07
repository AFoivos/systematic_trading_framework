from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.time_splits import build_time_splits
import src.experiments.support.trial0041_locked_confirmation as locked_confirmation
from src.experiments.support.trial0041_alpha_lab import LabContractError
from src.experiments.support.trial0041_locked_confirmation import (
    ADDED_COLUMNS,
    FULL_FOLD_COUNT,
    LOCKED_FOLD_START,
    ROBUSTNESS_SCENARIOS,
    assert_locked_oos_frame,
    build_confirmation_config,
    config_paths,
    confirmation_specs,
    create_manifest,
    generate_configs,
    locked_fold_indexes,
    validate_configs,
    verify_manifest,
)


def _generate(tmp_path):
    config_dir = tmp_path / "07_locked_confirmation"
    manifest = tmp_path / "reports" / "locked_confirmation_manifest.json"
    reports = tmp_path / "locked_reports"
    validation = generate_configs(config_dir=config_dir, manifest_path=manifest)
    assert (validation["status"] == "valid").all()
    return config_dir, manifest, reports


def _raw_configs(config_dir):
    return [yaml.safe_load(path.read_text(encoding="utf-8")) for path in config_paths(config_dir=config_dir)]


def test_confirmation_generation_has_exactly_seven_deterministic_configs(tmp_path) -> None:
    config_dir, manifest, _ = _generate(tmp_path)
    paths = config_paths(config_dir=config_dir)
    assert len(paths) == 7
    assert {path.name for path in config_dir.glob("*.yaml")} == {path.name for path in paths}
    first_hashes = [sha256(path.read_bytes()).hexdigest() for path in paths]
    generate_configs(config_dir=config_dir, manifest_path=manifest)
    assert [sha256(path.read_bytes()).hexdigest() for path in paths] == first_hashes


def test_confirmation_configs_preserve_frozen_model_target_signal_and_split_contract(tmp_path) -> None:
    config_dir, _, _ = _generate(tmp_path)
    configs = _raw_configs(config_dir)
    baseline = configs[0]
    for cfg in configs:
        assert cfg["model"]["kind"] == baseline["model"]["kind"] == "lightgbm_regressor"
        assert cfg["model"]["params"] == baseline["model"]["params"]
        assert cfg["model"]["target"] == baseline["model"]["target"]
        assert cfg["model"]["split"] == baseline["model"]["split"]
        assert cfg["model"]["split"]["max_folds"] == FULL_FOLD_COUNT
        assert cfg["signals"] == baseline["signals"]
        assert cfg["backtest"] == baseline["backtest"]
        assert cfg["backtest"]["allow_short"] is False
        assert cfg["risk"] == baseline["risk"]
        assert cfg["runtime"] == baseline["runtime"]
        metadata = cfg["research_metadata"]
        assert metadata["phase"] == "locked"
        assert metadata["evaluation_era"] == "folds_10_to_16_locked"
        assert metadata["thresholds_frozen"] is True
        assert metadata["model_params_frozen"] is True
        assert metadata["feature_selection_frozen"] is True
        assert metadata["no_holdout_tuning"] is True


def test_confirmation_feature_union_denylist_and_shifted_robust_z(tmp_path) -> None:
    config_dir, _, _ = _generate(tmp_path)
    baseline_cols = build_confirmation_config(confirmation_specs()[0])["model"]["feature_cols"]
    for spec, cfg in zip(confirmation_specs(), _raw_configs(config_dir), strict=True):
        expected = baseline_cols + [ADDED_COLUMNS[addition] for addition in spec.additions]
        assert cfg["model"]["feature_cols"] == expected
        assert len(expected) == len(set(expected))
        assert not any(token in col.lower() for col in expected for token in ("target_", "pred_", "realized", "future", "barrier"))
    robust_cfg = _raw_configs(config_dir)[3]
    volatility = next(step for step in robust_cfg["features"] if step["step"] == "volatility")
    assert volatility["normalizations"]["robust_zscore"]["params"]["shift_stats"] is True
    combined = _raw_configs(config_dir)[-1]
    vwap = next(step for step in combined["features"] if step["step"] == "vwap")
    assert vwap["transforms"]["ratio"]["items"][0]["output_col"] == "close_over_vwap_48"


def test_locked_fold_range_and_oos_marker_contract() -> None:
    split_cfg = {"train_size": 35_040, "test_size": 4_380, "step_size": 4_380, "expanding": True, "max_folds": FULL_FOLD_COUNT, "purge_bars": 24, "embargo_bars": 24}
    splits = build_time_splits(method="purged", n_samples=35_040 + FULL_FOLD_COUNT * 4_380, split_cfg=split_cfg, target_horizon=24)
    locked = locked_fold_indexes(splits)
    assert [split.fold for split in splits[LOCKED_FOLD_START:]] == list(range(10, 17))
    assert len(locked) == 7 * 4_380
    frame = pd.DataFrame(index=pd.date_range("2020-01-01", periods=35_040 + FULL_FOLD_COUNT * 4_380, freq="30min"))
    frame["pred_is_oos"] = False
    all_test = np.concatenate([split.test_idx for split in splits])
    frame.iloc[all_test, frame.columns.get_loc("pred_is_oos")] = True
    frame["pred_ret"] = np.nan
    frame.iloc[all_test, frame.columns.get_loc("pred_ret")] = 0.0
    assert np.array_equal(assert_locked_oos_frame(frame, splits=splits, oos_col="pred_is_oos", prediction_col="pred_ret"), locked)
    frame.iloc[locked[0], frame.columns.get_loc("pred_is_oos")] = False
    with pytest.raises(LabContractError, match="OOS marker"):
        assert_locked_oos_frame(frame, splits=splits, oos_col="pred_is_oos", prediction_col="pred_ret")


def test_manifest_validates_hashes_and_refuses_post_freeze_mutation(tmp_path) -> None:
    config_dir, manifest, reports = _generate(tmp_path)
    payload = create_manifest(
        config_dir=config_dir,
        manifest_path=manifest,
        reports_dir=reports,
        dataset_fingerprint={"file_sha256": "dataset", "dataframe_fingerprint": "frame"},
        git_provenance={"git_commit": "test", "git_status_porcelain": [], "diff_sha256": "clean"},
    )
    assert len(payload["configs"]) == 7
    verify_manifest(config_dir=config_dir, manifest_path=manifest)
    first = config_paths(config_dir=config_dir)[0]
    first.write_text(first.read_text(encoding="utf-8") + "# mutation\n", encoding="utf-8")
    with pytest.raises(LabContractError, match="hash mismatch"):
        verify_manifest(config_dir=config_dir, manifest_path=manifest)
    with pytest.raises(LabContractError, match="refusing config mutation"):
        generate_configs(config_dir=config_dir, manifest_path=manifest)


def test_mandatory_robustness_scenarios_are_exact() -> None:
    assert ROBUSTNESS_SCENARIOS == (
        ("cost", "cost_x1", 1.0),
        ("cost", "cost_x3", 3.0),
        ("cost", "cost_x5", 5.0),
        ("entry_delay", "delay_1_bar", 1),
        ("entry_delay", "delay_2_bars", 2),
    )


def test_git_provenance_uses_the_host_handoff_when_git_is_unavailable(tmp_path, monkeypatch) -> None:
    handoff = tmp_path / "locked_confirmation_git_provenance.json"
    expected = {"git_commit": "abc123", "git_status_porcelain": [" M src/module.py"], "diff_sha256": "f" * 64}
    handoff.write_text(json.dumps(expected), encoding="utf-8")
    monkeypatch.setattr(locked_confirmation, "HOST_GIT_PROVENANCE_PATH", handoff)

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(locked_confirmation.subprocess, "run", unavailable)
    assert locked_confirmation._git_provenance() == expected


def test_markdown_table_does_not_require_the_optional_tabulate_dependency() -> None:
    rendered = locked_confirmation._markdown_table(pd.DataFrame({"label": ["A|B"], "value": [1.25]}))
    assert rendered.splitlines() == ["| label | value |", "| --- | --- |", "| A\\|B | 1.25 |"]
