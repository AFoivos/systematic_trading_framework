from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.research import (
    CandidateStatus,
    CrossSectionalDiagnosticPolicy,
    DiscoveryArtifactWriter,
    DiscoverySpecification,
    EligibilityPolicy,
    EvidenceReference,
    EvidenceStage,
    MetricPreference,
    MinimumDataRequirements,
    MultiAssetInputError,
    MultiAssetParameterMapping,
    MultiAssetPredictionRecord,
    MultiAssetPreprocessingPolicy,
    MultiAssetResearchMode,
    MultiAssetResourceLimitError,
    MultiAssetResourcePolicy,
    MultiAssetSearchExecutor,
    PanelResearchDataset,
    ParameterKind,
    ParameterSpec,
    PredictionIneligibilityReason,
    ResearchContractError,
    ResearchHypothesis,
    ResearchSegment,
    ResearchSegmentPurpose,
    SearchSpace,
    SelectionMetricBasis,
    SelectionPolicy,
    TrialStatus,
    compute_cross_sectional_diagnostics,
    compute_research_dataset_fingerprint,
    run_discovery,
)
from src.research.run import SelectionDirection
from src.src_data.research_roles import EvidenceRole


ASSETS = ("ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D", "ASSET_E")
CONFIG_HASH = "b" * 64
SOURCE_HASH = "c" * 64
STARTED_AT = "2026-08-15T08:00:00+00:00"
COMPLETED_AT = "2026-08-15T08:01:00+00:00"


def _frame(*, screening_extreme: bool = False) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=50, freq="30min")
    rows: list[dict[str, object]] = []
    for time_position, timestamp in enumerate(timestamps):
        for asset_position, asset_id in enumerate(ASSETS):
            if (time_position, asset_id) in {
                (38, "ASSET_E"),
                (42, "ASSET_E"),
                (45, "ASSET_C"),
                (45, "ASSET_D"),
                (45, "ASSET_E"),
            }:
                continue
            time_component = float(np.sin(time_position / 3.0))
            feature_signal = float(asset_position * 1.5 + time_component)
            if screening_extreme and time_position == 49 and asset_id == "ASSET_E":
                feature_signal = 1_000_000.0
            feature_noise = float(
                np.cos(time_position / 5.0 + asset_position * 0.4)
            )
            target = float(0.8 * feature_signal + 0.05 * feature_noise)
            eligible = time_position >= 36
            rows.append(
                {
                    "timestamp": timestamp,
                    "asset_id": asset_id,
                    "feature_signal": feature_signal,
                    "feature_noise": feature_noise,
                    "target": target,
                    "prediction_eligible": eligible,
                    "prediction_ineligibility_reason": (
                        None
                        if eligible
                        else PredictionIneligibilityReason.OUTSIDE_SCREENING_SEGMENT.value
                    ),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["timestamp", "asset_id"], kind="mergesort")
        .reset_index(drop=True)
    )


def _segments() -> tuple[ResearchSegment, ...]:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=50, freq="30min")
    return (
        ResearchSegment(
            segment_id="r2-training",
            purpose=ResearchSegmentPurpose.TRAINING,
            start_timestamp=timestamps[0].isoformat(),
            end_timestamp=timestamps[25].isoformat(),
        ),
        ResearchSegment(
            segment_id="r2-tuning",
            purpose=ResearchSegmentPurpose.TUNING,
            start_timestamp=timestamps[26].isoformat(),
            end_timestamp=timestamps[35].isoformat(),
        ),
        ResearchSegment(
            segment_id="r2-screening",
            purpose=ResearchSegmentPurpose.SCREENING,
            start_timestamp=timestamps[36].isoformat(),
            end_timestamp=timestamps[49].isoformat(),
        ),
    )


def _metadata(frame: pd.DataFrame | None = None) -> PanelResearchDataset:
    supplied = _frame() if frame is None else frame
    return PanelResearchDataset(
        dataset_id="synthetic-panel-r2-v1",
        asset_ids=ASSETS,
        feature_names=("feature_signal", "feature_noise"),
        feature_set_reference="src.features.registry:synthetic-r2-v1",
        target_name="forward_return",
        target_column="target",
        target_specification_reference=(
            "src.targets.registry:forward_return#horizon=2"
        ),
        target_horizon_bars=2,
        dataset_fingerprint=compute_research_dataset_fingerprint(supplied),
        source_snapshot_fingerprints={"snapshot:synthetic-r2": SOURCE_HASH},
        evidence_role=EvidenceRole.DISCOVERY,
        timezone="UTC",
        sample_start_timestamp=supplied["timestamp"].iloc[0].isoformat(),
        sample_end_timestamp=supplied["timestamp"].iloc[-1].isoformat(),
        segments=_segments(),
        transformation_metadata={
            "feature_owner": "src.features",
            "target_owner": "src.targets",
            "fixture": "deterministic_synthetic_only",
        },
    )


def _search_space(*, breadth: bool = False) -> SearchSpace:
    return SearchSpace(
        (
            ParameterSpec(
                name="feature_variant",
                kind=ParameterKind.CATEGORICAL if breadth else ParameterKind.FIXED,
                values=("signal_only", "full") if breadth else ("full",),
            ),
            ParameterSpec(
                name="model_n_estimators",
                kind=ParameterKind.CATEGORICAL if breadth else ParameterKind.FIXED,
                values=(20, 35) if breadth else (35,),
            ),
        )
    )


def _specification(
    metadata: PanelResearchDataset,
    *,
    breadth: bool = False,
) -> DiscoverySpecification:
    return DiscoverySpecification(
        hypothesis_id="hypothesis-multi-asset-r2",
        assets=ASSETS,
        timeframe="30m",
        feature_families=("synthetic_r2_features",),
        target_family="forward_return",
        model_families=("lightgbm_regressor",),
        signal_families=(),
        search_method="multi_asset",
        trial_budget=4 if breadth else 1,
        search_space=_search_space(breadth=breadth),
        selection=SelectionPolicy(
            primary=MetricPreference(
                "mean_rank_correlation", SelectionDirection.MAXIMIZE
            ),
            metric_basis=SelectionMetricBasis.PREDICTION,
            top_k=1,
            tie_breakers=(
                MetricPreference("rmse", SelectionDirection.MINIMIZE),
            ),
        ),
        eligibility=EligibilityPolicy(
            minimum_data=MinimumDataRequirements(
                minimum_observations=200,
                minimum_oos_rows=50,
                minimum_coverage=1.0,
                maximum_missing_rate=0.0,
            ),
            required_checks=(
                "chronological_segments",
                "purge_applied",
                "minimum_cross_sectional_asset_count",
                "screening_only",
                "no_portfolio_semantics",
            ),
        ),
        config_reference="config/research/synthetic-r2.yaml#frozen",
        config_hash=CONFIG_HASH,
        dataset_reference=metadata.dataset_id,
        dataset_fingerprint=metadata.dataset_fingerprint,
        evidence_reference=EvidenceReference(
            stage=EvidenceStage.DEVELOPMENT,
            evidence_role=EvidenceRole.DISCOVERY,
            artifact_reference="snapshots/synthetic-r2/manifest.json",
            sample_reference=metadata.dataset_id,
        ),
        cost_assumptions={},
        validation_method="canonical_experiment",
        random_seed=29,
    )


def _hypothesis() -> ResearchHypothesis:
    return ResearchHypothesis(
        hypothesis_id="hypothesis-multi-asset-r2",
        name="Synthetic multi-asset rank relation",
        thesis="A causal panel feature predicts relative future-target ordering.",
        assets=ASSETS,
        timeframe="30m",
        created_at=STARTED_AT,
        feature_families=("synthetic_r2_features",),
        target_kind="forward_return",
    )


def _executor(
    frame: pd.DataFrame | None = None,
    metadata: PanelResearchDataset | None = None,
    *,
    mode: MultiAssetResearchMode = MultiAssetResearchMode.CROSS_SECTIONAL,
    resources: MultiAssetResourcePolicy | None = None,
    scaler: str = "standard",
) -> MultiAssetSearchExecutor:
    supplied = _frame() if frame is None else frame
    resolved_metadata = _metadata(supplied) if metadata is None else metadata
    return MultiAssetSearchExecutor(
        frame=supplied,
        dataset=resolved_metadata,
        mode=mode,
        diagnostics=CrossSectionalDiagnosticPolicy(
            minimum_assets_per_timestamp=3,
            quantile_fraction=0.4,
            temporal_subperiods=3,
        ),
        parameter_mapping=MultiAssetParameterMapping(
            model_parameters={"model_n_estimators": "n_estimators"},
            feature_set_parameter="feature_variant",
            feature_sets={
                "signal_only": ("feature_signal",),
                "full": ("feature_signal", "feature_noise"),
            },
        ),
        preprocessing=MultiAssetPreprocessingPolicy(scaler=scaler),
        resources=resources
        or MultiAssetResourcePolicy(
            max_trials=8,
            max_assets=10,
            max_model_fits=40,
            max_prediction_records=1_000,
            max_rows=1_000,
            minimum_train_rows=20,
        ),
        base_model_parameters={
            "learning_rate": 0.12,
            "num_leaves": 9,
            "max_depth": 4,
            "min_child_samples": 5,
        },
    )


def test_known_cross_sectional_ordering_and_minimum_asset_not_run() -> None:
    timestamps = pd.date_range("2026-03-01T00:00:00Z", periods=3, freq="30min")
    rows: list[dict[str, object]] = []
    for timestamp in timestamps[:2]:
        for index, asset in enumerate(ASSETS):
            rows.append(
                {
                    "timestamp": timestamp,
                    "asset_id": asset,
                    "prediction": float(index // 2),  # deterministic ties
                    "target": float(index),
                }
            )
    for index, asset in enumerate(ASSETS[:2]):
        rows.append(
            {
                "timestamp": timestamps[2],
                "asset_id": asset,
                "prediction": float(index),
                "target": float(index),
            }
        )
    rows.append(
        {
            "timestamp": timestamps[2],
            "asset_id": "ASSET_C",
            "prediction": np.nan,
            "target": 2.0,
        }
    )

    diagnostics = compute_cross_sectional_diagnostics(
        pd.DataFrame(rows),
        minimum_assets_per_timestamp=3,
        quantile_fraction=0.4,
    )

    assert diagnostics["valid_period_count"] == 2
    assert diagnostics["unavailable_period_count"] == 1
    assert diagnostics["positive_period_count"] == 2
    assert diagnostics["mean_rank_correlation"] == pytest.approx(0.9486832980505138)
    assert diagnostics["periods"][-1]["status"] == "not_run"
    assert diagnostics["periods"][-1]["reason"] == "insufficient_assets"
    assert diagnostics["mean_top_bottom_target_spread"] == pytest.approx(3.0)
    assert diagnostics["quantile_interpretation"].endswith(
        "not_portfolio_return"
    )


def test_cross_sectional_executor_emits_portable_oos_records_and_diagnostics() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    trial = _executor(frame, metadata).execute(
        _specification(metadata), research_run_id="run-multi-asset-r2"
    )[0]

    assert trial.status is TrialStatus.COMPLETED
    assert trial.metrics["oos_prediction_rows"] == 65
    assert trial.metrics["eligible_prediction_rows"] == 65
    assert trial.metrics["oos_coverage"] == 1.0
    assert trial.metrics["valid_rank_period_count"] == 13
    assert trial.metrics["cross_sectional_unavailable_period_count"] == 1
    assert trial.metrics["model_fit_count"] == 1
    assert trial.runtime_metadata["research_mode"] == "cross_sectional"
    assert trial.runtime_metadata["portfolio_interpretation"] is False
    records = trial.runtime_metadata["prediction_records"]
    assert len(records) == 65
    assert len({record["prediction_id"] for record in records}) == 65
    assert all(record["is_oos"] for record in records)
    assert all(record["trained_without_this_row"] for record in records)
    assert all(
        pd.Timestamp(record["model_fit_end_timestamp"])
        < pd.Timestamp(record["timestamp"])
        for record in records
    )
    assert MultiAssetPredictionRecord.from_dict(records[0]).to_dict() == records[0]


def test_per_asset_mode_reports_coverage_metrics_and_missing_observations() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    trial = _executor(
        frame, metadata, mode=MultiAssetResearchMode.PER_ASSET
    ).execute(_specification(metadata), research_run_id="run-per-asset-r2")[0]

    assert trial.status is TrialStatus.COMPLETED
    assert trial.metrics["model_fit_count"] == 5
    diagnostics = {
        row["asset_id"]: row
        for row in trial.runtime_metadata["per_asset_diagnostics"]
    }
    assert set(diagnostics) == set(ASSETS)
    assert all(row["coverage"] == 1.0 for row in diagnostics.values())
    assert all(row["metric_availability"]["pearson"] for row in diagnostics.values())
    assert diagnostics["ASSET_E"]["missing_observation_rows"] == 3
    assert diagnostics["ASSET_C"]["missing_observation_rows"] == 1
    assert sum(row["prediction_rows"] for row in diagnostics.values()) == 65


def test_missing_assets_are_never_densified_or_forward_filled() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    trial = _executor(frame, metadata).execute(
        _specification(metadata), research_run_id="run-missing-assets-r2"
    )[0]
    predicted_identity = {
        (record["timestamp"], record["asset_id"])
        for record in trial.runtime_metadata["prediction_records"]
    }
    missing_timestamp = pd.Timestamp("2026-01-01T19:00:00Z").isoformat()
    assert (missing_timestamp, "ASSET_E") not in predicted_identity
    assert len(predicted_identity) == 65
    period = next(
        row
        for row in trial.runtime_metadata["cross_sectional_diagnostics"]["periods"]
        if row["timestamp"] == missing_timestamp
    )
    assert period["asset_count"] == 4


def test_future_screening_extreme_does_not_change_training_preprocessing_state() -> None:
    base_frame = _frame()
    changed_frame = _frame(screening_extreme=True)
    base_metadata = _metadata(base_frame)
    changed_metadata = _metadata(changed_frame)

    base_trial = _executor(base_frame, base_metadata).execute(
        _specification(base_metadata), research_run_id="run-leakage-r2"
    )[0]
    changed_trial = _executor(changed_frame, changed_metadata).execute(
        _specification(changed_metadata), research_run_id="run-leakage-r2"
    )[0]

    base_fit = base_trial.runtime_metadata["model_fits"][0]
    changed_fit = changed_trial.runtime_metadata["model_fits"][0]
    assert base_fit["training_feature_summary"] == changed_fit[
        "training_feature_summary"
    ]
    assert base_fit["preprocessing"] == changed_fit["preprocessing"]
    assert base_fit["model_fit_end_timestamp"] == changed_fit[
        "model_fit_end_timestamp"
    ]
    assert base_fit["preprocessing"]["train_only"] is True


def test_target_horizon_purge_excludes_unsafe_tuning_tail() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    trial = _executor(frame, metadata).execute(
        _specification(metadata), research_run_id="run-purge-r2"
    )[0]
    fit = trial.runtime_metadata["model_fits"][0]
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=50, freq="30min")

    assert trial.runtime_metadata["purge_bars"] == 2
    assert fit["model_fit_end_timestamp"] == timestamps[33].isoformat()
    assert pd.Timestamp(fit["model_fit_end_timestamp"]) + pd.Timedelta(
        minutes=60
    ) < timestamps[36]
    with pytest.raises(MultiAssetInputError, match="authoritative target horizon"):
        MultiAssetSearchExecutor(
            frame=frame,
            dataset=metadata,
            mode=MultiAssetResearchMode.CROSS_SECTIONAL,
            diagnostics=CrossSectionalDiagnosticPolicy(
                minimum_assets_per_timestamp=3
            ),
            purge_bars=1,
        )


def test_same_dataset_spec_and_seed_are_deterministic() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    specification = _specification(metadata)
    first = _executor(frame, metadata).execute(
        specification, research_run_id="run-deterministic-r2"
    )[0]
    second = _executor(frame, metadata).execute(
        specification, research_run_id="run-deterministic-r2"
    )[0]

    assert first.trial_id == second.trial_id
    assert first.seed == second.seed
    assert first.parameters == second.parameters
    assert first.metrics == second.metrics
    assert [
        row["prediction_id"] for row in first.runtime_metadata["prediction_records"]
    ] == [
        row["prediction_id"] for row in second.runtime_metadata["prediction_records"]
    ]
    assert np.allclose(
        [row["prediction"] for row in first.runtime_metadata["prediction_records"]],
        [row["prediction"] for row in second.runtime_metadata["prediction_records"]],
        rtol=0.0,
        atol=0.0,
    )


def test_finite_phase2_search_breadth_and_resource_preflight() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    trials = _executor(frame, metadata).execute(
        _specification(metadata, breadth=True),
        research_run_id="run-search-breadth-r2",
    )

    assert len(trials) == 4
    assert all(trial.status is TrialStatus.COMPLETED for trial in trials)
    assert all(trial.runtime_metadata["full_search_cardinality"] == 4 for trial in trials)
    assert all(trial.runtime_metadata["planned_model_fits"] == 4 for trial in trials)

    limited = _executor(
        frame,
        metadata,
        resources=MultiAssetResourcePolicy(
            max_trials=8,
            max_assets=10,
            max_model_fits=3,
            max_prediction_records=1_000,
            max_rows=1_000,
            minimum_train_rows=20,
        ),
    )
    with pytest.raises(MultiAssetResourceLimitError, match="before fitting"):
        limited.execute(
            _specification(metadata, breadth=True),
            research_run_id="run-resource-limit-r2",
        )

    invalid_executor = _executor(
        frame,
        metadata,
        resources=MultiAssetResourcePolicy(
            max_trials=8,
            max_assets=10,
            max_model_fits=10,
            max_prediction_records=1_000,
            max_rows=1_000,
            minimum_train_rows=200,
        ),
    )
    invalid = invalid_executor.execute(
        _specification(metadata), research_run_id="run-invalid-model-r2"
    )
    assert len(invalid) == 1
    assert invalid[0].status is TrialStatus.INVALID
    assert "insufficient_training_rows" in invalid[0].failure_reason


def test_discovery_lifecycle_stops_at_pending_canonical_validation_and_persists(
    tmp_path: Path,
) -> None:
    frame = _frame()
    metadata = _metadata(frame)
    specification = _specification(metadata)
    result = run_discovery(
        _hypothesis(),
        specification,
        executor=_executor(frame, metadata),
        research_run_id="run-lifecycle-r2",
        request_id="request-lifecycle-r2",
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
        validate_components=False,
    )

    assert len(result.candidates) == 1
    assert result.candidates[0].status is CandidateStatus.PENDING_CANONICAL_VALIDATION
    assert result.candidates[0].candidate_id.startswith("candidate-")
    assert len(result.validation_requests) == 1
    assert result.validation_requests[0].validation_method == "canonical_experiment"
    manifest = DiscoveryArtifactWriter(tmp_path / "r2-artifacts").write(result)
    trial_payload = json.loads(
        manifest.artifacts["trials"].read_text(encoding="utf-8").splitlines()[0]
    )
    assert len(trial_payload["runtime_metadata"]["prediction_records"]) == 65
    assert not list((tmp_path / "r2-artifacts").glob("*.pkl"))


def test_final_evidence_cannot_be_used_by_r2() -> None:
    frame = _frame()
    metadata = _metadata(frame)
    with pytest.raises(ResearchContractError, match="DISCOVERY-only"):
        replace(metadata, evidence_role=EvidenceRole.PROSPECTIVE_FINAL)

    with pytest.raises(ResearchContractError, match="development/DISCOVERY"):
        replace(
            _specification(metadata),
            evidence_reference=EvidenceReference(
                stage=EvidenceStage.FINAL_HOLDOUT,
                evidence_role=EvidenceRole.PROSPECTIVE_FINAL,
                artifact_reference="final/synthetic-r2/manifest.json",
                sample_reference=metadata.dataset_id,
            ),
        )


def test_r2_import_boundary_has_no_external_research_or_portfolio_frameworks() -> None:
    module_path = Path("src/research/multi_asset.py")
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(
        {"qlib", "mlflow", "skfolio", "nautilus_trader", "nautilustrader"}
    )
