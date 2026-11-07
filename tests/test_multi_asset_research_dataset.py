from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.research.dataset as dataset_module
from src.research import (
    PanelResearchDataset,
    PredictionIneligibilityReason,
    ResearchDatasetError,
    ResearchSegment,
    ResearchSegmentPurpose,
    SegmentBoundary,
    compute_research_dataset_fingerprint,
    deterministic_json_dumps,
    validate_research_dataset,
)
from src.src_data.research_roles import EvidenceRole


ASSETS = ("US100", "XAUUSD", "EURUSD")
SOURCE_HASH = "a" * 64


def _frame() -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01T10:00:00Z", periods=9, freq="30min")
    rows: list[dict[str, object]] = []
    for timestamp_position, timestamp in enumerate(timestamps):
        for asset_position, asset_id in enumerate(ASSETS):
            if timestamp_position == 4 and asset_id == "EURUSD":
                continue
            eligible = timestamp_position >= 5
            reason: str | None = (
                None
                if eligible
                else PredictionIneligibilityReason.OUTSIDE_SCREENING_SEGMENT.value
            )
            feature_fast = float(timestamp_position + asset_position / 10.0)
            if timestamp_position == 0:
                feature_fast = np.nan
                reason = PredictionIneligibilityReason.FEATURE_WARMUP.value
            target = float((timestamp_position + asset_position) % 2)
            if timestamp_position == 8 and asset_id == "EURUSD":
                target = np.nan
                eligible = False
                reason = PredictionIneligibilityReason.MISSING_TARGET.value
            rows.append(
                {
                    "timestamp": timestamp,
                    "asset_id": asset_id,
                    "feature_fast": feature_fast,
                    "feature_slow": float(timestamp_position - asset_position / 10.0),
                    "target": target,
                    "prediction_eligible": eligible,
                    "prediction_ineligibility_reason": reason,
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["timestamp", "asset_id"], kind="mergesort")
        .reset_index(drop=True)
    )


def _segments() -> tuple[ResearchSegment, ...]:
    timestamps = pd.date_range("2026-01-01T10:00:00Z", periods=9, freq="30min")
    # Deliberately supplied out of order; the metadata contract canonicalizes them.
    return (
        ResearchSegment(
            segment_id="discovery-screen",
            purpose=ResearchSegmentPurpose.SCREENING,
            start_timestamp=timestamps[5].isoformat(),
            end_timestamp=timestamps[8].isoformat(),
        ),
        ResearchSegment(
            segment_id="discovery-train",
            purpose=ResearchSegmentPurpose.TRAINING,
            start_timestamp=timestamps[0].isoformat(),
            end_timestamp=timestamps[2].isoformat(),
        ),
        ResearchSegment(
            segment_id="discovery-tune",
            purpose=ResearchSegmentPurpose.TUNING,
            start_timestamp=timestamps[3].isoformat(),
            end_timestamp=timestamps[4].isoformat(),
        ),
    )


def _metadata(frame: pd.DataFrame | None = None) -> PanelResearchDataset:
    supplied = _frame() if frame is None else frame
    return PanelResearchDataset(
        dataset_id="synthetic-panel-r1-v1",
        asset_ids=("XAUUSD", "EURUSD", "US100"),
        feature_names=("feature_fast", "feature_slow"),
        feature_set_reference="src.features.registry:synthetic-r1-v1",
        target_name="forward_return",
        target_column="target",
        target_specification_reference="src.targets.registry:forward_return#horizon=2",
        target_horizon_bars=2,
        dataset_fingerprint=compute_research_dataset_fingerprint(supplied),
        source_snapshot_fingerprints={
            "snapshot:synthetic-panel-source-v1": SOURCE_HASH,
        },
        evidence_role=EvidenceRole.DISCOVERY,
        timezone="UTC",
        sample_start_timestamp=supplied["timestamp"].iloc[0].isoformat(),
        sample_end_timestamp=supplied["timestamp"].iloc[-1].isoformat(),
        segments=_segments(),
        transformation_metadata={
            "feature_owner": "src.features",
            "target_owner": "src.targets",
            "missing_value_policy": "preserve",
        },
    )


def test_valid_multi_asset_dataset_has_portable_auditable_contract() -> None:
    frame = _frame()
    metadata = _metadata(frame)

    report = validate_research_dataset(frame, metadata)

    assert metadata.asset_ids == ("EURUSD", "US100", "XAUUSD")
    assert tuple(segment.purpose for segment in metadata.segments) == (
        ResearchSegmentPurpose.TRAINING,
        ResearchSegmentPurpose.TUNING,
        ResearchSegmentPurpose.SCREENING,
    )
    assert metadata.target_horizon_bars == 2
    assert metadata.source_snapshot_fingerprints == {
        "snapshot:synthetic-panel-source-v1": SOURCE_HASH,
    }
    assert report.row_count == 26
    assert report.timestamp_count == 9
    assert report.asset_count == 3
    assert report.eligible_prediction_rows == 11
    assert report.ineligible_prediction_rows == 15
    assert report.dataset_fingerprint["sha256"] == metadata.dataset_fingerprint["sha256"]


def test_row_identity_must_be_unique_and_canonically_sorted() -> None:
    frame = _frame()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ResearchDatasetError, match=r"duplicate \(timestamp, asset_id\)"):
        validate_research_dataset(duplicated, _metadata(frame))

    unsorted = frame.iloc[[1, 0, *range(2, len(frame))]].reset_index(drop=True)
    with pytest.raises(ResearchDatasetError, match="sorted by timestamp then asset_id"):
        validate_research_dataset(unsorted, _metadata(unsorted))


def test_asset_identity_is_framework_owned_and_explicit() -> None:
    frame = _frame()
    with pytest.raises(ResearchDatasetError, match="only letters"):
        replace(_metadata(frame), asset_ids=("EURUSD", "invalid asset", "XAUUSD"))

    invalid = frame.copy()
    invalid.loc[0, "asset_id"] = "not a canonical asset"
    with pytest.raises(ResearchDatasetError, match="only letters"):
        validate_research_dataset(invalid, _metadata(invalid))

    missing = frame.copy()
    missing.loc[0, "asset_id"] = None
    with pytest.raises(ResearchDatasetError, match="asset_id cannot contain missing"):
        validate_research_dataset(missing, _metadata(frame))

    undeclared = frame.copy()
    undeclared.loc[undeclared["asset_id"] == "US100", "asset_id"] = "BTCUSD"
    with pytest.raises(ResearchDatasetError, match="asset universe"):
        validate_research_dataset(undeclared, _metadata(undeclared))


def test_timezone_is_explicit_and_never_silently_coerced() -> None:
    frame = _frame()
    with pytest.raises(ResearchDatasetError, match="valid IANA timezone"):
        replace(_metadata(frame), timezone="local-machine-time")

    naive = frame.copy()
    naive["timestamp"] = naive["timestamp"].dt.tz_localize(None)
    with pytest.raises(ResearchDatasetError, match="timezone-aware"):
        validate_research_dataset(naive, _metadata(frame))

    with pytest.raises(ResearchDatasetError, match="does not match metadata timezone"):
        validate_research_dataset(frame, replace(_metadata(frame), timezone="Europe/Athens"))


def test_features_and_target_must_match_declared_framework_outputs() -> None:
    frame = _frame()
    missing_feature = frame.drop(columns=["feature_slow"])
    with pytest.raises(ResearchDatasetError, match="columns mismatch"):
        validate_research_dataset(missing_feature, _metadata(frame))

    unexpected = frame.assign(backend_indicator=1.0)
    with pytest.raises(ResearchDatasetError, match="backend_indicator"):
        validate_research_dataset(unexpected, _metadata(frame))

    with pytest.raises(ResearchDatasetError, match="cannot also be declared as a feature"):
        replace(_metadata(frame), target_column="feature_fast")


def test_target_horizon_and_fingerprint_fail_closed() -> None:
    frame = _frame()
    with pytest.raises(ResearchDatasetError, match="target_horizon_bars"):
        replace(_metadata(frame), target_horizon_bars=0)

    changed = frame.copy()
    changed.loc[changed.index[-2], "feature_slow"] += 0.25
    with pytest.raises(ResearchDatasetError, match="fingerprint"):
        validate_research_dataset(changed, _metadata(frame))


def test_metadata_round_trip_is_strict_and_deterministic() -> None:
    metadata = _metadata()
    rendered = deterministic_json_dumps(metadata)
    restored = PanelResearchDataset.from_dict(json.loads(rendered))

    assert restored == metadata
    assert deterministic_json_dumps(restored) == rendered
    assert restored.to_dict()["row_identity"] == ["timestamp", "asset_id"]

    invalid = restored.to_dict()
    invalid["row_identity"] = ["timestamp", "instrument"]
    with pytest.raises(ResearchDatasetError, match="row_identity"):
        PanelResearchDataset.from_dict(invalid)


def test_segments_reject_reversed_overlap_and_out_of_bounds_ranges() -> None:
    frame = _frame()
    timestamps = frame["timestamp"].drop_duplicates().reset_index(drop=True)
    with pytest.raises(ResearchDatasetError, match="reversed"):
        ResearchSegment(
            segment_id="reversed",
            purpose=ResearchSegmentPurpose.TRAINING,
            start_timestamp=timestamps[2].isoformat(),
            end_timestamp=timestamps[1].isoformat(),
        )

    overlapping = (
        ResearchSegment(
            "train",
            ResearchSegmentPurpose.TRAINING,
            timestamps[0].isoformat(),
            timestamps[3].isoformat(),
        ),
        ResearchSegment(
            "tune",
            ResearchSegmentPurpose.TUNING,
            timestamps[3].isoformat(),
            timestamps[4].isoformat(),
        ),
        ResearchSegment(
            "screen",
            ResearchSegmentPurpose.SCREENING,
            timestamps[5].isoformat(),
            timestamps[8].isoformat(),
        ),
    )
    with pytest.raises(ResearchDatasetError, match="overlap"):
        replace(_metadata(frame), segments=overlapping)

    outside = replace(
        _segments()[1],
        start_timestamp="2025-12-31T23:30:00+00:00",
    )
    with pytest.raises(ResearchDatasetError, match="outside dataset"):
        replace(_metadata(frame), segments=(outside, _segments()[2], _segments()[0]))


def test_segment_names_and_test_semantics_cannot_escalate_evidence() -> None:
    frame = _frame()
    screening = ResearchSegment(
        segment_id="test",
        purpose=ResearchSegmentPurpose.SCREENING,
        start_timestamp=frame["timestamp"].drop_duplicates().iloc[5].isoformat(),
        end_timestamp=frame["timestamp"].drop_duplicates().iloc[8].isoformat(),
    )
    assert screening.evidence_role is EvidenceRole.DISCOVERY
    assert screening.purpose.evidence_role is EvidenceRole.DISCOVERY

    with pytest.raises(ResearchDatasetError, match="DISCOVERY-only"):
        replace(
            _metadata(frame),
            evidence_role=EvidenceRole.PROSPECTIVE_FINAL,
        )

    validation_metadata = replace(
        _metadata(frame),
        evidence_role=EvidenceRole.VALIDATION,
        segments=(),
    )
    assert validation_metadata.evidence_role is EvidenceRole.VALIDATION
    assert validation_metadata.segments == ()


def test_missing_observation_remains_absent_and_is_reported() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    report = validate_research_dataset(frame, _metadata(frame))

    missing_identity = (
        pd.Timestamp("2026-01-01T12:00:00Z"),
        "EURUSD",
    )
    identities = set(zip(frame["timestamp"], frame["asset_id"]))
    assert missing_identity not in identities
    assert report.possible_row_identities == 27
    assert report.observed_row_identities == 26
    assert report.missing_observation_count == 1
    pd.testing.assert_frame_equal(frame, original)


def test_feature_warmup_is_preserved_and_cannot_be_prediction_eligible() -> None:
    frame = _frame()
    original_missing = frame["feature_fast"].isna().copy()
    validate_research_dataset(frame, _metadata(frame))

    assert frame["feature_fast"].isna().equals(original_missing)
    assert not frame.loc[original_missing, "prediction_eligible"].any()
    assert set(
        frame.loc[original_missing, "prediction_ineligibility_reason"]
    ) == {PredictionIneligibilityReason.FEATURE_WARMUP.value}

    leaked = frame.copy()
    leaked.loc[leaked.index[0], "prediction_eligible"] = True
    leaked.loc[leaked.index[0], "prediction_ineligibility_reason"] = None
    with pytest.raises(ResearchDatasetError, match="SCREENING segment"):
        validate_research_dataset(leaked, _metadata(leaked))


def test_prediction_eligibility_requires_explicit_finite_rows_and_reasons() -> None:
    frame = _frame()
    missing_reason = frame.copy()
    ineligible_index = missing_reason.index[3]
    missing_reason.loc[ineligible_index, "prediction_ineligibility_reason"] = None
    with pytest.raises(ResearchDatasetError, match="require an explicit reason"):
        validate_research_dataset(missing_reason, _metadata(missing_reason))

    infinite = frame.copy()
    infinite.loc[infinite.index[-4], "feature_slow"] = np.inf
    with pytest.raises(ResearchDatasetError, match="cannot contain infinity"):
        validate_research_dataset(infinite, _metadata(infinite))


def test_left_closed_right_open_boundary_is_explicit() -> None:
    timestamps = pd.date_range("2026-01-01T10:00:00Z", periods=3, freq="30min")
    segment = ResearchSegment(
        segment_id="explicit-boundary",
        purpose=ResearchSegmentPurpose.TRAINING,
        start_timestamp=timestamps[0].isoformat(),
        end_timestamp=timestamps[2].isoformat(),
        boundary=SegmentBoundary.LEFT_CLOSED_RIGHT_OPEN,
    )
    membership = segment.contains(pd.Series(timestamps))
    assert membership.tolist() == [True, True, False]


def test_r1_contract_has_no_external_backend_dependency() -> None:
    source_path = Path(dataset_module.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(
                alias.name.split(".", maxsplit=1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", maxsplit=1)[0])

    assert imported_roots.isdisjoint(
        {
            "qlib",
            "mlflow",
            "duckdb",
            "skfolio",
            "nautilus_trader",
            "vectorbt",
            "pybroker",
        }
    )
