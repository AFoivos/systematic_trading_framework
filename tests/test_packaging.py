from __future__ import annotations

from email.parser import Parser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory):
    work = tmp_path_factory.mktemp("library-wheel")
    source = work / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, source / name)
    shutil.copytree(ROOT / "src/systematic_trading", source / "src/systematic_trading",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    command = [sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
               "--no-build-isolation", str(source), "--wheel-dir", str(work / "wheels")]
    result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((work / "wheels").glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0], work


def test_wheel_packages_only_the_library_and_declares_core_dependencies(built_wheel) -> None:
    wheel, _ = built_wheel
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert {name for name in names if name.endswith(".py")} == {
            "systematic_trading/__init__.py",
            "systematic_trading/plotting.py",
            "systematic_trading/backtesting/__init__.py",
            "systematic_trading/backtesting/costs.py",
            "systematic_trading/backtesting/lifecycle.py",
            "systematic_trading/backtesting/order_book.py",
            "systematic_trading/backtesting/timing.py",
            "systematic_trading/features/__init__.py",
            "systematic_trading/features/moving_averages.py",
            "systematic_trading/features/volatility.py",
            "systematic_trading/features/momentum.py",
            "systematic_trading/features/trend.py",
            "systematic_trading/features/bands.py",
            "systematic_trading/features/volume.py",
            "systematic_trading/features/returns.py",
            "systematic_trading/targets/__init__.py",
            "systematic_trading/targets/barriers.py",
            "systematic_trading/targets/barrier_labels.py",
            "systematic_trading/targets/trade_path.py",
            "systematic_trading/targets/_common.py",
            "systematic_trading/targets/returns.py",
            "systematic_trading/targets/labels.py",
            "systematic_trading/targets/volatility.py",
            "systematic_trading/features/_validation.py",
            "systematic_trading/features/_ehlers.py",
            "systematic_trading/features/statistics.py",
            "systematic_trading/features/entropy.py",
            "systematic_trading/features/filters.py",
            "systematic_trading/features/cycles.py",

            "systematic_trading/features/rolling.py",
            "systematic_trading/features/variation.py",
            "systematic_trading/features/quotes.py",
            "systematic_trading/features/order_book.py",
            "systematic_trading/features/har.py",
            "systematic_trading/features/state_space.py",
            "systematic_trading/features/changes.py",
            "systematic_trading/models/__init__.py",
            "systematic_trading/models/linear.py",
            "systematic_trading/models/preprocessing.py",
            "systematic_trading/portfolio/__init__.py",
            "systematic_trading/portfolio/accounting.py",
            "systematic_trading/portfolio/constraints.py",
            "systematic_trading/portfolio/covariance.py",
            "systematic_trading/portfolio/projection.py",
            "systematic_trading/portfolio/weights.py",
            "systematic_trading/risk/__init__.py",
            "systematic_trading/risk/sizing.py",
            "systematic_trading/risk/tail.py",
            "systematic_trading/evaluation/diagnostics.py",
            "systematic_trading/features/candles.py",
            "systematic_trading/features/flow.py",
            "systematic_trading/features/events.py",
            "systematic_trading/features/path.py",
            "systematic_trading/features/extrema.py",
            "systematic_trading/features/scipy_signal.py",
            "systematic_trading/evaluation/paths.py",

            "systematic_trading/features/_rolling.py",
            "systematic_trading/features/normalizations.py",
            "systematic_trading/data/__init__.py",
            "systematic_trading/data/gaps.py",
            "systematic_trading/data/time.py",
            "systematic_trading/data/alignment.py",
            "systematic_trading/features/efficiency.py",
            "systematic_trading/features/transforms.py",
            "systematic_trading/targets/scaling.py",
            "systematic_trading/targets/excursions.py",
            "systematic_trading/targets/path.py",
            "systematic_trading/targets/benchmark.py",

            "systematic_trading/evaluation/__init__.py",
            "systematic_trading/evaluation/metrics.py",
            "systematic_trading/model_selection/__init__.py",
            "systematic_trading/model_selection/splits.py",
        }
        assert all(name.startswith("systematic_trading/") or ".dist-info/" in name for name in names)
        metadata_name, = [name for name in names if name.endswith(".dist-info/METADATA")]
        metadata = Parser().parsestr(archive.read(metadata_name).decode())
    core = [item for item in metadata.get_all("Requires-Dist") if ";" not in item]
    assert sorted(core) == ["numpy==1.26.4", "pandas==2.2.2"]
    optional = metadata.get_all("Requires-Dist")
    assert any(item.startswith("scipy==1.14.1;") and 'extra == "signal"' in item for item in optional)
    assert any(item.startswith("scipy==1.14.1;") and 'extra == "optimization"' in item for item in optional)
    assert "signal" in metadata.get_all("Provides-Extra")
    assert "optimization" in metadata.get_all("Provides-Extra")
    assert metadata["Name"] == "systematic-trading-framework"
    assert metadata["License-Expression"] == "MIT"


@pytest.mark.parametrize("example_name,marker", [
    ("trade_lifecycle.py", "Trade lifecycle on synthetic bars"),
    ("execution_and_costs.py", "Execution and costs on synthetic quotes"),
    ("covariance_and_sizing.py", "Covariance and sizing on synthetic returns"),
    ("barrier_labels.py", "Triple-barrier labels on synthetic supplied paths"),
    ("barrier_primitives.py", "Barrier primitives on synthetic supplied paths"),
    ("measurements_and_changes.py", "Measurements and changes on synthetic observations"),
    ("state_space_filters.py", "State-space filters on synthetic observations"),
    ("har_and_linear.py", "HAR and linear fitting on synthetic observations"),
    ("order_book_tools.py", "Depth and microprice on synthetic observations"),
    ("time_and_alignment.py", "Time and availability on synthetic observations"),
    ("variation_and_persistence.py", "Variation and persistence on synthetic observations"),
    ("quotes_and_candles.py", "Quotes and candles on synthetic observations"),
    ("flow_and_volume.py", "Flow and volume on synthetic observations"),
    ("events_and_paths.py", "Events and paths on synthetic observations"),
    ("composing_tools.py", "Pure composition on synthetic observations"),
    ("statistical_and_cycles.py", "Statistical and cycle diagnostics on synthetic observations"),
    ("research_basics.py", "Synthetic observations; no model fitting"),
    ("rolling_and_regression.py", "Rolling and regression on synthetic observations"),
    ("gaps_and_transforms.py", "Gaps and transforms on synthetic observations"),
    ("features_and_targets.py", "Features and targets on synthetic observations"),
])
def test_installed_wheel_imports_and_example_work_outside_checkout(built_wheel, example_name, marker) -> None:
    wheel, work = built_wheel
    target = work / ("installed-" + Path(example_name).stem)
    installed = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
         "--target", str(target), str(wheel)],
        cwd=work, capture_output=True, text=True, timeout=120,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    example = work / example_name
    shutil.copy2(ROOT / "examples" / example_name, example)
    script = '''
import importlib.abc
import json
from pathlib import Path
import runpy
import sys

class BlockOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"src", "yaml", "torch", "sklearn", "scipy", "hmmlearn", "tsfresh", "lightgbm", "xgboost", "apps"}:
            raise ImportError("Unavailable optional/legacy package: " + fullname)

sys.meta_path.insert(0, BlockOptionalImports())
sys.path.insert(0, sys.argv[1])
import systematic_trading
from systematic_trading import backtesting, data, features, evaluation, model_selection, models, portfolio, risk, targets
assert Path(systematic_trading.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
assert features.ema.__module__.startswith("systematic_trading.")
assert evaluation.sharpe_ratio.__module__.startswith("systematic_trading.")
assert model_selection.TimeSplit.__module__.startswith("systematic_trading.")
assert targets.forward_return.__module__.startswith("systematic_trading.")
assert models.fit_ridge.__module__.startswith("systematic_trading.")
assert models.predict_linear.__module__.startswith("systematic_trading.")
assert portfolio.covariance_matrix.__module__.startswith("systematic_trading.")
assert portfolio.cap_weight_turnover.__module__.startswith("systematic_trading.")
assert portfolio.portfolio_pnl.__module__.startswith("systematic_trading.")
assert backtesting.trade_pnl.__module__.startswith("systematic_trading.")
assert backtesting.simulate_trade_lifecycle.__module__.startswith("systematic_trading.")
assert targets.trade_path_targets.__module__.startswith("systematic_trading.")
assert risk.risk_budget_exposure.__module__.startswith("systematic_trading.")
assert data.gap_diagnostics.__module__.startswith("systematic_trading.")
from dataclasses import fields
import pandas as pd
try:
    portfolio.project_weights(
        weights=pd.Series(data=[0.0]),
        min_weight=-1.0,
        max_weight=1.0
    )
except ImportError as error:
    assert "optimization extra" in str(error)
else:
    raise AssertionError("Joint projection must report the missing SciPy backend")
assert {f.name for f in fields(data.GapDiagnostics)} == {
    "elapsed_minutes", "elapsed_bars", "missing_minutes", "is_gap", "post_gap_age", "contiguous_bars"}
gap = data.gap_diagnostics(pd.date_range("2025-01-01", periods=2, freq="min"), expected_bar_minutes=1)
assert pd.isna(gap.elapsed_minutes.iloc[0])
assert features.efficiency_ratio(pd.Series([1., 2., 3.]), window=1).iloc[-1] == 1.
try:
    import systematic_trading.features.scipy_signal
except ImportError:
    pass
else:
    raise AssertionError("Optional adapter unexpectedly imported with blocked SciPy")
runpy.run_path(sys.argv[2], run_name="__main__")
print("INSTALLED_LIBRARY_OK=" + json.dumps({"version": systematic_trading.__version__}))
'''
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(target), str(example)],
        cwd=work, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker in result.stdout
    assert "INSTALLED_LIBRARY_OK=" in result.stdout
    record = result.stdout.split("INSTALLED_LIBRARY_OK=", 1)[1].strip()
    assert json.loads(record)["version"] == "0.1.0a1"
