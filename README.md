# Systematic Trading Framework

A research-first Python framework for systematic trading and financial time-series
experiments. YAML configurations connect data preparation, causal features,
model training, signals, portfolio construction, backtesting, and evaluation
through a shared experiment lifecycle.

The project focuses on temporal correctness, reproducibility, explicit execution
assumptions, and inspectable research evidence. It is an independent research
project under development; historical experiment results do not establish a
validated trading edge or production readiness.

## Engineering focus

- **Time-aware research:** point-in-time data contracts, chronological splits,
  purging/embargo where required, and out-of-sample prediction tracking.
- **Composable experiments:** framework-owned registries for features, targets,
  models, signals, and pipelines, configured through YAML.
- **Explicit simulation assumptions:** fill timing, transaction costs, sizing,
  portfolio constraints, and risk controls.
- **Auditable evidence:** configuration hashes, seeds, data provenance, run
  metadata, and separate discovery, validation, and prospective evidence roles.
- **Replaceable integrations:** optional research backends remain behind adapters;
  broker operations and event-driven market making have separate boundaries.

These are design goals backed by implementation and regression tests. The
current test suite also exposes unresolved legacy issues; the commands below
are verification entrypoints, not a claim that the full suite is passing.

## Architecture

```text
YAML configuration
        |
Experiment runner / canonical pipeline
        |
Data + PIT validation -> Features -> Targets + models -> Signals
        |                                                   |
        +---------------- Portfolio / risk ------------------+
                                |
                         Backtest / evaluation
                                |
                  Monitoring / metadata / artifacts
```

The stable CLI is `python -m src.experiments.runner path/to/config.yaml`.
The stable Python entrypoint is `src.experiments.runner.run_experiment`.

| Directory | Responsibility |
| --- | --- |
| `src/src_data/` | Data loading, point-in-time hardening, snapshots, quality contracts |
| `src/features/`, `src/targets/` | Causal feature construction and explicit future-horizon labels |
| `src/models/`, `src/signals/` | Estimator adapters, fold-safe training, inference, decisions |
| `src/portfolio/`, `src/risk/` | Weights, constraints, sizing, exposure and risk controls |
| `src/backtesting/`, `src/evaluation/` | Trade simulation, costs, metrics and diagnostics |
| `src/research/` | Candidate, dataset, evidence and screening-backend contracts |
| `src/experiments/`, `src/pipelines/` | Orchestration, stable facades and artifact assembly |
| `src/execution/`, `src/monitoring/` | Broker adapters, execution controls and monitoring |
| `src/market_making/`, `src/simulation/` | Separate event-driven research and simulation |
| `config/`, `tests/`, `docs/` | Experiment specifications, regression tests and documentation |
| `apps/`, `integrations/` | Optional interfaces and deployment integrations |

## Getting started

The Docker environment uses Python 3.11 and the pinned requirements in
`requirements.lock.txt`. Build the framework image and run the registry tests:

```bash
docker compose build app
docker compose run --rm --no-deps app pytest -q tests/test_architecture_registries.py
```

For a local environment with compatible dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pytest -q tests/test_architecture_registries.py
```

Use Docker as the reference environment when local dependencies differ.
Additional requirements files cover optional backends and tsfresh workflows.

### Inspect an experiment before running it

The checked-in lab configuration is
[`config/lab/feature_signal_target_lab.yaml`](config/lab/feature_signal_target_lab.yaml).
It uses local XAUUSD 30-minute data and does not download a dataset automatically.
Configuration validation can run without loading market data:

```bash
docker compose run --rm --no-deps app python -c 'from src.utils.config import load_experiment_config; load_experiment_config("config/lab/feature_signal_target_lab.yaml"); print("Configuration validated")'
```

Before executing it, provide the dataset declared by `data.storage.load_path`
(`data/raw/dukascopy_30m_clean/xauusd_30m.csv`) and verify its schema, timestamp
alignment, bid/ask provenance, and spread units. Legacy data limitations are
recorded in [the data classification](docs/alpha_discovery/LEGACY_DATA_CLASSIFICATION.md).

```bash
docker compose run --rm --no-deps app python -m src.experiments.runner config/lab/feature_signal_target_lab.yaml
```

Programmatic use, with the same data prerequisites:

```python
from src.experiments.runner import run_experiment

result = run_experiment("config/lab/feature_signal_target_lab.yaml")
print(result.evaluation["primary_summary"])
```

The lab configuration has been validated through the config loader. Its full
market-data execution is separate from the repository cleanup and is not
presented here as a verified end-to-end example.

### Tests and current limitations

Run the full framework suite with:

```bash
docker compose run --rm --no-deps app pytest -q tests
```

Known outstanding issues include a research-to-experiments dependency, historical
configs with container-specific paths, and legacy tests referring to missing
experiment configs or scripts. These require separate fixes; tests remain
visible and unchanged.

## Research artifacts and optional tools

Market data, generated reports, prediction tables, charts, and historical run
archives are local inputs/outputs and are excluded from version control. Two
legacy Model06/Model07 bundles, their manifests, frozen configs, and run metadata
remain tracked at their existing paths because current integrations depend on
them. They are compatibility dependencies, not prospective final evidence.

Personal repository-development/MCP tooling and app-submission metadata are
excluded from the shared repository. The framework and dashboard do not depend
on those tools. Existing local installations can retain their own setup.

The [Trading Dashboard](apps/trading_dashboard/README.md) is optional. The
[Trading Studio](apps/trading_studio/README.md) currently provides a local authoring
preview and does not claim to execute canonical framework backtests.

Broker integrations require their own environment, credentials, account checks,
and safety gates. Research/backtest commands must not be used to activate live
orders. See the [cTrader integration](integrations/ctrader_model06/README.md) for
its separate setup and dry-run workflow.

## Documentation

Much of the detailed documentation is in Greek.

- [Architecture](docs/architecture.md) and [Architecture V2](docs/ARCHITECTURE_V2.md)
- [Architecture decisions](docs/adr/) and [migration roadmap](docs/architecture_v2_roadmap.md)
- [Research and evidence contracts](docs/research_evidence_layer.md)
- [Multi-asset research dataset](docs/multi_asset_research_dataset.md)
- [Feature catalog](docs/catalog/features.md), [helpers](docs/catalog/helpers.md),
  [models](docs/catalog/models.md), [signals](docs/catalog/signals.md),
  and [targets](docs/catalog/targets.md)
- [Lab experiment guide](docs/catalog/lab_experiments_guide_gr.md)
- [Command reference](commands.txt)

Some older guides still describe retired paths. Use the checked-in files and
current entrypoints above when reproducing a workflow.

## License

See [LICENSE](LICENSE).
