import numpy as np
import pandas as pd
import pytest

from systematic_trading.evaluation import regression_metrics, residual_autocorrelation, stress_transaction_costs
from systematic_trading.risk import historical_tail_risk


def test_risk_uses_fractional_empirical_tail_mass() -> None:
    returns = pd.Series(data=[0.05, -0.10, -0.20, 0.02])
    risk = historical_tail_risk(
        returns=returns,
        confidence=0.625
    )
    assert risk.value_at_risk == 0.10
    assert risk.expected_shortfall == pytest.approx(expected=1 / 6)
    assert risk.observations == 4


def test_regression_and_residual_use_explicit_pairing() -> None:
    actual = pd.Series(data=[2.0, 4.0, 9.0])
    prediction = pd.Series(data=[1.0, 4.0, np.nan])
    result = regression_metrics(
        y_true=actual,
        y_pred=prediction
    )
    assert result["evaluation_rows"] == 2
    assert result["mse"] == 0.5
    assert result["r2"] == 0.5
    residuals = residual_autocorrelation(
        y_true=pd.Series(data=[1.0, np.nan, 2.0, np.nan, 3.0]),
        y_pred=pd.Series(data=[0.0, 0.0, 0.0, 0.0, 0.0]),
        lags=(1, 2)
    )
    assert np.isnan(residuals.loc[1])
    assert residuals.loc[2] == pytest.approx(expected=1.0)


def test_cost_scenario_propagates_gaps_and_preserves_index() -> None:
    gross = pd.Series(
        data=[0.02, 0.04],
        index=["b", "a"]
    )
    charge = pd.Series(
        data=[0.004, np.nan],
        index=gross.index
    )
    out = stress_transaction_costs(
        gross_returns=gross,
        costs=charge,
        multiplier=2.0
    )
    assert out.index.equals(gross.index)
    assert out.loc["b", "cost"] == 0.008
    assert out.loc["b", "net_return"] == pytest.approx(expected=0.012)
    assert np.isnan(out.loc["a", "net_return"])
    with pytest.raises(expected_exception=ValueError, match="identical indices"):
        stress_transaction_costs(
            gross_returns=gross,
            costs=charge.iloc[::-1],
            multiplier=2.0
        )
