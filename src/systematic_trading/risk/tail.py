"""Historical loss-tail statistics from supplied simple returns."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, fsum

import numpy as np
import pandas as pd

from ..features._validation import _finite_real
from ..targets._common import _numeric_series


@dataclass(frozen=True)
class HistoricalTailRisk:
    """Empirical quantile and mean of the worst loss fraction."""

    value_at_risk: float
    expected_shortfall: float
    observations: int


def historical_tail_risk(
    returns: pd.Series,
    *,
    confidence: float
) -> HistoricalTailRisk:
    """Calculate empirical VaR and expected shortfall in loss units.

    Parameters
    ----------
    returns : pandas.Series
        Finite, nonempty simple returns for a single supplied horizon.
    confidence : float
        Probability strictly between zero and one.

    Returns
    -------
    HistoricalTailRisk
        VaR is the inverse empirical CDF of losses at confidence. Expected
        shortfall averages the worst (1-confidence) sample mass, including
        a fractional weight at the boundary. Both values use loss = -return.
    """
    level = _finite_real(
        value=confidence,
        field="confidence"
    )
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must be in (0, 1).")
    values = _numeric_series(
        values=returns,
        name="returns"
    ).to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("returns must be nonempty and finite.")
    losses = np.sort(a=-values)
    count = len(losses)
    quantile = int(np.ceil(level * count)) - 1
    mass = (1.0 - level) * count
    whole = floor(mass)
    boundary_weight = (mass - whole) / mass
    worst = losses[count - whole :]
    contributions = [float(loss) / mass for loss in worst]
    if boundary_weight > 0.0:
        contributions.append(float(losses[count - whole - 1]) * boundary_weight)
    return HistoricalTailRisk(
        value_at_risk=float(losses[quantile]),
        expected_shortfall=fsum(contributions),
        observations=count
    )
