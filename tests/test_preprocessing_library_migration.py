import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from systematic_trading.models import fit_forecast_scale, fit_standardizer, forecast_probability, transform_standardized


def test_frozen_training_scale_supports_transform_and_inverse() -> None:
    train = pd.DataFrame(data={"x": [1.0, 3.0], "fixed": [5.0, 5.0]})
    future = pd.DataFrame(
        data={"x": [12.0, np.nan], "fixed": [7.0, 1.0]},
        index=["future-2", "future-1"]
    )
    original = future.copy(deep=True)
    fit = fit_standardizer(X_train=train)
    result = transform_standardized(
        X=future,
        fitted=fit
    )
    restored = transform_standardized(
        X=result,
        fitted=fit,
        inverse=True
    )

    assert fit.centers == (2.0, 5.0)
    assert fit.scales == (1.0, 1.0)
    assert result.iloc[0].tolist() == [10.0, 2.0]
    assert_frame_equal(left=restored, right=original)
    assert_frame_equal(left=future, right=original)


def test_fit_columns_and_degrees_of_freedom_are_explicit() -> None:
    data = pd.DataFrame(data={"B": [1.0, 3.0], "A": [2.0, 2.0]})
    fitted = fit_standardizer(
        X_train=data,
        ddof=1
    )
    assert fitted.scales[0] == pytest.approx(expected=np.sqrt(2.0))
    with pytest.raises(expected_exception=ValueError, match="labels and order"):
        transform_standardized(
            X=data.loc[:, ["A", "B"]],
            fitted=fitted
        )


def test_forecast_scale_is_reused_for_all_inference_samples() -> None:
    scale = fit_forecast_scale(train_target=pd.Series(data=[-2.0, 0.0, 2.0]))
    before = forecast_probability(
        forecasts=pd.Series(data=[-2.0, 0.0, 2.0]),
        scale=scale
    )
    after = forecast_probability(
        forecasts=pd.Series(data=[-2.0, 0.0, 2.0, 300.0]),
        scale=scale
    )
    assert scale == 2.0
    assert before.tolist() == pytest.approx(expected=[0.2689414214, 0.5, 0.7310585786])
    assert after.iloc[:3].equals(before)
