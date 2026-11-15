"""Composable tools for financial time-series research.

Import calculations from features, models, evaluation, and model_selection. Package
imports do not load datasets, parse experiment files, or initialize services.
"""

from importlib.metadata import version

__version__ = version("systematic-trading-framework")

__all__ = ["__version__"]
