import numpy as np
import pandas as pd

from model_v11 import _score_matrix, _derived_markets
from model_v12 import _fit_strengths


def test_dixon_coles_extreme_rho_has_valid_probabilities():
    for rho in (-0.8, 0.05, 0.8):
        matrix = _score_matrix(4.5, 4.5, rho, 10)
        assert np.isfinite(matrix).all()
        assert (matrix >= 0).all()
        assert np.isclose(matrix.sum(), 1.0)
        markets = _derived_markets(matrix)
        assert np.isclose(sum(markets[k] for k in ("P_HomeWin_DC", "P_Draw_DC", "P_AwayWin_DC")), 1.0)


def test_strength_fit_excludes_target_date_and_future_matches():
    history = pd.DataFrame({"Date": pd.to_datetime(["2026-12-12", "2026-12-13"])})
    assert _fit_strengths(history, pd.Timestamp("2026-12-12"), {"model_v12": {"min_history_matches": 1}}) is None
