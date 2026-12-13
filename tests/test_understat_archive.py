"""Offline regression coverage for the historical Understat outage fallback."""
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import requests

from pipeline import _archived_understat_epl, fetch_understat_xg


def _response():
    data = pd.DataFrame({
        "date": pd.date_range("2021-07-01", periods=380).strftime("%Y-%m-%d"),
        "home": "Manchester United",
        "away": "Tottenham Hotspur",
        "score": "2–1",
        "understat_id": range(380),
        "home_published_xg": 1.25,
        "away_published_xg": 0.85,
        "home_xg": 9.99,
        "away_xg": 9.99,
    })
    result = Mock()
    result.content = data.to_csv(index=False).encode()
    return result


def test_archive_uses_published_xg_and_normalizes_teams():
    with patch("pipeline.requests.get", return_value=_response()):
        result = _archived_understat_epl(2021)
    assert len(result) == 380
    assert result.iloc[0]["HomeTeam"] == "Man United"
    assert result.iloc[0]["AwayTeam"] == "Tottenham"
    assert result.iloc[0]["Home_xG"] == 1.25
    assert result.iloc[0]["Away_xG"] == 0.85
    assert result.iloc[0]["Understat_FTHG"] == 2


def test_json_decode_failure_uses_historical_archive(tmp_path):
    with patch("pipeline.UnderstatClient") as client, patch("pipeline.time.sleep"), patch("pipeline.requests.get", return_value=_response()):
        client.return_value.__enter__.return_value.league.return_value.get_match_data.side_effect = requests.exceptions.JSONDecodeError("Expecting value", "", 0)
        result = fetch_understat_xg(2021, str(tmp_path))
    assert len(result) == 380
    assert (tmp_path / "understat_EPL_2122.csv").exists()


def test_invalid_archive_and_current_season_fail_closed(tmp_path):
    with patch("pipeline.requests.get") as get:
        get.return_value.content = b"<html>maintenance</html>"
        with pytest.raises(ValueError):
            _archived_understat_epl(2021)
    with patch("pipeline.UnderstatClient") as client, patch("pipeline.time.sleep"), patch("pipeline.requests.get") as get:
        client.return_value.__enter__.return_value.league.return_value.get_match_data.side_effect = requests.exceptions.JSONDecodeError("Expecting value", "", 0)
        with pytest.raises(RuntimeError, match="no approved historical archive"):
            fetch_understat_xg(2026, str(tmp_path))
        get.assert_not_called()
