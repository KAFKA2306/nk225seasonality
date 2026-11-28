from datetime import datetime

import pandas as pd
import pytest

from src.analysis import valuation


def test_mof_csv_parses_reiwa_dates_and_10_year_column():
    csv = (
        "国債金利情報,,,,,,,,,,,,,,,(単位 : %)\n"
        "基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年,15年,20年,25年,30年,40年\n"
        "R8.11.26,1.606,1.747,1.826,1.968,2.073,2.159,2.271,2.413,2.561,2.704,3.294,3.615,3.947,3.956,4.049\n"
    ).encode("cp932")

    result = valuation.parse_mof_jgb_csv(csv)

    assert result.index.tolist() == [pd.Timestamp("2026-11-26")]
    assert result.loc[pd.Timestamp("2026-11-26"), "jgb_yield"] == 2.704


@pytest.mark.parametrize(
    ("era_date", "expected"),
    [("H14.8.1", "2002-08-01"), ("R1.5.1", "2019-05-01"), ("R8.11.26", "2026-11-26")],
)
def test_mof_japanese_era_date_conversion(era_date, expected):
    csv = (f"Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\n{era_date},,,,,,,,,,1.25\n").encode("cp932")

    result = valuation.parse_mof_jgb_csv(csv)

    assert result.index[0] == pd.Timestamp(expected)


def test_mof_csv_rejects_unparseable_date_and_missing_yield():
    for row in ("invalid,1,,,,,,,,,1.0", "R8.11.26,1,,,,,,,,,"):
        csv = f"Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\n{row}\n".encode("cp932")
        with pytest.raises(RuntimeError, match="MOF JGB CSV"):
            valuation.parse_mof_jgb_csv(csv)


def test_mof_csv_excludes_official_dash_without_filling_it():
    csv = (
        "Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\nS49.9.24,,,,,,,,,,-\nR8.11.26,,,,,,,,,,2.704\n"
    ).encode("cp932")

    result = valuation.parse_mof_jgb_csv(csv)

    assert result.index.tolist() == [pd.Timestamp("2026-11-26")]


def test_mof_csv_rejects_dates_outside_their_japanese_era():
    csv = "Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\nR1.4.30,,,,,,,,,,1.25\n".encode("cp932")

    with pytest.raises(RuntimeError, match="invalid date"):
        valuation.parse_mof_jgb_csv(csv)


def test_mof_request_failure_fails_closed(monkeypatch):
    def fail(*_args, **_kwargs):
        raise valuation.requests.RequestException("offline")

    monkeypatch.setattr(valuation.requests, "get", fail)

    with pytest.raises(RuntimeError, match="MOF JGB data unavailable"):
        valuation.fetch_jgb_yield_history(valuation.MOF_JGB_SOURCE, datetime(2026, 11, 1), datetime(2026, 11, 30))


def test_fetch_history_combines_official_current_and_historical_csv(monkeypatch):
    current = ("Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\nR8.11.26,,,,,,,,,,2.704\n").encode("cp932")
    history = (
        "Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\nH28.11.1,,,,,,,,,, -0.05\nR8.11.26,,,,,,,,,,2.704\n"
    ).encode("cp932")

    class Response:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    responses = iter([Response(current), Response(history)])
    monkeypatch.setattr(valuation.requests, "get", lambda *_args, **_kwargs: next(responses))

    result = valuation.fetch_jgb_yield_history(valuation.MOF_JGB_SOURCE, datetime(2016, 11, 1), datetime(2026, 11, 27))

    assert result.index.tolist() == [pd.Timestamp("2016-11-01"), pd.Timestamp("2026-11-26")]
    assert result["jgb_yield"].tolist() == [-0.05, 2.704]
