import json

import pandas as pd

from src.analysis import valuation


class _FakeTicker:
    def __init__(self, frame):
        self._frame = frame

    def history(self, **_kwargs):
        return self._frame.copy()


def test_fetch_nikkei_data_persists_close_snapshot(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        {
            "Open": [39000.0, 39100.0],
            "Close": [39125.5, 39200.0],
        },
        index=pd.to_datetime(["2026-07-31T06:00:00Z", "2026-08-31T06:00:00Z"]),
    )
    monkeypatch.setattr(valuation.yf, "Ticker", lambda _ticker: _FakeTicker(frame))

    result = valuation.fetch_nikkei_data(
        1,
        snapshot_directory=tmp_path,
        code_commit_sha="test-sha",
    )

    assert result.index.strftime("%Y-%m-%d").tolist() == ["2026-07-31", "2026-08-31"]
    assert result["Close"].tolist() == [39125.5, 39200.0]
    csv_files = list(tmp_path.glob("*.csv"))
    manifest_files = list(tmp_path.glob("*.json"))
    assert len(csv_files) == 1
    assert len(manifest_files) == 1

    manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
    assert manifest["provider"] == "Yahoo Finance via yfinance"
    assert manifest["identifier"] == "^N225 monthly last daily close"
    assert manifest["meaning"] == "Nikkei Stock Average index level"
    assert manifest["unit"] == "index points"
    assert manifest["row_count"] == 2
    assert manifest["code_commit_sha"] == "test-sha"
    assert csv_files[0].stem == manifest["sha256"]


def test_fetch_jgb_history_persists_validated_yield_snapshot(monkeypatch, tmp_path):
    current = ("Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\nR8.8.19,,,,,,,,,,1.64\n").encode("cp932")
    historical = ("Title\n基準日,1年,2年,3年,4年,5年,6年,7年,8年,9年,10年\nR8.8.18,,,,,,,,,,1.62\n").encode("cp932")

    class Response:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    responses = iter([Response(current), Response(historical)])
    monkeypatch.setattr(valuation.requests, "get", lambda *_args, **_kwargs: next(responses))

    result = valuation.fetch_jgb_yield_history(
        valuation.MOF_JGB_SOURCE,
        pd.Timestamp("2026-08-18"),
        pd.Timestamp("2026-08-19"),
        snapshot_directory=tmp_path,
        code_commit_sha="test-sha",
    )

    assert result["jgb_yield"].tolist() == [1.62, 1.64]
    manifest_file = next(tmp_path.glob("*.json"))
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["identifier"] == "10-year constant maturity JGB yield"
    assert manifest["unit"] == "percentage points"
    assert manifest["row_count"] == 2
    assert manifest["code_commit_sha"] == "test-sha"
