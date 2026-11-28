import pandas as pd

from src.analysis import valuation


class _FakeTicker:
    def __init__(self, frame):
        self._frame = frame

    def history(self, **kwargs):
        assert kwargs["interval"] == "1d"
        return self._frame.copy()


def test_nikkei_monthly_rows_keep_actual_last_daily_observation(monkeypatch):
    frame = pd.DataFrame(
        {"Close": [48000, 48100, 48200, 48300]},
        index=pd.DatetimeIndex(
            ["2026-10-30", "2026-11-02", "2026-11-26", "2026-11-27"],
            tz="Asia/Tokyo",
        ),
    )
    monkeypatch.setattr(valuation.yf, "Ticker", lambda _ticker: _FakeTicker(frame))

    result = valuation.fetch_nikkei_data(1)

    assert result.index.strftime("%Y-%m-%d").tolist() == ["2026-10-30", "2026-11-27"]
    assert result["Close"].tolist() == [48000, 48300]
