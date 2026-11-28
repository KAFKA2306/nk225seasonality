from zoneinfo import ZoneInfo

from scripts import generate_report


def test_report_clock_is_japan_timezone():
    assert generate_report._jst_now().tzinfo == ZoneInfo("Asia/Tokyo")
    assert generate_report._jst_now().strftime("%Z") == "JST"


def test_report_formats_exact_jgb_yield_and_marks_missing_evidence():
    assert generate_report._format_yield(2.704) == "2.704%"
    assert generate_report._format_yield(None) == "Unavailable"


def test_report_main_fails_when_generated_report_is_degraded(monkeypatch):
    def run_degraded(coroutine):
        coroutine.close()
        return "degraded"

    monkeypatch.setattr(generate_report.asyncio, "run", run_degraded)

    assert generate_report.main() == 1


def test_report_status_is_degraded_when_pipeline_jgb_evidence_is_unavailable():
    results = {
        "success": True,
        "metadata": {"valuation_evidence": {"method": "unavailable_missing_jgb_evidence"}},
    }

    assert generate_report._report_status(None, results) == "degraded"
