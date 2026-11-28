from src.analysis.valuation import fetch_current_jgb_yield
from src.config import SystemConfig


def check_jgb_source(source):
    print(f"Checking {source}...")
    try:
        yield_value = fetch_current_jgb_yield(source)
        if yield_value is not None:
            print(f"SUCCESS: {source}: {yield_value:.3f}%")
            return True
    except Exception as exc:
        print(f"FAILED: {source} (Error: {exc})")
        return False


if __name__ == "__main__":
    source = SystemConfig().valuation.jgb_source
    raise SystemExit(0 if check_jgb_source(source) else 1)
