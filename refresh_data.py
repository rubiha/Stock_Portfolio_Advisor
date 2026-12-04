"""Create data/ the first time, then append the newest prices for every market (run daily by GitHub Actions).

    python refresh_data.py
"""
import logging
import sys

import stocksdata

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        stocks = stocksdata.refresh(markets=list(stocksdata.MARKETS))
    except Exception as exc:
        logging.exception("Refresh failed: %s", exc)
        sys.exit(1)
    size = stocksdata.PRICES_FILE.stat().st_size / 1e6
    print(f"OK: {len(stocks):,} stocks, prices file {size:.1f} MB")
