import asyncio
import json
import logging
import shutil
from datetime import date
from pathlib import Path

import yfinance as yf

from processing import generate_multistep_forecast

logger = logging.getLogger("uvicorn.error")

DEFAULT_WATCHLIST = ["AAPL", "NVDA", "MSFT", "META", "GOOGL"]
FORECAST_DAYS = 7
CACHE_DIR = Path(".model_cache")

_training_in_progress: set[str] = set()


async def pretrain_models(watchlist: list[str] = DEFAULT_WATCHLIST, force: bool = False):
    loop = asyncio.get_event_loop()
    today = date.today().isoformat()

    for ticker in watchlist:
        _training_in_progress.add(ticker)
        try:
            meta_file = CACHE_DIR / f"{ticker}_meta.json"
            model_dir = CACHE_DIR / ticker

            if not force and meta_file.exists() and model_dir.exists():
                meta = json.loads(meta_file.read_text())
                if meta.get("trained_on") == today:
                    logger.info(f"Model for {ticker} already trained today, skipping.")
                    continue

            if force and model_dir.exists():
                shutil.rmtree(model_dir)
                logger.info(f"Cleared cached model for {ticker}, retraining from scratch.")

            logger.info(f"Training Autoformer for {ticker}...")
            hist = await loop.run_in_executor(
                None, lambda t=ticker: yf.Ticker(t).history(period="max")
            )
            if hist.empty:
                logger.warning(f"No data for {ticker}, skipping.")
                continue
            hist.index = hist.index.strftime("%Y-%m-%d")
            hist = hist["Close"].dropna()
            await loop.run_in_executor(
                None,
                lambda t=ticker, d=hist.index.tolist(), p=hist.tolist():
                    generate_multistep_forecast(t, d, p, days=FORECAST_DAYS),
            )
            logger.info(f"Autoformer ready for {ticker}.")
        except Exception as e:
            logger.error(f"Training failed for {ticker}: {e}")
        finally:
            _training_in_progress.discard(ticker)
