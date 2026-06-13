# processing.py
import json
import numpy as np
from pathlib import Path
from scipy.fft import fft, ifft
from typing import Dict, Any, List

_CACHE_DIR = Path(".model_cache")

def apply_fractional_filter(prices: List[float], alpha: float = 0.65) -> np.ndarray:
    """
    Applies a time-frequency domain rotation to isolate underlying stock velocity
    while shedding high-frequency noise profiles.
    """
    x = np.array(prices, dtype=float)
    N = len(x)
    if N < 4:
        return x
        
    # Move raw timeline sequences into the frequency domain
    freq_domain = fft(x)
    
    # Calculate fractional rotation transforms
    t = np.arange(N)
    phase_mask = np.exp(-1j * np.pi * (t ** 2) * (alpha / N))
    rotated_signal = freq_domain * phase_mask
    
    # Isolate core baseline trends by filtering out noise anomalies
    magnitude = np.abs(rotated_signal)
    median_mag = np.median(magnitude)
    rotated_signal[magnitude < (median_mag * 0.4)] = 0.0
    
    # Invert the domain coordinates back to spatial time-series signals
    smoothed_signal = np.abs(ifft(rotated_signal * np.conj(phase_mask)))
    
    # Maintain original pricing magnitudes via scale normalizations
    scale_factor = np.mean(x) / (np.mean(smoothed_signal) + 1e-9)
    return smoothed_signal * scale_factor

def generate_multistep_forecast(ticker: str, dates: List[str], prices: List[float], days: int = 7) -> List[float]:
    """
    Autoformer forecast. Loads from cache if model exists, trains only if no model found.
    Training is triggered exclusively via the Train button — never during a prediction request.
    """
    import pandas as pd
    from neuralforecast import NeuralForecast
    from neuralforecast.models import Autoformer

    ticker = ticker.upper()
    last_date = dates[-1]
    model_dir = _CACHE_DIR / ticker
    meta_file = _CACHE_DIR / f"{ticker}_meta.json"

    df = pd.DataFrame({
        "unique_id": ticker,
        "ds": pd.to_datetime(dates),
        "y": prices,
    })

    if model_dir.exists():
        nf = NeuralForecast.load(path=str(model_dir))
        # Pass current data so the forecast window starts from the latest actual date
        pred = nf.predict(df=df)
    else:
        input_size = min(len(prices) - days, 90)
        mov_avg = min(25, input_size // 4)
        if mov_avg % 2 == 0:
            mov_avg += 1

        nf = NeuralForecast(
            models=[Autoformer(
                h=days,
                input_size=input_size,
                hidden_size=64,
                n_head=4,
                encoder_layers=2,
                decoder_layers=1,
                MovingAvg_window=mov_avg,
                max_steps=150,
                early_stop_patience_steps=-1,
                scaler_type="standard",
                random_seed=42,
                accelerator="cpu",
            )],
            freq="B",
        )
        nf.fit(df)

        _CACHE_DIR.mkdir(exist_ok=True)
        from datetime import date as _date
        nf.save(path=str(model_dir), overwrite=True, save_dataset=True)
        meta_file.write_text(json.dumps({
            "ticker": ticker,
            "last_date": last_date,
            "trained_on": _date.today().isoformat(),
        }))
        pred = nf.predict()

    return [round(float(v), 2) for v in pred["Autoformer"].tolist()]

def generate_forecast_metrics(historical_prices: List[float]) -> Dict[str, Any]:
    """
    Calculates statistical signals on denoised historical pricing distributions.
    """
    raw_array = np.array(historical_prices)
    smoothed = apply_fractional_filter(historical_prices, alpha=0.65)
    
    # Extract underlying velocity coordinates
    recent_velocity = (smoothed[-1] - smoothed[-3]) / smoothed[-3] if len(smoothed) > 3 else 0.0
    underlying_momentum = "bullish" if recent_velocity > 0.005 else "bearish" if recent_velocity < -0.005 else "neutral"
    
    return {
        "current_raw_close": float(raw_array[-1]),
        "smoothed_signal_value": float(smoothed[-1]),
        "calculated_volatility": float(np.std(raw_array)),
        "directional_momentum": underlying_momentum,
        "mathematical_target_projection": float(smoothed[-1] * (1.0 + recent_velocity))
    }