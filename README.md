# Financial Research Agent

A conversational AI agent for quantitative stock research. Ask questions in natural language — the agent fetches live market data, runs signal analysis, generates price forecasts, and renders inline charts.

## Features

- **Live price data** via Yahoo Finance (real-time OHLCV, 1-day to full history)
- **Natural language chat** — ask about prices, trends, comparisons, forecasts, or news
- **Autoformer forecasting** — transformer-based multi-step price prediction; forecasts always start from today's latest actual price, not the training cutoff
- **Interactive charts** — inline chart display in chat bubbles, click-to-zoom modal
- **News search** — latest market catalysts via Tavily
- **Manual training** — models are trained only when you click the Train button or ask the agent to train; never auto-trained on startup
- **Training safeguards** — skips tickers already trained today, confirms before retraining, blocks duplicate training jobs
- **Session memory** — full conversation history maintained per browser tab

## Stack

| Layer | Technology |
|---|---|
| LLM | Ollama (`qwen2.5:7b`) — runs locally, no API cost |
| Agent framework | LangGraph + LangChain |
| Forecasting | Autoformer via NeuralForecast (PyTorch) |
| Market data | yFinance |
| News search | Tavily |
| Backend | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS with Marked.js |

## Setup

**Prerequisites:** [Ollama](https://ollama.com) installed and running.

```bash
# Pull the LLM
ollama pull qwen2.5:7b

# Install dependencies
uv add -r requirements.txt

# Configure API keys
cp .env.example .env   # fill in TAVILY_API_KEY
```

`.env`:
```
TAVILY_API_KEY=your_key_here
```

## Run

```bash
uv run uvicorn main:app --reload
```

Open [http://localhost:8000](http://localhost:8000).

The server starts immediately with no background training. Train models first using the Train button before requesting forecast charts.

## Training models

### Via the UI button

Type ticker symbols into the input field in the header (e.g. `AAPL, NVDA`) and click **Train**. Leave the field empty to train the full default watchlist: `AAPL, NVDA, MSFT, META, GOOGL`.

- If a ticker was already trained today, you'll be asked to confirm before retraining.
- If a ticker is currently training, the request is blocked until it finishes.
- Training runs in the background (~1–2 min per ticker). Watch terminal logs for progress.

### Via chat

| What you say | What happens |
|---|---|
| `train AAPL` | Trains AAPL (skips if already trained today) |
| `train AAPL and NVDA` | Trains both |
| `force retrain MSFT` | Deletes cached model and retrains from scratch |
| `retrain` / `train again` | Force retrains the default watchlist |

## System flow

```
User types a message
        │
        ▼
  FastAPI /chat endpoint
        │  appends message to session history
        ▼
  LangGraph agent loop
        │
        ├─── quant_analyst node
        │         │
        │         │  qwen2.5:7b receives:
        │         │    - system prompt (today's date, tool instructions)
        │         │    - full conversation history
        │         ▼
        │    Tool call decision
        │         │
        │    ┌────┴────────────────────────────────────────────────────────┐
        │    │ list_available_tickers()                                    │
        │    │   → scans .model_cache/ for trained ticker models          │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ extract_signal_analytics(ticker)                            │
        │    │   → yFinance fetches 1 month OHLCV                        │
        │    │   → Fourier filter denoises price series                  │
        │    │   → returns price, volatility, momentum, signal target    │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ get_price_on_date(ticker, date)                             │
        │    │   → yFinance fetches 3 months OHLCV                       │
        │    │   → returns exact Open/High/Low/Close/Volume for that date │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ plot_forecast_chart(ticker, days)                           │
        │    │   → requires trained model in .model_cache/<TICKER>/      │
        │    │   → yFinance fetches full history                         │
        │    │   → Autoformer predicts from today's last known price     │
        │    │   → plots last 30 days actual + N-day forecast            │
        │    │   → shows model's last training date in response          │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ plot_price_chart(tickers)                                   │
        │    │   → yFinance fetches 1 month for each ticker              │
        │    │   → overlays closing prices for comparison                │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ search_market_catalysts(ticker)                             │
        │    │   → Tavily web search for latest news                     │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ trigger_training(tickers)                                   │
        │    │   → starts background Autoformer training                 │
        │    │   → skips tickers already trained today                   │
        │    ├─────────────────────────────────────────────────────────────┤
        │    │ force_retrain(tickers)                                      │
        │    │   → deletes cached model, retrains from scratch           │
        │    └─────────────────────────────────────────────────────────────┘
        │         │
        │         └── tool result appended to messages → back to quant_analyst
        │
        └─── final response returned to FastAPI
                  │
                  ▼
        Frontend renders markdown response
        If has_chart=true → fetches /chart, displays inline
        Click chart to zoom
```

### Training and cache flow

```
User clicks Train (or asks agent to train)
        │
        ▼
/train endpoint (or trigger_training tool)
        │
        ├── any ticker already training? → block + notify
        │
        ├── force=false: any ticker trained today? → ask to confirm
        │
        └── asyncio background task: pretrain_models(watchlist, force)
                │
                for each ticker:
                │
                ├── force=true → delete .model_cache/<TICKER>/
                │
                ├── fetch full history from yFinance (period="max")
                │
                ├── train Autoformer(h=7, input_size=90, max_steps=150)
                │       ~1–2 min per ticker on CPU
                │
                ├── save to .model_cache/<TICKER>/
                │
                └── write .model_cache/<TICKER>_meta.json
                        { ticker, last_date, trained_on }

At forecast time:
        │
        ├── load model from .model_cache/<TICKER>/
        │
        ├── call nf.predict(df=fresh_data) — forecast anchors to today
        │
        └── plot: last 30 days actual (blue) + N-day forecast (orange dashed)
                   bridged at last actual price, no gap
```

## Screenshots

**Chat UI — stock analysis and ticker listing**
![Chat UI showing ticker listing and AAPL analysis](images/2.png)

**Forecast chart with predicted closing prices**
![GOOGL 7-day forecast chart with projected prices](images/3.png)

**Inline chart rendered in chat bubble**
![GOOGL historical and 7-day forecast chart inline](images/4.png)

**Price trend chart and news catalysts**
![META closing price chart and latest news](images/5.png)

**AAPL forecast with model training date**
![AAPL 7-day forecast showing last trained date](images/6.png)

**Retrain confirmation dialog**
![Already trained today confirmation prompt](images/1.png)

---

## Example questions

```
What is the opening price of AAPL on June 9th?
Plot a 7-day forecast chart for META
Compare MSFT and GOOGL closing prices this month
What's the latest news on NVDA?
Which tickers do you have models for?
Train TSLA
Force retrain AAPL
```

## Project structure

```
├── main.py          # FastAPI app — chat, train, chart endpoints
├── agents.py        # LangGraph agent + all tools
├── training.py      # pretrain_models(), _training_in_progress lock, shared constants
├── processing.py    # Autoformer forecast logic, Fourier signal filter
├── middleware.py    # Tavily rate limiter
├── pipeline.py      # Optional CLI chat interface
├── static/
│   └── index.html   # Chat UI (dark theme, inline charts, train button)
└── .model_cache/    # Trained Autoformer checkpoints (gitignored)
```

## Notes

- Charts only appear when you explicitly say "plot", "chart", or "graph" — the agent won't generate them otherwise.
- `plot_forecast_chart` requires a trained model for the ticker. If no model exists, it tells you to train first.
- Training uses CPU only (`accelerator="cpu"`) — MPS has kernel compatibility issues with Autoformer on Apple Silicon.
- The default watchlist is `AAPL, NVDA, MSFT, META, GOOGL`. Any ticker supported by yFinance can be trained.