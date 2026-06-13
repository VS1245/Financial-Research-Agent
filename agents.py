# agents.py
import os
import asyncio
from typing import List, Dict, Any, Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_ollama import ChatOllama
from tavily import TavilyClient

import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from processing import generate_forecast_metrics, generate_multistep_forecast
from middleware import tavily_limiter

_CACHE_DIR = Path(".model_cache")

@tool
def list_available_tickers() -> List[str]:
    """Returns the list of stock tickers that have trained forecast models and are ready for analysis."""
    if not _CACHE_DIR.exists():
        return []
    return sorted([
        p.stem.replace("_meta", "") for p in _CACHE_DIR.glob("*_meta.json")
    ])

@tool
def extract_signal_analytics(ticker: str) -> Dict[str, Any]:
    """Fetch real-time price data and compute quantitative metrics for a stock ticker (e.g. AAPL, TSLA). Returns OHLCV history, current price, volatility, directional momentum, and a mathematical_target_projection (next-day price forecast based on Fourier signal analysis)."""
    if not ticker or not ticker.strip():
        return {"error": "A valid ticker symbol is required (e.g. AAPL, TSLA, MSFT)."}
    hist = yf.Ticker(ticker.upper()).history(period="1mo")
    if hist.empty:
        return {"error": f"No data found for ticker '{ticker}'. Check the symbol and try again."}
    hist.index = hist.index.strftime("%Y-%m-%d")
    hist = hist[["Open", "High", "Low", "Close", "Volume"]].dropna().round(2)
    rows = [f"{date}: Open={row.Open}, High={row.High}, Low={row.Low}, Close={row.Close}, Volume={int(row.Volume)}"
            for date, row in hist.iterrows()]
    prices = hist["Close"].tolist()
    return {
        "ticker": ticker.upper(),
        "daily_prices": "\n".join(rows),
        **generate_forecast_metrics(prices),
    }

@tool
def get_price_on_date(ticker: str, date: str) -> Dict[str, Any]:
    """Get the exact Open, High, Low, Close, Volume for a stock on a specific date. date format: YYYY-MM-DD (e.g. 2026-06-09)."""
    if not ticker or not ticker.strip():
        return {"error": "Ticker symbol required."}
    hist = yf.Ticker(ticker.upper()).history(period="3mo")
    hist.index = hist.index.strftime("%Y-%m-%d")
    if date not in hist.index:
        available = hist.index[-5:].tolist()
        return {"error": f"No data for {date}. Most recent available dates: {available}"}
    row = hist.loc[date].round(2)
    return {
        "ticker": ticker.upper(),
        "date": date,
        "open": float(row["Open"]),
        "high": float(row["High"]),
        "low": float(row["Low"]),
        "close": float(row["Close"]),
        "volume": int(row["Volume"]),
    }

@tool
def plot_forecast_chart(ticker: str, days: int = 7) -> str:
    """Plot historical closing prices plus a multi-day forecast for a single stock ticker. Use this when the user asks for a future price prediction chart or forecast plot."""
    if not ticker or not ticker.strip():
        return "Error: provide a ticker symbol."
    model_dir = _CACHE_DIR / ticker.upper()
    meta_file = _CACHE_DIR / f"{ticker.upper()}_meta.json"
    if not model_dir.exists() or not meta_file.exists():
        return (
            f"No trained model found for {ticker.upper()}. "
            f"Use the Train button in the UI to train it first."
        )

    hist = yf.Ticker(ticker.upper()).history(period="max")
    if hist.empty:
        return f"No data found for {ticker}."
    hist.index = hist.index.strftime("%Y-%m-%d")
    closes = hist["Close"].dropna()
    forecast = generate_multistep_forecast(ticker, closes.index.tolist(), closes.tolist(), days=days)

    from datetime import date, timedelta
    last_date = date.fromisoformat(closes.index[-1])
    future_dates = []
    d = last_date
    while len(future_dates) < len(forecast):  # use actual forecast length, not days param
        d += timedelta(days=1)
        if d.weekday() < 5:  # skip weekends
            future_dates.append(d.strftime("%Y-%m-%d"))

    display_closes = closes.iloc[-30:]  # show only last 30 days for readability

    # Bridge: connect last actual price to first forecast point so there's no visual gap
    bridge_dates = [display_closes.index[-1]] + future_dates
    bridge_values = [float(display_closes.iloc[-1])] + forecast

    fig, ax = plt.subplots(figsize=(11, 5), facecolor="white")
    ax.set_facecolor("white")
    ax.plot(display_closes.index, display_closes.values, color="#1f6feb", linewidth=2, label="Historical Close")
    ax.plot(bridge_dates, bridge_values, color="#e85d04", linewidth=2, linestyle="--", marker="o", markersize=5, label=f"{days}-Day Forecast")
    ax.axvline(x=display_closes.index[-1], color="#aaaaaa", linestyle=":", linewidth=1)

    all_labels = list(display_closes.index) + future_dates
    step = max(1, len(all_labels) // 8)
    ax.set_xticks(all_labels[::step])
    ax.set_xticklabels(all_labels[::step], rotation=45, ha="right")

    ax.set_title(f"{ticker.upper()} — Historical & {days}-Day Forecast", fontsize=13)
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig("/tmp/stock_chart.png", facecolor="white")
    plt.close(fig)

    import json as _json
    trained_on = "unknown"
    if meta_file.exists():
        try:
            trained_on = _json.loads(meta_file.read_text()).get("trained_on", "unknown")
        except Exception:
            pass

    return (
        f"Forecast chart generated for {ticker.upper()} with {days}-day projection. "
        f"Model last trained on: {trained_on}."
    )

@tool
def plot_price_chart(tickers: str) -> str:
    """Plot closing price trend chart for one or more comma-separated tickers (e.g. 'AAPL,MSFT,GOOGL') over the past month. Saves chart as a PNG and returns the file path."""
    symbols = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if not symbols:
        return "Error: provide at least one ticker symbol."

    fig, ax = plt.subplots(figsize=(10, 5))
    for symbol in symbols:
        hist = yf.Ticker(symbol).history(period="1mo")
        if hist.empty:
            continue
        hist.index = hist.index.strftime("%Y-%m-%d")
        closes = hist["Close"].dropna()
        ax.plot(closes.index, closes.values, marker="o", markersize=3, label=symbol)

    ax.set_title("Closing Price — Last 30 Days")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()

    fig.savefig("/tmp/stock_chart.png")
    plt.close(fig)
    return f"Chart generated for: {', '.join(symbols)}"

@tool
async def search_market_catalysts(ticker: str) -> str:
    """Search latest news and market developments for a stock ticker (e.g. AAPL, TSLA). Requires a valid ticker symbol."""
    await tavily_limiter.acquire()
    tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY", "mock-key"))
    
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None, 
        lambda: tavily.search(query=f"{ticker} stock breaking market news developments corporate", max_results=2)
    )
    return str(response)

@tool
async def trigger_training(tickers: str = "") -> str:
    """Start Autoformer model training for one or more tickers. Use this when the user says 'train', 'retrain', 'update the model', or similar. tickers: comma-separated list e.g. 'AAPL,NVDA', or leave empty for the default watchlist."""
    from training import pretrain_models, _training_in_progress, DEFAULT_WATCHLIST, CACHE_DIR
    from datetime import date as _date

    watchlist = [t.strip().upper() for t in tickers.split(",") if t.strip()] if tickers.strip() else DEFAULT_WATCHLIST
    today = _date.today().isoformat()

    running = [t for t in watchlist if t in _training_in_progress]
    if running:
        return f"{', '.join(running)} {'is' if len(running) == 1 else 'are'} already training. Please wait for it to finish."

    already_trained = [
        t for t in watchlist
        if (CACHE_DIR / f"{t}_meta.json").exists()
        and (CACHE_DIR / t).exists()
        and __import__("json").loads((CACHE_DIR / f"{t}_meta.json").read_text()).get("trained_on") == today
    ]
    to_train = [t for t in watchlist if t not in already_trained]

    if not to_train:
        return f"All models ({', '.join(already_trained)}) were already trained today. To force a retrain, say 'force retrain'."

    asyncio.create_task(pretrain_models(to_train))
    msg = f"Training started in the background for: {', '.join(to_train)}. This takes a few minutes per ticker."
    if already_trained:
        msg += f" (Skipped {', '.join(already_trained)} — already trained today.)"
    return msg


@tool
async def force_retrain(tickers: str = "") -> str:
    """Force retrain the Autoformer model from scratch, even if already trained today. Use when the user says 'force retrain', 'train again', 'retrain from scratch'."""
    from training import pretrain_models, _training_in_progress, DEFAULT_WATCHLIST

    watchlist = [t.strip().upper() for t in tickers.split(",") if t.strip()] if tickers.strip() else DEFAULT_WATCHLIST

    running = [t for t in watchlist if t in _training_in_progress]
    if running:
        return f"{', '.join(running)} {'is' if len(running) == 1 else 'are'} already training. Please wait."

    asyncio.create_task(pretrain_models(watchlist, force=True))
    return f"Force retraining started for: {', '.join(watchlist)}. Previous cached models will be replaced."


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]

tools = [list_available_tickers, extract_signal_analytics, get_price_on_date, plot_forecast_chart, plot_price_chart, search_market_catalysts, trigger_training, force_retrain]
tool_node = ToolNode(tools)


def build_system_prompt() -> SystemMessage:
    from datetime import date
    today = date.today().strftime("%B %d, %Y")
    return SystemMessage(content=(
        f"You are a quantitative financial research assistant. Today's date is {today}. "
        "For general questions (greetings, dates, non-financial topics), answer directly without using tools. "
        "When asked which stocks or tickers are available, use `list_available_tickers`. "
        "When asked about a price on a specific date, use `get_price_on_date` with the ticker and date in YYYY-MM-DD format. "
        "When asked about a stock's overall analysis OR a future/next-day price prediction, use `extract_signal_analytics`. "
        "Never try to use `get_price_on_date` for future dates — it only has historical data. "
        "NEVER call `plot_forecast_chart` or `plot_price_chart` unless the user's message contains the words 'plot', 'chart', or 'graph'. This is a strict rule — do not call these tools for any other reason. "
        "When the user asks to 'train', 'retrain', or 'update the model', use `trigger_training`. "
        "When the user says 'force retrain', 'train again', or 'train from scratch', use `force_retrain`. "
        "If the user asks about stocks but gives no ticker, ask which stock they mean."
    ))

model = ChatOllama(model="qwen2.5:7b", temperature=0.15).bind_tools(tools)

async def call_quant_agent(state: AgentState) -> Dict[str, Any]:
    messages = [build_system_prompt()] + state["messages"]
    response = await model.ainvoke(messages)
    return {"messages": [response]}

# Graph Architecture stays exactly the same!
workflow = StateGraph(AgentState)
workflow.add_node("quant_analyst", call_quant_agent)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "quant_analyst")
workflow.add_conditional_edges("quant_analyst", tools_condition)
workflow.add_edge("tools", "quant_analyst")

quant_graph_engine = workflow.compile()