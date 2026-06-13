import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

load_dotenv()

from agents import quant_graph_engine
from training import CACHE_DIR, DEFAULT_WATCHLIST, _training_in_progress, pretrain_models

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

sessions: dict[str, list] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: str


@app.post("/chat")
async def chat(req: ChatRequest):
    history = sessions.get(req.session_id, [])
    history.append(HumanMessage(content=req.message))

    import time
    request_time = time.time()
    result = await quant_graph_engine.ainvoke({"messages": history})
    sessions[req.session_id] = result["messages"]

    reply = result["messages"][-1].content
    chart_path = Path("/tmp/stock_chart.png")
    has_chart = chart_path.exists() and chart_path.stat().st_mtime > request_time

    return {"response": reply, "has_chart": has_chart}


class TrainRequest(BaseModel):
    tickers: list[str] = []
    force: bool = False


@app.post("/train")
async def train(req: TrainRequest):
    watchlist = [t.upper() for t in req.tickers] if req.tickers else DEFAULT_WATCHLIST
    today = date.today().isoformat()

    running = [t for t in watchlist if t in _training_in_progress]
    if running:
        return {
            "status": "already_running",
            "message": f"{', '.join(running)} {'is' if len(running) == 1 else 'are'} already training. Please wait.",
        }

    if not req.force:
        already_trained = [
            t for t in watchlist
            if (CACHE_DIR / f"{t}_meta.json").exists()
            and (CACHE_DIR / t).exists()
            and json.loads((CACHE_DIR / f"{t}_meta.json").read_text()).get("trained_on") == today
        ]
        if already_trained:
            return {
                "status": "already_trained",
                "message": f"{', '.join(already_trained)} already trained today. Retrain anyway?",
                "watchlist": watchlist,
            }

    asyncio.create_task(pretrain_models(watchlist, force=req.force))
    return {"status": "started", "message": f"Training started for: {', '.join(watchlist)}"}

@app.get("/chart")
async def get_chart():
    chart_path = Path("/tmp/stock_chart.png")
    if chart_path.exists():
        return FileResponse(chart_path, media_type="image/png", headers={"Cache-Control": "no-store"})
    return {"error": "No chart available"}


@app.get("/")
async def root():
    return HTMLResponse(Path("static/index.html").read_text())
