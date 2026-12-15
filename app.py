import json
import logging
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pipeline import run_research_pipeline, stream_research_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Multi-Agent Research Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=300)


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page studio frontend."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Lightweight health check endpoint."""
    return {"status": "ok"}


@app.post("/api/research")
async def create_research_report(payload: ResearchRequest) -> dict[str, str]:
    """Run the full multi-agent research pipeline synchronously and return JSON."""
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please provide a non-empty research topic.")

    try:
        return await run_in_threadpool(run_research_pipeline, topic)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Research pipeline failed")
        raise HTTPException(status_code=500, detail=f"Research pipeline failed: {exc}") from exc


@app.post("/api/research/stream")
def stream_research_report(payload: ResearchRequest) -> StreamingResponse:
    """Stream step-by-step Server-Sent Events while running the research pipeline."""
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please provide a non-empty research topic.")

    def event_generator() -> Iterator[str]:
        try:
            for item in stream_research_pipeline(topic):
                yield f"data: {json.dumps(item)}\n\n"
        except Exception as exc:
            logger.exception("Streaming research pipeline failed")
            yield f"data: {json.dumps({'event': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
