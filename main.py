"""FastAPI backend for the lead generation CRM.

# SSE STREAMING — The /api/progress endpoint uses StreamingResponse with manual
# SSE formatting. The agent runs in a background thread and pushes messages to a
# thread-safe queue. The async SSE generator reads from that queue and yields
# formatted SSE events to the browser's EventSource.
"""

import asyncio
import json
import queue
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import agent
import database


# --------------------------------------------------------------------------- #
# App lifecycle
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    yield


app = FastAPI(lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #

class ResearchRequest(BaseModel):
    query: str
    max_leads: int = 5


class LeadUpdate(BaseModel):
    company_name: str | None = None
    website: str | None = None
    description: str | None = None
    industry: str | None = None
    email: str | None = None
    phone: str | None = None
    linkedin_url: str | None = None
    address: str | None = None
    status: str | None = None


class NoteCreate(BaseModel):
    content: str


# --------------------------------------------------------------------------- #
# Research endpoint + SSE progress stream
# --------------------------------------------------------------------------- #

@app.post("/api/research")
async def start_research(req: ResearchRequest):
    """Start a new agent research run. Returns 409 if one is already running."""
    if agent.current_job and agent.current_job.status in ("running",):
        raise HTTPException(409, "Research already in progress")

    job = agent.AgentJob(
        job_id=str(uuid.uuid4()),
        query=req.query,
        max_leads=req.max_leads,
    )
    # Set current_job before launching the thread so cancel works immediately
    agent.current_job = job

    # Launch the synchronous agent in a thread via the default executor
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, agent.run_agent, job)

    return {"job_id": job.job_id, "status": "started"}


@app.post("/api/research/cancel")
async def cancel_research():
    """Cancel the current research run."""
    job = agent.current_job
    if not job or job.status != "running":
        raise HTTPException(404, "No active research to cancel")
    job.cancel()
    return {"ok": True}


@app.get("/api/progress")
async def progress_stream():
    """SSE endpoint that streams agent progress messages."""

    async def event_generator():
        while True:
            job = agent.current_job
            if job is None:
                # No active job — send a waiting event then close
                yield f"data: {json.dumps({'type': 'waiting', 'message': 'No active job'})}\n\n"
                await asyncio.sleep(1)
                continue

            try:
                msg = job.progress.get_nowait()
                yield f"data: {json.dumps(msg)}\n\n"
                if msg["type"] in ("done", "error"):
                    return
            except queue.Empty:
                # No messages yet — send heartbeat to keep connection alive
                yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
                await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------------------------------- #
# CRUD endpoints
# --------------------------------------------------------------------------- #

@app.get("/api/leads")
async def list_leads(status: str | None = Query(None)):
    return database.get_leads(status)


@app.get("/api/leads/{lead_id}")
async def get_lead(lead_id: int):
    lead = database.get_lead(lead_id)
    if not lead:
        raise HTTPException(404, "Lead not found")
    return lead


@app.put("/api/leads/{lead_id}")
async def update_lead(lead_id: int, update: LeadUpdate):
    data = {k: v for k, v in update.model_dump().items() if v is not None}
    if not data:
        raise HTTPException(400, "No fields to update")
    if not database.update_lead(lead_id, data):
        raise HTTPException(404, "Lead not found")
    return {"ok": True}


@app.delete("/api/leads/{lead_id}")
async def delete_lead(lead_id: int):
    if not database.delete_lead(lead_id):
        raise HTTPException(404, "Lead not found")
    return {"ok": True}


@app.post("/api/leads/{lead_id}/notes")
async def add_note(lead_id: int, note: NoteCreate):
    lead = database.get_lead(lead_id)
    if not lead:
        raise HTTPException(404, "Lead not found")
    note_id = database.add_note(lead_id, note.content)
    return {"id": note_id}


# --------------------------------------------------------------------------- #
# Static files — MUST be last so API routes take priority
# --------------------------------------------------------------------------- #

app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
