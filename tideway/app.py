"""Independent WebSocket scenarios and one shared, optional draft gauge."""
import asyncio
import math
import os
import secrets
import time
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .model import Case, Reading, Stream, balance, solve

app = FastAPI(title="Tideway | Floating dock twin")
latest = None


@app.get("/health")
def health():
    return {"status": "ok", "sensor_enabled": bool(os.getenv("TIDEWAY_TOKEN"))}


@app.post("/api/solve")
def analyze(case: Case):
    target, fraction = balance(case)
    return {**solve(case), "target_t": target, "fraction": fraction}


@app.post("/api/readings", status_code=202)
async def ingest(sample: Reading, authorization: str = Header("")):
    global latest
    token = os.getenv("TIDEWAY_TOKEN")
    if not token or not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(403, "Sensor input disabled or unauthorized")
    latest = (time.monotonic(), time.time(), sample.forward_port_m)
    return {"received": latest[1]}


def frame(case, elapsed, plan):
    target, fraction = plan
    progress = min(elapsed/6, 1) if case.mode == "balance" else 0
    tanks = tuple(a + (b-a)*progress for a, b in zip(case.tanks, target))
    state = solve(case.model_copy(update={"tanks": tanks}))
    tip = state["corner_m"][0]
    stamp, gauge, status = time.time(), None, "Synthetic gauge"
    if case.mode == "external":
        if not os.getenv("TIDEWAY_TOKEN"):
            status = "Input disabled"
        elif latest is None or time.monotonic() - latest[0] > 5:
            status = "Gauge stale or missing"
        else:
            _, stamp, gauge = latest
            status = "External gauge"
    else:
        bias = .35*min(1, elapsed/10) if case.mode == "drift" else 0
        gauge = tip + bias + .015*math.sin(elapsed*2.2)
    return dict(**state, status=status, timestamp=stamp, gauge_m=gauge,
                residual_m=None if gauge is None else gauge-tip,
                fraction=fraction, progress=progress)


@app.websocket("/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    try:
        try:
            case = Stream.model_validate_json(await asyncio.wait_for(ws.receive_text(), 10))
        except (ValueError, TimeoutError):
            await ws.close(code=1008)
            return
        plan = balance(case)
        start = time.monotonic()
        while True:
            await ws.send_json(frame(case, time.monotonic()-start, plan))
            try:
                await asyncio.wait_for(ws.receive_text(), .125)
                await ws.close(code=1008)
                return
            except TimeoutError:
                pass
    except WebSocketDisconnect:
        pass


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
