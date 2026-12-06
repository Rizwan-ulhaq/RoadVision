"""FastAPI dashboard and API for the Parking & Traffic Monitoring System."""
from __future__ import annotations
import csv
import io
import json
import time
from pathlib import Path

from fastapi import FastAPI, Query, WebSocket
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .events import EventDetector
from .storage import Store

BASE = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE / "configs" / "example.yaml"


def create_app(config_path=CONFIG_PATH, db_path=None) -> FastAPI:
    cfg = Config.load(config_path)
    store = Store(db_path or (BASE / cfg.db_path))
    app = FastAPI(title="RoadVision — Parking and Traffic Monitoring System")
    app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")
    results_dir = BASE / "results"
    results_dir.mkdir(exist_ok=True)
    app.mount("/results", StaticFiles(directory=str(results_dir)), name="results")
    app.state.cfg, app.state.store = cfg, store

    def overview():
        totals = store.count_totals()
        counted = sum(r["n"] for r in totals)
        flow = store.flow()
        latest = flow[-1]["vehicles"] if flow else 0
        sessions = store.sessions()
        open_sessions = [s for s in sessions if s["exit_ts"] is None]
        occupied_slots = {s["slot_id"] for s in open_sessions}
        total_slots = len(cfg.slots)
        events = store.recent_events(500)
        return {
            "free_slots": total_slots - len(occupied_slots),
            "total_slots": total_slots,
            "vehicles_counted": counted,
            "congestion_level": EventDetector.congestion_level(latest, cfg.congestion_vehicle_threshold),
            "vehicles_in_view": latest,
            "active_events": len(events),
            "counts": totals,
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (BASE / "templates" / "dashboard.html").read_text(encoding="utf-8")

    @app.get("/api/overview")
    def api_overview():
        return overview()

    @app.get("/api/slots")
    def api_slots():
        sessions = store.sessions()
        open_map = {s["slot_id"]: s for s in sessions if s["exit_ts"] is None}
        out = []
        for slot in cfg.slots:
            s = open_map.get(slot.slot_id)
            out.append({"slot_id": slot.slot_id, "polygon": slot.polygon,
                        "occupied": s is not None,
                        "track_id": s["track_id"] if s else None,
                        "plate": s["plate"] if s else None,
                        "entry_ts": s["entry_ts"] if s else None})
        return out

    @app.get("/api/counts")
    def api_counts(class_name: str = Query(""), direction: str = Query("")):
        rows = store.count_totals()
        if class_name:
            rows = [r for r in rows if r["class_name"] == class_name]
        if direction:
            rows = [r for r in rows if r["direction"] == direction]
        return rows

    @app.get("/api/flow")
    def api_flow():
        return store.flow()

    @app.get("/api/plates")
    def api_plates(q: str = Query("")):
        return store.search_plates(q)

    @app.get("/api/events")
    def api_events(severity: str = Query("")):
        rows = store.recent_events(200)
        if severity:
            rows = [r for r in rows if r["severity"] == severity]
        return rows

    @app.get("/api/forecast")
    def api_forecast():
        flow = [r["vehicles"] for r in store.flow()]
        fc_file = BASE / "results" / "forecast_eval.json"
        saved = json.loads(fc_file.read_text()) if fc_file.exists() else None
        if len(flow) >= 40:
            from .forecasting import FlowForecaster
            forecaster = FlowForecaster(epochs=30)
            metrics = forecaster.fit_evaluate(flow)
            return {"source": "recorded flow", **metrics}
        if saved:
            return {"source": "evaluation run on the recorded-pattern series",
                    "mae": saved["mae"], "rmse": saved["rmse"],
                    "baseline_mae": saved["baseline_mae"],
                    "baseline_rmse": saved["baseline_rmse"],
                    "actual": saved.get("actual", []),
                    "predicted": saved.get("predicted", [])}
        return {"source": None, "message": "Not enough flow data recorded yet."}

    @app.get("/api/intersection")
    def api_intersection():
        queues = store.latest_queues()
        from .signals import recommend_green_times
        recommendation = recommend_green_times(queues) if queues else {}
        violations = [e for e in store.recent_events(200)
                      if e["type"] == "red_light_violation"]
        return {"signal": store.latest_signal(),
                "queues": queues,
                "recommended_green_s": recommendation,
                "violations": violations,
                "note": "Timing values are recommendations from recorded queues. "
                        "RoadVision does not control real signals."}

    @app.get("/api/signs")
    def api_signs(q: str = Query("")):
        return store.signs(q)

    @app.get("/api/export/signs.csv")
    def export_signs():
        return csv_response(store.signs(""),
                            ["ts", "label", "class_id", "confidence", "uncertain", "scene"])

    def csv_response(rows, fields):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})
        return PlainTextResponse(buf.getvalue(), media_type="text/csv")

    @app.get("/api/export/counts.csv")
    def export_counts():
        return csv_response(store.count_totals(), ["class_name", "direction", "n"])

    @app.get("/api/export/plates.csv")
    def export_plates():
        return csv_response(store.search_plates(""),
                            ["track_id", "plate", "confidence", "uncertain", "ts"])

    @app.get("/api/export/events.csv")
    def export_events():
        return csv_response(store.recent_events(500),
                            ["ts", "type", "severity", "track_id", "detail"])

    @app.websocket("/ws/stats")
    async def ws_stats(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await ws.send_json(overview())
                import asyncio
                await asyncio.sleep(2)
        except Exception:
            return

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
