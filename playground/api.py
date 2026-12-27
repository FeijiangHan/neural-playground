"""FastAPI surface. Use one Uvicorn process per GPU."""

import asyncio
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import contracts as c
from .domain import Conflict
from .settings import MODEL, REVISION, Settings

log = logging.getLogger("uvicorn.error")
dist = Path(__file__).resolve().parents[1] / "web" / "dist"


def problem(exc):
    if isinstance(exc, Conflict):
        return 409, str(exc)
    if isinstance(exc, (ValueError, IndexError)):
        return 422, str(exc)
    if "out of memory" in str(exc).lower():
        return 503, "Out of memory. Close other GPU apps or reduce the prompt length and retry."
    log.error("Model task failed (%s).", type(exc).__name__)
    return 500, "The inference worker could not finish. Check the model and retry."


class Worker:
    def __init__(self, settings):
        self.settings = settings
        self.jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="neural")
        self.bench = None
        self.info = {"status": "starting"}

    def start(self):
        self.info = {
            "status": "loading",
            "checkpoint": MODEL,
            "revision": REVISION,
            "location": self.settings.location,
        }
        self.pool.submit(self._load)

    def _load(self):
        try:
            from .model import Qwen
            from .service import Workbench

            self.bench = Workbench(Qwen(self.settings))
            self.info = {"status": "ready", **self.bench.model.capabilities(), **self.bench.features()}
        except Exception as exc:  # noqa: BLE001 -- loading must always publish a recoverable status
            log.error("Load failed (%s): %s", type(exc).__name__, str(exc)[:500])
            message = "Check NP_MODEL_DIR, the pinned weights and the available memory. Run python -m tools.download if needed."
            if "out of memory" in str(exc).lower():
                message = "Out of memory. Free the GPU or restart with NP_DTYPE=bfloat16 on supported hardware."
            elif isinstance(exc, (ValueError, RuntimeError)) and len(str(exc)) < 240:
                message = str(exc)
            self.info = {**self.info, "status": "error", "error": message}

    def ready(self):
        if self.info.get("status") != "ready" or not self.bench:
            raise Conflict("The model is not ready. Wait for loading or retry.")

    def call(self, fn, req):
        self.ready()
        return {
            "request_id": req.request_id,
            "run_id": getattr(req, "run_id", None),
            **getattr(self.bench, fn)(req),
        }

    async def one(self, fn, req):
        try:
            return await asyncio.get_running_loop().run_in_executor(self.pool, self.call, fn, req)
        except Exception as exc:  # noqa: BLE001 -- sanitize errors at the HTTP boundary
            code, detail = problem(exc)
            return JSONResponse({"detail": detail, "request_id": req.request_id}, code)

    def stream(self, fn, req):
        key = (req.session_id, req.job_id)
        if key in self.jobs:
            return JSONResponse({"detail": "Choose a new job ID."}, 409)
        if len(self.jobs) >= 12:
            return JSONResponse({"detail": "The model queue is full. Try again shortly."}, 429)
        flag = self.jobs[key] = threading.Event()
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def send(kind, **values):
            event = {"event": kind, "request_id": req.request_id, "job_id": req.job_id, **values}
            data = json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            loop.call_soon_threadsafe(queue.put_nowait, data)

        def execute():
            try:
                self.ready()
                getattr(self.bench, fn)(req, send, flag.is_set)
            except Exception as exc:  # noqa: BLE001 -- the NDJSON client needs a terminal event
                code, detail = problem(exc)
                send("error", run_id=getattr(req, "run_id", None), code=code, detail=detail)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def body():
            try:
                self.pool.submit(execute)
                while (packet := await queue.get()) is not None:
                    yield packet
            finally:
                flag.set()
                self.jobs.pop(key, None)

        return StreamingResponse(
            body(),
            media_type="application/x-ndjson",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"},
        )

    def cancel(self, req):
        flag = self.jobs.get((req.session_id, req.job_id))
        if flag:
            flag.set()
        return {"job_id": req.job_id, "request_id": req.request_id, "cancelled": bool(flag)}


def create_app(settings=None, worker=None):
    w = worker or Worker(settings or Settings.env())

    @asynccontextmanager
    async def lifespan(_):
        w.start()
        try:
            yield
        finally:
            for event in tuple(w.jobs.values()):
                event.set()
            w.pool.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="Neural Playground", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.worker = w

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Do not permit a third-party page to submit prompts through this host.
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Use this app from its own origin."}, 403)
        size = request.headers.get("content-length")
        if size and (not size.isdecimal() or int(size) > 131072):
            return JSONResponse({"detail": "This request is too large."}, 413)
        result = await call_next(request)
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["Referrer-Policy"] = "no-referrer"
        result.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        if request.url.path.startswith("/api"):
            result.headers["Cache-Control"] = "no-store"
        return result

    @app.exception_handler(RequestValidationError)
    async def invalid(_request, exc):
        e = exc.errors()[0]
        field = ".".join(map(str, e["loc"][1:]))
        return JSONResponse({"detail": f"{field} — {e['msg']}"}, 422)

    @app.get("/api/model")
    async def model():
        return w.info

    @app.post("/api/model/retry")
    async def retry():
        if w.info["status"] == "error":
            w.start()
        return w.info

    @app.post("/api/runs")
    async def runs(req: c.Start):
        return w.stream("run", req)

    @app.post("/api/inspect")
    async def inspect(req: c.Inspect):
        return await w.one("inspect", req)

    @app.post("/api/reference")
    async def reference(req: c.Reference):
        return await w.one("reference", req)

    @app.post("/api/concepts")
    async def concepts(req: c.Concepts):
        return await w.one("concepts", req)

    @app.post("/api/reading")
    async def reading(req: c.Reading):
        return w.stream("reading", req)

    @app.post("/api/compare-input")
    async def compare_input(req: c.CompareInput):
        return w.stream("reading", req)

    @app.post("/api/contrast")
    async def contrast(req: c.Contrast):
        return w.stream("contrast", req)

    @app.post("/api/draft")
    async def draft(req: c.Draft):
        return w.stream("contrast", req)

    @app.post("/api/read-input")
    async def input_measurement(req: c.ReadInput):
        return await w.one("read_input", req)

    @app.post("/api/investigate")
    async def investigate(req: c.Investigate):
        return w.stream("investigate", req)

    @app.post("/api/region")
    async def region(req: c.Region):
        return await w.one("region", req)

    @app.post("/api/transfer")
    async def transfer(req: c.Transfer):
        return w.stream("transfer", req)

    @app.post("/api/recheck")
    async def recheck(req: c.Recheck):
        return w.stream("recheck", req)

    @app.post("/api/sweep")
    async def sweep(req: c.Follow):
        return w.stream("sweep", req)

    @app.post("/api/follow")
    async def follow(req: c.Follow):
        return w.stream("follow", req)

    @app.post("/api/trace")
    async def trace(req: c.Trace):
        return await w.one("trace", req)

    @app.post("/api/edits")
    async def edits(req: c.TestEdit):
        return await w.one("edit", req)

    @app.post("/api/lenses")
    async def lenses(req: c.LensRequest):
        return await w.one("lenses", req)

    @app.post("/api/pairs")
    async def pairs(req: c.Pair):
        return w.stream("pairs", req)

    @app.post("/api/pairs/check")
    async def check_prompt(req: c.PairCheck):
        return w.stream("pairs", req)

    @app.post("/api/search")
    async def search(req: c.Search):
        return w.stream("search", req)

    @app.post("/api/branches")
    async def branches(req: c.Create):
        return w.stream("branch", req)

    @app.post("/api/cancel")
    async def cancel(req: c.Job):
        return w.cancel(req)

    @app.post("/api/export")
    async def export(req: c.Export):
        return await w.one("export", req)

    @app.post("/api/clear")
    async def clear(req: c.Request):
        for (sid, _), flag in w.jobs.items():
            if sid == req.session_id:
                flag.set()
        return await w.one("clear", req)

    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="client")
    else:

        @app.get("/")
        async def no_web():
            return {
                "status": "API running",
                "build": "In web/ run npm ci and npm run build, then restart.",
            }

    return app


app = create_app()
