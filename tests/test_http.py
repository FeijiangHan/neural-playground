import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from playground.api import Worker, create_app
from playground.domain import uid
from playground.settings import Settings


def wait_for(client, status):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        info = client.get("/api/model").json()
        if info["status"] == status:
            return info
        time.sleep(0.04)
    raise AssertionError(info)


def test_load_error_retry_reject_bad_requests(tmp_path):
    with TestClient(create_app(Settings(model_dir=str(tmp_path)))) as client:
        assert "NP_MODEL_DIR" in wait_for(client, "error")["error"]
        assert client.post("/api/model/retry").status_code == 200
        assert "NP_MODEL_DIR" in wait_for(client, "error")["error"]
        body = {"session_id": uid(), "job_id": uid(), "prompt": "private example"}
        assert (
            client.post("/api/runs", json=body, headers={"Origin": "https://example.org"}).status_code
            == 403
        )
        for extra in [
            {"prompt": "secret" * 1400},
            {"max_new_tokens": 0},
            {"mode": "other"},
            {"prompt": False},
            {"temperature": 1},
            {"sampling": {"temperature": 0}},
            {"sampling": {"top_p": 1.1}},
            {"sampling": {"top_k": -1}},
        ]:
            r = client.post("/api/runs", json={**body, **extra})
            assert r.status_code == 422 and "secret" not in r.text and "private example" not in r.text
        r = client.post("/api/runs", json=body)
        assert r.headers["cache-control"] == "no-store"
        assert r.json()["event"] == "error" and r.json()["code"] == 409
        assert "private example" not in r.text
        meta = {"session_id": uid(), "run_id": uid()}
        assert client.post("/api/export", json=meta).status_code == 422
        for gain in (-0.1, 100.01, "0"):
            edit = {"layer": 3, "kind": "full", "channel": 3, "gain": gain}
            assert (
                client.post("/api/edits", json={**meta, "step": 0, "changes": [edit]}).status_code
                == 422
            )


@pytest.mark.model
def test_live_http_two_jobs_and_clean_cancel(qwen):
    from playground.service import Workbench

    class Loaded(Worker):
        def start(self):
            self.bench = Workbench(qwen)
            self.info = {"status": "ready", **qwen.capabilities()}

    worker = Loaded(qwen.settings)
    with TestClient(create_app(worker=worker)) as client, ThreadPoolExecutor(max_workers=2) as pool:
        assert len(client.get("/api/model").json()["sites"]) == 48
        s1, s2 = uid(), uid()
        one = {
            "session_id": s1,
            "job_id": uid(),
            "prompt": "Test with spaces   and 🚇",
            "max_new_tokens": 96,
            "request_id": uid(),
        }
        two = {
            "session_id": s2,
            "job_id": uid(),
            "prompt": "from django.conf",
            "mode": "raw",
            "max_new_tokens": 8,
            "request_id": uid(),
        }

        def run(payload):
            r = client.post("/api/runs", json=payload)
            assert r.status_code == 200
            return [json.loads(line) for line in r.text.splitlines()]

        first = pool.submit(run, one)
        deadline = time.monotonic() + 10
        while (s1, one["job_id"]) not in worker.jobs:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        second = pool.submit(run, two)
        wrong = client.post("/api/cancel", json={"session_id": s2, "job_id": one["job_id"]})
        assert not wrong.json()["cancelled"]
        time.sleep(0.16)
        cancel = client.post("/api/cancel", json={"session_id": s1, "job_id": one["job_id"]})
        assert cancel.json()["cancelled"]
        partial, full = first.result(timeout=30), second.result(timeout=30)
        assert partial[-1]["finish"] == "stopped" and len(partial) < 98
        assert full[-1]["finish"] == "limit" and len(full) == 10
        for packets, payload in [(partial, one), (full, two)]:
            assert all(
                p["request_id"] == payload["request_id"]
                and p["job_id"] == payload["job_id"]
                and p["run_id"] == packets[0]["run_id"]
                for p in packets
            )
        other = {"session_id": s2, "run_id": full[0]["run_id"]}
        s = client.post(
            "/api/inspect", json={**other, "index": 2, "kind": "mlp", "layer": 4, "channel": 22}
        )
        assert s.json()["items"][0]["channel"] == 22
        r = client.post("/api/export", json={**other, "include_prompt": True})
        assert r.json()["run"]["prompt"]["text"] == two["prompt"]
        assert one["prompt"] not in r.text
        assert client.post("/api/clear", json={"session_id": s2}).status_code == 200
        assert client.post("/api/inspect", json={**other, "index": 0}).status_code == 409
        assert not worker.jobs and not threading.current_thread().name.startswith("neural")
