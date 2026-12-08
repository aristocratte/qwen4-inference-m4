#!/usr/bin/env python3
"""A fake Splash, to test `qwen4 serve` and its view without loading a model: it writes Splash-like log lines and
answers /ready, /status and /v1/models on --port. It loads, serves two requests, waits for memory once, reports an
error, releases its weights, then waits for SIGTERM, or exits by itself after FAKE_SECONDS seconds.
serve/try-fake.sh runs `qwen4 serve` against it.
"""
import http.server
import json
import os
import signal
import sys
import threading
import time

port = int(sys.argv[sys.argv.index("--port") + 1])
state = {"ready": False, "active": None, "released": False, "read": 0}


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/ready":
            code, body = (200, {"ready": True}) if state["ready"] else (503, {"ready": False})
        elif self.path == "/status":
            state["read"] += 900_000_000 if state["active"] else 0
            code, body = 200, {"ready": state["ready"], "weights": {"released": state["released"]},
                               "active_requests": [state["active"]] if state["active"] else [],
                               "thermal_state": "fair" if state["read"] > 20e9 else "nominal",
                               "memory_governor": {"accounts": [{"name": "experts", "current_bytes": 5022885136}]},
                               "streamed_experts": {"decode": {"hit_rate": 0.9521}}, "disk": {"weights_read_bytes": state["read"]}}
        elif self.path == "/v1/models":
            code, body = 200, {"data": [{"id": "qwen4-35b-a3b"}]}
        else:
            code, body = 404, {}
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))

log("Loading · local/qwen4")
time.sleep(1.5)
log("Weights loaded in 1.66 s.")
for step in range(0, 12, 3):
    log(f"Warming up · {step} of 11 steps")
    time.sleep(0.7)
state["ready"] = True
log(f"Ready · local/qwen4 · context 128K · text only · http://127.0.0.1:{port}")
time.sleep(2)

for rid, prompt, cached, output in ((1, 36579, 4096, 180), (2, 38211, 36544, 420)):
    log(f"Started · request {rid} · input {prompt:,} · cached {cached:,} · reuse ended: nothing matched · effort xhigh · thinking on")
    done, t0 = cached, time.time()
    while done < prompt:
        state["active"] = {"id": rid, "phase": "prefill", "prompt_tokens": prompt, "prompt_processed": done,
                           "generated_tokens": 0}
        time.sleep(0.5)
        done = min(prompt, done + 2048)
    read_s = time.time() - t0
    for generated in range(0, output, 24):
        state["active"] = {"id": rid, "phase": "decode", "prompt_tokens": prompt, "prompt_processed": prompt,
                           "generated_tokens": generated}
        time.sleep(0.5)
    state["active"] = None
    log(f"Done · request {rid} · input {prompt:,} · cached {cached:,} · output {output} · tools 4·f088f416 · "
        f"TTFT {read_s:.1f}s · 47.3 tok/s · 3.1 tok/cycle")
    time.sleep(1.5)

log("Memory: host claim needs 623.5 MiB: pending, took cache 0.0 cache 0.0 (19.8 MiB now, 0.0 later)")
time.sleep(7)
log("Memory: host claim needs 603.8 MiB: met, took cache 603.8 (603.8 MiB now, 0.0 later)")
log("Error · request 3 · test error from the fake engine")
log("Weights released after 1800 s without a request; the next request restores them")
state["released"] = True
end = time.time() + float(os.environ.get("FAKE_SECONDS", "600"))
while time.time() < end:
    time.sleep(0.5)
