"""Loopback research laboratory backed by the actual simulator and pilot weights."""
from dataclasses import asdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import Random
from statistics import mean
from urllib.parse import parse_qs, urlsplit
import json

import torch

from .pilot import choose, configure_cpu, file_hash, load_model, lexical_predictions, source_hash
from .polyground import paired
from .polytext import ANSWERS, SPLIT_START, batch, sample
from .polyworld import ACTIONS, World, Spec
from .reader_study import digest as reader_digest, model_for
from .navigation_repair import digest as repair_digest

ASSETS = Path(__file__).with_name("web")


class Lab:
    def __init__(self, receipt):
        self.receipt = receipt
        self.evidence = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else None
        self.runs = {run["checkpoint"]: run for run in self.evidence["runs"]} if self.evidence else {}
        if self.evidence and self.evidence["source_sha256"] != source_hash():
            raise ValueError("receipt source hash differs from the laboratory runtime")
        self.reader_path = receipt.parent.parent / "reader-v1" / "receipt.json"
        self.reader_evidence = (json.loads(self.reader_path.read_text(encoding="utf-8"))
                                if self.reader_path.is_file() else None)
        if self.reader_evidence and self.reader_evidence["source_sha256"] != reader_digest():
            raise ValueError("reader study receipt source hash mismatch")
        self.repair_path = receipt.parent.parent / "navigation-repair.json"
        self.repair_evidence = (json.loads(self.repair_path.read_text(encoding="utf-8"))
                                if self.repair_path.is_file() and self.evidence else None)
        if self.repair_evidence and (self.repair_evidence["source_sha256"] != repair_digest()
                                     or self.repair_evidence["pilot_sha256"] != file_hash(receipt)):
            self.repair_evidence = None
        configure_cpu()

    @lru_cache(maxsize=12)
    def model(self, key, kind):
        run = self.runs.get(key)
        if run is None or run["kind"] != kind or Path(key).name != key:
            raise ValueError("select a checkpoint from the corresponding model list")
        path = self.receipt.parent / key
        if file_hash(path) != run["sha256"]:
            raise ValueError("checkpoint hash mismatch")
        return load_model(path)[0]

    @lru_cache(maxsize=9)
    def study_model(self, key):
        run = next((r for r in (self.reader_evidence or {}).get("runs", [])
                    if r["file"] == key and Path(key).name == key), None)
        if run is None:
            raise ValueError("unknown reader study checkpoint")
        checkpoint = self.reader_path.parent / run["file"]
        if file_hash(checkpoint) != run["sha256"]:
            raise ValueError("reader study checkpoint hash mismatch")
        model = model_for(run["arm"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model.eval()

    def results(self):
        if self.evidence is None:
            return {"available": False, "runs": [], "baselines": {}}
        return {"available": True, "runs": [{k: v for k, v in r.items() if k != "cases"}
                                            for r in self.evidence["runs"]],
                "comparisons": self.evidence["comparisons"],
                "navigation_repair": ({**{k: v for k, v in self.repair_evidence.items()
                                          if k not in {"runs", "reactive_cases"}},
                                       "runs": [{k: v for k, v in r.items() if k != "cases"}
                                                for r in self.repair_evidence["runs"]]}
                                      if self.repair_evidence else None),
                "reader_study": ({**{k: v for k, v in self.reader_evidence.items() if k != "runs"},
                                  "runs": [{k: v for k, v in r.items() if k != "cases"}
                                           for r in self.reader_evidence["runs"]]}
                                 if self.reader_evidence else None),
                "baselines": {kind: {name: {p: mean(c["success"] for c in cases)
                                            for p, cases in profiles.items()}
                                     for name, profiles in controls.items()}
                              for kind, controls in self.evidence["baselines"].items()}}

    @torch.inference_mode()
    def world(self, q):
        seed = int(q.get("seed", "17"))
        width, height = int(q.get("width", "18")), int(q.get("height", "13"))
        switch = int(q.get("switch", "8")) or None
        spec = Spec(width, height, q.get("geometry", "island"), float(q.get("density", ".18")),
                    switch, float(q.get("noise", "0")))
        env, rng = World(spec, seed), Random(seed ^ 3901)
        key = q.get("policy", "oracle")
        policy = key if key in {"oracle", "random", "reactive", "manual"} else self.model(key, "world")
        manual = [int(a) for a in q["moves"].split(",")] if q.get("moves") else []
        if len(manual) > env.limit:
            raise ValueError("manual move history exceeds episode limit")
        map_rows = ["".join("." if env.contains((x, y)) else " " for x in range(width))
                    for y in range(height)]
        frames = []
        stopped = min(env.limit, 600) if policy != "manual" else len(manual)
        for tick in range(stopped+1):
            action = None
            shown = env.observe()
            if not env.done and tick < stopped:
                action = manual[tick] if policy == "manual" else choose(env, policy, rng)
            instructions = paired(env, q.get("language", "en")) if tick == 0 or policy == "manual" else None
            frame = {"position": env.pos, "closed": env.closed, "action": action,
                     "sensor": shown, "pair": instructions}
            if not isinstance(policy, str):
                frame["probabilities"] = policy(torch.tensor(shown)).softmax(-1).tolist()
            frames.append(frame)
            if action is None:
                break
            env.step(action)
        return {"world": env.snapshot(), "mask": map_rows, "frames": frames, "actions": ACTIONS,
                "preview_limit": not env.done and policy != "manual" and stopped < env.limit}

    @torch.inference_mode()
    def text(self, q):
        split = q.get("split", "test")
        task = sample(SPLIT_START[split]+int(q.get("index", "17")), split, q.get("language", "en"),
                      int(q.get("length", "48")), q.get("genre", "ledger"))
        value = {k: v for k, v in asdict(task).items() if k not in {"tokens", "records"}}
        value["tokens"] = len(task.tokens)
        value["answer"] = ANSWERS[task.answer]
        value["predictions"] = {k: ANSWERS[lexical_predictions(task, k)] for k in ("last", "bag")}
        key = q.get("reader")
        if key:
            model = self.study_model(key.removeprefix("study/")) if key.startswith("study/") else self.model(key, "text")
            tokens, lengths, _ = batch([task])
            probabilities = model(tokens, lengths).softmax(1)[0]
            value["predictions"]["reader"] = ANSWERS[int(probabilities.argmax())]
            value["probabilities"] = dict(zip(ANSWERS, probabilities.tolist()))
        return value


def serve_lab(port, receipt):
    lab = Lab(receipt)

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, mime, status=200, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def reply(self, obj, status=200):
            self.send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8",
                      status)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/favicon.ico":
                self.send(b"", "image/x-icon", 204)
                return
            assets = {"/": ("index.html", "text/html"), "/lab.css": ("lab.css", "text/css"),
                      "/lab.js": ("lab.js", "text/javascript")}
            if url.path in assets:
                filename, mime = assets[url.path]
                self.send((ASSETS / filename).read_bytes(), mime + "; charset=utf-8")
                return
            q = {key: values[-1] for key, values in parse_qs(url.query).items()}
            try:
                if url.path == "/api/world":
                    self.reply(lab.world(q))
                elif url.path == "/api/text":
                    self.reply(lab.text(q))
                elif url.path == "/api/results":
                    self.reply(lab.results())
                elif url.path == "/api/receipt" and lab.evidence:
                    self.send(receipt.read_bytes(), "application/json", headers={
                        "Content-Disposition": 'attachment; filename="polymorph-pilot-receipt.json"'})
                elif url.path == "/api/reader-receipt" and lab.reader_evidence:
                    self.send(lab.reader_path.read_bytes(), "application/json", headers={
                        "Content-Disposition": 'attachment; filename="polymorph-reader-receipt.json"'})
                elif url.path == "/api/navigation-receipt" and lab.repair_evidence:
                    self.send(lab.repair_path.read_bytes(), "application/json", headers={
                        "Content-Disposition": 'attachment; filename="polymorph-navigation-receipt.json"'})
                else:
                    self.reply({"error": "Unknown laboratory endpoint"}, 404)
            except (KeyError, ValueError, TypeError) as exc:
                self.reply({"error": str(exc)}, 400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"POLYMORPH Lab at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()

