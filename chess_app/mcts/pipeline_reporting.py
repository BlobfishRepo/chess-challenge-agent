"""One read-only dashboard for both variants and every stage of a learning pipeline."""
import argparse
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
from threading import Event, Lock, Thread

from chess_app.mcts.extensive_reporting import read_data, page as run_page, plots, svg_plot
from chess_app.mcts.learning_pipeline import manifest_path, read_json, stage_status, SUCCESS


FAILED_SCHEDULER = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}


def scheduler_status(document):
    jobs = [s["job_id"] for s in document["stages"] if s.get("job_id")]
    result = {}
    if not jobs:
        return result
    commands = (("sacct", ["-n", "-P", "-j", ",".join(jobs), "--format=JobIDRaw,State,ExitCode"]),
                ("squeue", ["-h", "-j", ",".join(jobs), "-o", "%i|%T|%R"]))
    for name, arguments in commands:
        if not shutil.which(name):
            continue
        try:
            output = subprocess.run([name, *arguments], capture_output=True, text=True, check=True, timeout=5).stdout
            for line in output.splitlines():
                fields = line.strip().split("|")
                if len(fields) >= 3 and fields[0] in jobs:
                    result[fields[0]] = {"state": fields[1].split()[0].rstrip("+"),
                                          "detail": fields[2], "source": name}
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def read_pipeline(path, scheduler=None):
    document = read_json(manifest_path(path))
    if document is None:
        raise FileNotFoundError("Pipeline manifest is not present")
    root, rows, by_id = Path(document["root"]), [], {}
    scheduler = scheduler or {}
    for stage in document["stages"]:
        status = stage_status(root, stage["id"])
        actual = scheduler.get(stage.get("job_id"), {})
        blocked = any(by_id[key]["state"] in {"failed", "blocked", "cancelled"} for key in stage["dependencies"])
        state = status.get("state", "queued" if stage.get("job_id") else "planned")
        if actual.get("state") in FAILED_SCHEDULER:
            state = "blocked" if blocked else "cancelled" if actual["state"] == "CANCELLED" else "failed"
        elif not status:
            if blocked:
                state = "blocked"
            elif actual.get("state") == "COMPLETED":
                state = "failed"  # A zero scheduler exit alone cannot qualify a stage.
            elif actual.get("state") == "RUNNING":
                state = "starting"
        row = dict(stage, **{key: value for key, value in status.items() if key != "state"}, state=state, scheduler=actual)
        rows.append(row)
        by_id[stage["id"]] = row
    selected = {}
    for stage in rows:
        if stage.get("kind", "train") == "train" and stage.get("run") and (Path(stage["run"]) / "progress.json").is_file():
            selected[stage["variant"]] = {"stage": stage["id"], "state": stage["state"], "data": read_data(Path(stage["run"]))}
    state = ("submission_failed" if document["submission"] == "failed" else
             "cancelled" if document.get("cancel_requested") else
             "stopped" if any(s["state"] in {"failed", "blocked", "cancelled"} for s in rows) else
             "finished" if all(s["state"] in SUCCESS for s in rows) else
             "running" if any(s["state"] in {"running", "starting"} for s in rows) else "queued")
    return {"pipeline": document, "state": state, "stages": rows, "selected": selected}


def page(data):
    cells = []
    for stage in data["stages"]:
        run = (f'<a href="/run/{stage["id"]}">open graphs</a>' if stage.get("run") else "")
        detail = stage.get("error") or stage.get("stop_reason") or stage.get("scheduler", {}).get("detail", "")
        if stage.get("scheduler", {}).get("state") in FAILED_SCHEDULER:
            detail = stage["scheduler"]["state"] + ": " + stage["scheduler"].get("detail", "")
        cells.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in
            (stage["id"], stage.get("job_id", ""), stage["state"], detail)) + f"<td>{run}</td></tr>")
    panels = []
    for stage in data["stages"]:
        if stage.get("kind") in {"foundation", "confirmation"} and stage.get("run"):
            progress = read_json(Path(stage["run"]) / "progress.json")
            if progress:
                panels.append(f'<section><h2>{html.escape(stage["id"])}</h2><pre>{html.escape(json.dumps(progress, indent=2))}</pre></section>')
    for variant, selection in data["selected"].items():
        run = selection["data"]
        progress = run["progress"]
        status = {key: progress.get(key) for key in ("phase", "attempts", "completed", "elapsed_seconds",
            "value_search_weight", "value_gate", "learning_evidence", "stop_reason")}
        panels.append(f'<section><h2>{html.escape(selection["stage"])}</h2><pre>{html.escape(json.dumps(status, indent=2))}</pre><div class="grid">')
        for name, (rows, series, title) in plots(run).items():
            if name in {"playing_development", "fixed_development", "training_value", "search_value_weight"}:
                panels.append(svg_plot(rows, "elapsed_hours", series, title))
        panels.append("</div></section>")
    return f'''<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>Chess learning pipeline</title><style>body{{font:15px system-ui;background:#edf2f6;color:#17283e;max-width:1200px;margin:24px auto;padding:0 16px}}
pre,svg,table{{background:white;border-radius:9px;padding:12px;box-sizing:border-box;width:100%;overflow:auto}}
table{{text-align:left}}td,th{{padding:8px;border-bottom:1px solid #ddd}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}}code{{overflow-wrap:anywhere}}</style></head>
<body><h1>Chess learning pipeline: {html.escape(data['state'])}</h1><code>{html.escape(data['pipeline']['root'])}</code>
<p>Preflight → ordinary chess (both variants) → small Core (both) → full Core (both).
{html.escape(data['pipeline'].get('scope_transition', 'Each scope starts fresh; full-Core allocation slices resume the same variant.'))}.
Failed gates block later stages. Strategy: {html.escape(data['pipeline'].get('strategy', 'legacy'))}.</p>
<p>Full-Core active budget per variant: {data['pipeline']['full_seconds_per_variant']/3600:g} hours.
Graphs below show each variant's latest recorded stage. Initial readiness checks run before optimization.
Development scores guide selection; they are not Elo measurements.</p>
<table><thead><tr><th>Stage</th><th>Job</th><th>State</th><th>Reason / scheduler detail</th><th>Reports</th></tr></thead><tbody>{''.join(cells)}</tbody></table>
{''.join(panels) if panels else '<p>Waiting for the first training reports. Queued jobs do not produce training graphs.</p>'}
</body></html>'''


def server(path, port, *, scheduler=True):
    cache, lock, stop = {}, Lock(), Event()
    def refresh():
        while not stop.is_set():
            try:
                current = scheduler_status(read_json(manifest_path(path)))
                with lock:
                    cache.clear()
                    cache.update(current)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            stop.wait(15)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                with lock:
                    snapshot = dict(cache)
                data = read_pipeline(path, snapshot)
                if self.path == "/data.json":
                    content, kind = json.dumps(data, allow_nan=False), "application/json"
                elif self.path == "/":
                    content, kind = page(data), "text/html; charset=utf-8"
                elif self.path.startswith("/run/"):
                    identity = self.path[len("/run/"):]
                    stage = next((s for s in data["stages"] if s["id"] == identity and s.get("run")), None)
                    if stage is None:
                        self.send_error(404)
                        return
                    if stage.get("kind") in {"foundation", "confirmation"}:
                        progress = read_json(Path(stage["run"]) / "progress.json", {})
                        history = read_json(Path(stage["run"]) / "history.json", [])
                        content = ('<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15"></head><body>'
                            '<a href="/">Back to pipeline</a><h1>' + html.escape(stage["id"]) + '</h1><pre>'
                            + html.escape(json.dumps(progress, indent=2)) + '</pre>'
                            + (svg_plot(history, "epoch", ["validation_policy_kl", "validation_value_mse"], "Reserved teacher imitation; not playing strength") if history else "")
                            + '</body></html>')
                    else:
                        content = run_page(read_data(Path(stage["run"]))).replace("<body>", '<body><p><a href="/">Back to pipeline</a></p>', 1)
                    kind = "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content.encode("utf-8"))
            except (OSError, ValueError, KeyError):
                self.send_error(503, "Reports are initializing; retry shortly")
        def log_message(self, *_):
            pass
    class Server(ThreadingHTTPServer):
        def server_close(self):
            stop.set()
            super().server_close()
    result = Server(("127.0.0.1", port), Handler)
    if scheduler:
        Thread(target=refresh, daemon=True).start()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.serve:
        with server(args.pipeline, args.port) as dashboard:
            print(f"Pipeline dashboard: http://127.0.0.1:{dashboard.server_port}", flush=True)
            try:
                dashboard.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        data = read_pipeline(args.pipeline, scheduler_status(read_json(manifest_path(args.pipeline))))
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
            (args.output / "index.html").write_text(page(data), encoding="utf-8")
            (args.output / "metrics.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        else:
            print(json.dumps({"state": data["state"], "stages": data["stages"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
