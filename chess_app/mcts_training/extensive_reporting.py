"""Read-only live monitoring and portable exports for extensive Core runs."""
import argparse
import csv
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path


def read_data(run):
    def read(path, default=None):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
    configuration = read(run / "configuration.json", {})
    progress = read(run / "progress.json", {"phase": "waiting_for_initialization"})
    rows = []
    for path in sorted(run.glob("iteration-*.json")):
        record = read(path)
        losses, fixed = record["losses"], record.get("fixed_development_loss") or {}
        phase, heads = record.get("phase_seconds", {}), record.get("head_change_l2", {})
        searches = [g["search_statistics"] for g in record["episodes"] if "search_statistics" in g]
        decisions = sum(g["decisions"] for g in searches)
        simulations = sum(g["simulations"] for g in searches)
        search_seconds = sum(g["seconds"] for g in searches)
        calibration = record.get("value_calibration") or {}
        rows.append({"iteration": record["iteration"], "elapsed_hours": record["elapsed_seconds"] / 3600,
            "policy_ce": losses.get("policy_loss"), "value_mse": losses.get("value_loss"),
            "fixed_development_loss": fixed.get("loss"), "fixed_loss_adequate": fixed.get("adequate"),
            "fixed_policy_kl": fixed.get("policy_kl"), "fixed_value_mse": fixed.get("value_mse"),
            "value_observations": losses.get("value_observations", 0),
            "optimizer_updates": losses.get("updates", 0), "learning_rate": record.get("learning_rate"),
            "neural_search_weight": record.get("value_search_weight"),
            "calibration_neural_mse": calibration.get("neural_mse"),
            "calibration_heuristic_mse": calibration.get("heuristic_mse"),
            "training_prediction_mean_abs": losses.get("value_prediction_mean_abs"),
            "calibration_prediction_mean_abs": (calibration.get("prediction_statistics") or {}).get("mean_abs"),
            "value_gradient_l2": losses.get("value_gradient_l2"),
            "mean_search_simulations": simulations / decisions if decisions else None,
            "simulations_per_second": simulations / search_seconds if search_seconds else None,
            "search_below_requested_fraction": sum(g["below_requested"] for g in searches) / decisions if decisions else None,
            "policy_head_change": heads.get("policy_head"), "value_head_change": heads.get("value_head"),
            "games": len(record["episodes"]), "completed": sum(game["outcome"] == "completed" for game in record["episodes"]),
            "ordinary_games": sum(game["challenge"] == "standard" for game in record["episodes"]),
            "low_visit_policy_exclusions": sum(game.get("low_visit_policy_exclusions", 0) for game in record["episodes"]),
            "ab_leaf_calls": sum(game.get("reward_diagnostics", {}).get("ab_leaf_calls", 0) for game in record["episodes"]),
            "ab_nodes": sum(game.get("reward_diagnostics", {}).get("ab_nodes", 0) for game in record["episodes"]),
            "ab_completed_iterations": sum(game.get("reward_diagnostics", {}).get("ab_completed_iterations", 0) for game in record["episodes"]),
            "collection_wall_seconds": phase.get("self_play"), "summed_game_seconds": phase.get("self_play_game_seconds"),
            "optimization_seconds": phase.get("optimization"), "development_seconds": phase.get("value_validation")})
    return {"configuration": configuration, "progress": progress, "rounds": rows,
            "active_probe": read(next(iter(sorted((run / "development").glob("probe-*/progress.json"), reverse=True)), run / "absent-probe")),
            "summary": read(run / "summary.json"), "run": str(run)}


def svg_plot(rows, x, series, title):
    colors = ("#2065cb", "#d26222", "#16805d", "#8645a8")
    points = [(row.get(x), row.get(key)) for row in rows for key in series]
    points = [(a, b) for a, b in points if isinstance(a, (int, float)) and isinstance(b, (int, float))]
    body = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 290" role="img">',
            '<rect width="760" height="290" fill="white"/>',
            f'<text x="20" y="25" font-size="17" font-family="sans-serif">{html.escape(title)}</text>']
    if points:
        xmin, xmax = min(a for a, _ in points), max(a for a, _ in points)
        ymin, ymax = min(0., min(b for _, b in points)), max(b for _, b in points)
        xmax, ymax = max(xmin + .001, xmax), max(ymin + .001, ymax)
        sx = lambda value: 65 + 660 * (value-xmin)/(xmax-xmin)
        sy = lambda value: 225 - 170 * (value-ymin)/(ymax-ymin)
        body.append('<path d="M65 50 V225 H725" fill="none" stroke="#b1bac6"/>')
        for value, y in ((ymin, 225), (ymax, 55)):
            body.append(f'<text x="5" y="{y}" font-size="12">{value:.3g}</text>')
        for index, key in enumerate(series):
            samples = [(row.get(x), row.get(key)) for row in rows]
            coords = [(sx(a), sy(b)) for a, b in samples if isinstance(a, (int, float)) and isinstance(b, (int, float))]
            joined = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
            color = colors[index % len(colors)]
            body.append(f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="2"/>')
            body.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.5" fill="{color}"/>' for a, b in coords)
            body.append(f'<text x="{65+index*215}" y="275" fill="{color}" font-size="12">{html.escape(key)}</text>')
        body.append(f'<text x="65" y="245" font-size="12">{xmin:.2f} → {xmax:.2f} {html.escape(x)}</text>')
    else:
        body.append('<text x="40" y="140" font-size="15">Waiting for sufficiently covered measurements</text>')
    return "".join(body) + "</svg>"


def plots(data):
    rounds = data["rounds"]
    probes = [dict(probe, elapsed_hours=probe["elapsed_seconds"] / 3600)
              for probe in data["progress"].get("probes", []) if probe.get("adequate")]
    return {
        "training_policy": (rounds, ["policy_ce"], "Self-play policy cross entropy (changing targets)"),
        "training_value": (rounds, ["value_mse"], "Training outcome value MSE"),
        "fixed_development": ([row for row in rounds if row["fixed_loss_adequate"]],
                              ["fixed_policy_kl", "fixed_value_mse"], "Fixed reference development losses"),
        "playing_development": (probes, ["ordinary_score", "challenge_score", "score"],
                                "Adequately covered development playing scores"),
        "network_updates": (rounds, ["policy_head_change", "value_head_change"], "Policy and value head weight changes"),
        "search_work": (rounds, ["mean_search_simulations"], "Completed simulations per self-play decision"),
        "value_calibration": (rounds, ["calibration_neural_mse", "calibration_heuristic_mse"], "Fresh on-policy value calibration MSE"),
        "search_value_weight": (rounds, ["neural_search_weight"], "Learned-value weight in search"),
        "value_signal": (rounds, ["training_prediction_mean_abs", "calibration_prediction_mean_abs"],
                         "Mean absolute learned value: training and fresh calibration"),
    }


def page(data):
    progress = data["progress"]
    status = {key: progress.get(key) for key in ("phase", "variant", "iteration", "attempts", "completed",
              "elapsed_seconds", "value_observations", "learning_rate", "best_iteration", "stop_reason",
              "startup_ready", "value_search_weight", "value_gate_source", "neural_value_self_play_games", "learning_evidence")}
    panels = "".join(svg_plot(rows, "elapsed_hours", series, title) for rows, series, title in plots(data).values())
    monitor = html.escape(json.dumps(progress.get("monitor", {}), indent=2))
    probes = progress.get("probes", [])
    last = probes[-1] if probes else {}
    coverage = html.escape(json.dumps({key: last.get(key) for key in ("planned", "played", "adequate")}, indent=2))
    active = html.escape(json.dumps(data.get("active_probe"), indent=2))
    gate = html.escape(json.dumps(progress.get("value_gate"), indent=2))
    cells = html.escape(json.dumps([cell for cell in last.get("cells", []) if not cell.get("adequate")], indent=2))
    return f'''<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>Core RL training</title><style>body{{font:15px system-ui;background:#edf2f6;color:#17283e;max-width:1150px;margin:24px auto;padding:0 16px}}
pre,svg{{background:white;border-radius:9px;padding:12px;box-sizing:border-box;width:100%;overflow:auto}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}}code{{overflow-wrap:anywhere}}</style></head>
<body><h1>Core RL training</h1><code>{html.escape(data['run'])}</code>
<pre>{html.escape(json.dumps(status, indent=2))}</pre><div class="grid">{panels}</div>
<h2>Stopping decisions</h2><pre>{monitor}</pre><h2>Latest playing-check coverage</h2><pre>{coverage}</pre>
<h2>Active playing-check progress</h2><pre>{active}</pre>
<h2>Learned-value search gate</h2><pre>{gate}</pre>
<h2>Value prediction diagnostics</h2><pre>{html.escape(json.dumps((progress.get('calibration') or {}).get('prediction_statistics'), indent=2))}</pre>
<h2>Latest search throughput diagnostic</h2><pre>{html.escape(json.dumps(progress.get('search_diagnostics'), indent=2))}</pre>
<h2>Inadequate playing cells and cutoff reasons</h2><pre>{cells}</pre>
<p>Development matches guide checkpoint selection and stopping. Cutoffs are unresolved and receive no training outcome label.
These scores are not Elo estimates. Inadequate checks do not advance stopping patience. Final test games are separate.</p></body></html>'''


def export(run, output):
    data = read_data(run)
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    (output / "index.html").write_text(page(data), encoding="utf-8")
    for name, rows in (("rounds", data["rounds"]), ("development", data["progress"].get("probes", []))):
        # Nested per-condition evidence remains in metrics.json and probe reports.
        flat = [{key: value for key, value in row.items() if not isinstance(value, (dict, list))} for row in rows]
        if flat:
            with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in flat))))
                writer.writeheader()
                writer.writerows(flat)
    try:
        from chess_app.mcts_training.reporting import plotting_available
        plotting_available()
        import matplotlib.pyplot as plt
    except ValueError:
        plt = None
    for name, (rows, series, title) in plots(data).items():
        (output / f"{name}.svg").write_text(svg_plot(rows, "elapsed_hours", series, title), encoding="utf-8")
        if plt is not None:
            figure, axis = plt.subplots(figsize=(8, 4))
            for key in series:
                points = [(row["elapsed_hours"], row.get(key)) for row in rows if row.get(key) is not None]
                if points:
                    axis.plot(*zip(*points), marker=".", label=key)
            axis.set(title=title, xlabel="Cumulative active run hours")
            if axis.lines:
                axis.legend()
            figure.tight_layout()
            for suffix in ("png", "pdf"):
                figure.savefig(output / f"{name}.{suffix}", dpi=180)
            plt.close(figure)
    if plt is not None and data["rounds"]:
        from chess_app.mcts_training.reporting import export_report
        export_report(run, output / "full-game-diagnostics")


def server(run, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/data.json"):
                self.send_error(404)
                return
            try:
                data = read_data(run)
                content = (json.dumps(data, allow_nan=False) if self.path == "/data.json" else page(data)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if self.path == "/data.json" else "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
            except (OSError, ValueError, KeyError):
                self.send_error(503, "Reports are initializing; retry shortly")

        def log_message(self, *_):
            pass
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args(argv)
    if args.diagnose:
        data = read_data(args.run)
        paths = sorted(args.run.glob("iteration-*.json"))
        latest = json.loads(paths[-1].read_text(encoding="utf-8")) if paths else {}
        probes = data["progress"].get("probes", [])
        print(json.dumps({"run": str(args.run), "summary": data["summary"],
            "progress": {k: v for k, v in data["progress"].items() if k != "probes"},
            "latest_value_gate": data["progress"].get("value_gate", (latest.get("value_validation") or {}).get("gate")),
            "playing_checks": [{k: probe.get(k) for k in ("index", "planned", "played", "adequate", "score")}
                               for probe in probes],
            "latest_inadequate_cells": [cell for cell in probes[-1].get("cells", []) if not cell["adequate"]] if probes else [],
            "active_probe": data.get("active_probe")}, indent=2, allow_nan=False))
    elif args.serve:
        with server(args.run, args.port) as dashboard:
            print(f"Read-only training dashboard: http://127.0.0.1:{dashboard.server_port}", flush=True)
            try:
                dashboard.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.output:
        export(args.run, args.output)
    else:
        parser.error("Use --serve, --diagnose or --output NEW_DIRECTORY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
