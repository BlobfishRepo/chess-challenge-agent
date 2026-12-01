"""Submit and supervise a gated Slurm sequence; no Torch needed on the login node."""
import argparse
from datetime import datetime, timezone
import getpass
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tarfile
import uuid


SUCCESS = {"passed", "early_stopped", "skipped"}
TERMINAL = {"total_time_limit", "game_limit", "persistent_development_loss_regression",
            "development_playing_score_plateau"}
RESUMABLE = {"training_time_budget", "round_budget", "signal_2", "signal_10", "signal_15"}
SNAPSHOT_PATHS = ("chess_app", "scripts", "tests", "data/registry", "artifacts/mcts/remote-bootstrap-v1")


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def manifest_path(path):
    return path / "pipeline.json" if path.is_dir() else path


def stage_status(root, identity):
    return read_json(root / "status" / f"{identity}.json", {})


def settings(scope):
    index = ("standard", "core-small", "core").index(scope)
    result = {"CORE_SCOPE": scope, "CORE_GAME_WORKERS": "8", "CORE_GAMES_PER_UPDATE": "8",
        "CORE_SIMULATIONS": "128", "CORE_MINIMUM_VISITS": "32", "CORE_MOVE_SECONDS": "2",
        "CORE_EPOCHS": "1", "CORE_UPDATES_PER_ROUND": "16", "CORE_AUDIT_OPENINGS": "1",
        "CORE_VALUE_PARAMETERIZATION": "heuristic_residual", "CORE_VALUE_REPLAY_SAMPLING": "uniform_and_tail",
        "CORE_VALUE_REPLAY_GAMES": "128", "CORE_AB_DEPTH": "2", "CORE_AB_NODES": "64",
        "CORE_AB_EVERY": "16", "CORE_AB_SECONDS": "0.025", "CORE_CALIBRATION_ATTEMPTS": "4",
        "CORE_SEARCH_DIAGNOSTICS": "1", "CORE_VALUE_GATE_SOURCE": "calibration",
        "CORE_CALIBRATION_GAMES": "16", "CORE_ORDINARY_PROBE_GAMES": "16",
        "CORE_SEED": str(2070000000 + index * 1000000),
        "CORE_VALIDATION_SEED": str(2080000000 + index * 1000000),
        "CORE_PROBE_SEED": str(2090000000 + index * 1000000),
        "CORE_TEST_SEED": str(2100000000 + index * 1000000),
        "CORE_CALIBRATION_SEED": str(2110000000 + index * 1000000)}
    if scope == "core":
        result.update(CORE_TOTAL_SECONDS="259200", CORE_MAX_GAMES="100000", CORE_VALIDATION_GAMES="4",
            CORE_CALIBRATION_MINIMUM_GAMES="12",
            CORE_MIN_DEV_GAMES="12", CORE_CALIBRATION_EVERY="256", CORE_CALIBRATION_SECONDS="10800",
            CORE_MAX_CLOSED_GATE_GAMES="512", CORE_PROBE_EVERY_GAMES="256", CORE_BURN_IN_GAMES="1000",
            CORE_LOSS_EVERY_GAMES="150", CORE_LOSS_PATIENCE="3", CORE_STRENGTH_PATIENCE="5")
    else:
        result.update(CORE_TOTAL_SECONDS="14400", CORE_MAX_GAMES="256", CORE_VALIDATION_GAMES="16",
            CORE_CALIBRATION_GAMES="16", CORE_CALIBRATION_MINIMUM_GAMES="12",
            CORE_MIN_DEV_GAMES="8", CORE_CALIBRATION_EVERY="64", CORE_CALIBRATION_SECONDS="1800",
            CORE_MAX_CLOSED_GATE_GAMES="192", CORE_PROBE_EVERY_GAMES="64", CORE_BURN_IN_GAMES="64",
            CORE_LOSS_EVERY_GAMES="64", CORE_LOSS_PATIENCE="2", CORE_STRENGTH_PATIENCE="3",
            CORE_REQUIRE_IMPROVEMENT="1")
    return result


def plan(root, *, full_seconds=259200, stage_seconds=79200, strategy="legacy", teacher_engine=None):
    stages = [{"id": "preflight", "scope": "preflight", "variant": None, "dependencies": [],
               "run": None, "seconds": 1800, "allocation_seconds": 1800, "environment": {"CORE_PREFLIGHT": "1"}}]
    dependencies, previous = ["preflight"], {}
    for scope in ("standard", "core-small", "core"):
        count = math.ceil(full_seconds / stage_seconds) if scope == "core" else 1
        for number in range(count):
            pair = []
            for variant in ("mcts", "hybrid"):
                identity = f"{scope}-{variant}-{number + 1:02d}"
                seconds = min(stage_seconds, full_seconds - number * stage_seconds) if scope == "core" else 14400
                environment = settings(scope) | {"CORE_VARIANT": variant, "CORE_SECONDS": str(seconds)}
                if scope == "core":
                    environment["CORE_TOTAL_SECONDS"] = str(full_seconds)
                stages.append({"id": identity, "scope": scope, "variant": variant,
                    "dependencies": list(dependencies), "run": str(root / "runs" / identity),
                    "resume_stage": previous.get(variant) if scope == "core" else None,
                    "seconds": seconds, "allocation_seconds": seconds + 7200, "environment": environment})
                if scope == "core":
                    previous[variant] = identity
                pair.append(identity)
            dependencies = pair
    if strategy == "foundation-rl":
        foundation = {"id": "foundation", "scope": "foundation", "variant": None, "kind": "foundation",
            "dependencies": ["preflight"], "run": str(root / "runs/foundation"), "resume_stage": None,
            "seconds": 21600, "allocation_seconds": 28800, "environment": {"CORE_TEACHER_ENGINE": str(teacher_engine)}}
        transformed = [stages[0], foundation]
        confirmations = {}
        for stage in stages[1:]:
            stage["kind"] = "train"
            stage["dependencies"] = [confirmations.get(identity, identity) for identity in stage["dependencies"]]
            if stage["scope"] == "standard":
                stage["dependencies"] = ["foundation"]
                stage["warm_start_stage"] = "foundation"
            elif stage["scope"] == "core-small":
                stage["warm_start_stage"] = f"standard-{stage['variant']}-01"
            elif not stage["resume_stage"]:
                stage["warm_start_stage"] = f"core-small-{stage['variant']}-01"
            if not stage["resume_stage"]:
                stage["environment"]["CORE_CURRICULUM_MANIFEST"] = str(root / "runs/foundation/teacher/teacher-manifest.json")
            if stage["scope"] != "core":
                stage["seconds"], stage["allocation_seconds"] = 28800, 36000
                stage["environment"].update(CORE_SECONDS="28800", CORE_TOTAL_SECONDS="28800", CORE_MAX_GAMES="1024",
                    CORE_UPDATES_PER_ROUND="64", CORE_CALIBRATION_EVERY="128", CORE_PROBE_EVERY_GAMES="128",
                    CORE_MAX_CLOSED_GATE_GAMES="512", CORE_BURN_IN_GAMES="128")
            else:
                stage["environment"]["CORE_UPDATES_PER_ROUND"] = "64"
            transformed.append(stage)
            last = not any(other["variant"] == stage["variant"] and other["scope"] == "core"
                           and other["id"] > stage["id"] for other in stages[1:])
            if stage["scope"] != "core" or last:
                identity = "confirm-" + stage["id"]
                confirmations[stage["id"]] = identity
                transformed.append({"id": identity, "scope": stage["scope"], "variant": stage["variant"],
                    "kind": "confirmation", "training_stage": stage["id"], "dependencies": [stage["id"]],
                    "run": str(root / "runs" / identity), "resume_stage": None,
                    "seconds": 36000, "allocation_seconds": 43200, "environment": {}})
        stages = transformed
    return {"format": "core-learning-pipeline-v1", "created_at": now(), "root": str(root), "strategy": strategy,
        "recipe": "supervised-foundation-curriculum-rl-v2" if strategy == "foundation-rl" else "heuristic-residual-outcome-rl-v1",
        "source": str(root / "source"), "stages": stages, "submission": "preparing",
        "scope_transition": ("validated weights transfer within each variant; new optimizer/replay per scope; frozen match confirmation before progression"
            if strategy == "foundation-rl" else "fresh common bootstrap; only full-Core allocation slices resume within each variant"),
        "full_seconds_per_variant": full_seconds, "stage_seconds": stage_seconds}


def snapshot_sources(repository, target, revision):
    """Extract only tracked runtime inputs into a new directory; never overwrite."""
    archive = subprocess.run(["git", "archive", "--format=tar", revision, *SNAPSHOT_PATHS],
        cwd=repository, capture_output=True, check=True).stdout
    target.mkdir()
    with tarfile.open(fileobj=BytesIO(archive)) as stream:
        for entry in stream:
            destination = (target / entry.name).resolve()
            if not destination.is_relative_to(target.resolve()) or not (entry.isdir() or entry.isfile()):
                raise ValueError(f"Unsafe source archive entry: {entry.name}")
            if entry.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(entry) as source, destination.open("xb") as output:
                    import shutil
                    shutil.copyfileobj(source, output)


def slurm_time(seconds):
    days, remainder = divmod(math.ceil(seconds), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    return (f"{days}-" if days else "") + f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def cancel_descendants(document, failed, *, all_jobs=False):
    descendants = set(failed)
    for stage in document["stages"]:
        if all_jobs or descendants.intersection(stage["dependencies"]):
            descendants.add(stage["id"])
    jobs = [s["job_id"] for s in document["stages"] if s.get("job_id") and
            (all_jobs or s["id"] in descendants and s["id"] not in failed)]
    if jobs:
        try:
            subprocess.run(["scancel", *jobs], check=True, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Could not cancel pending dependent jobs: {error}. afterok dependencies still prevent advancement.", flush=True)


def validate_sbatch_args(sbatch_args):
    allowed = {"--account", "--partition", "--qos", "--constraint", "--reservation", "--nodelist", "--exclude", "--nice", "--begin"}
    for token in sbatch_args:
        option = token.split("=", 1)[0]
        if option not in allowed or "=" not in token:
            raise ValueError("Use --account=NAME / --partition=NAME style resource options; pipeline owns dependency, export, output, time and working directory")


def submission_job_id(stdout, stderr):
    """Accept complete replies, never unrelated numbers in scheduler warnings."""
    jobs = set()
    for channel, output in (("stdout", stdout), ("stderr", stderr)):
        for line in output.splitlines():
            line = line.strip()
            match = re.fullmatch(r"Submitted batch job ([1-9][0-9]*)(?: on cluster [\w.-]+)?", line)
            if match:
                jobs.add(match[1])
            elif channel == "stdout":
                match = re.fullmatch(r"([1-9][0-9]*)(?:;[\w.-]+)?", line)
                if match:
                    jobs.add(match[1])
    return next(iter(jobs)) if len(jobs) == 1 else None


def recover_submission(token):
    """Look up this exact submission once. Never submit a replacement job."""
    response = subprocess.run(["squeue", "--noheader", "--user", getpass.getuser(),
                               "--format=%i|%k"], capture_output=True, text=True, check=True, timeout=15)
    jobs = set()
    for line in response.stdout.splitlines():
        job, separator, comment = line.strip().partition("|")
        if separator and comment.strip() == token and re.fullmatch(r"[1-9][0-9]*", job.strip()):
            jobs.add(job.strip())
    if len(jobs) != 1:
        raise RuntimeError(f"Could not identify exactly one queued job with comment {token}: {sorted(jobs)}")
    return next(iter(jobs))


def submit(document, sbatch_args):
    root, source = Path(document["root"]), Path(document["source"])
    validate_sbatch_args(sbatch_args)
    by_id = {s["id"]: s for s in document["stages"]}
    manifest = root / "pipeline.json"
    try:
        for stage in document["stages"]:
            failures = [s["id"] for s in document["stages"] if stage_status(root, s["id"]).get("state") == "failed"]
            if failures:
                raise RuntimeError(f"Stage failed while submitting: {failures}")
            token = "chess-learning-" + hashlib.sha256(f"{root}:{stage['id']}".encode()).hexdigest()[:24]
            stage["submission_token"] = token
            write_json(manifest, document)
            command = ["sbatch", "--parsable", *sbatch_args, f"--comment={token}", f"--job-name=sequence-{stage['id']}",
                f"--time={slurm_time(stage['allocation_seconds'])}", f"--output={root / 'logs' / (stage['id'] + '-%j.log')}",
                f"--chdir={source}", "--export=ALL"]
            if stage["dependencies"]:
                command.append("--dependency=afterok:" + ":".join(by_id[key]["job_id"] for key in stage["dependencies"]))
            environment = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
            environment.update(CORE_PIPELINE_SOURCE=str(source), CORE_PIPELINE_MANIFEST=str(manifest),
                CORE_PIPELINE_STAGE=stage["id"], PIPELINE_PYTHON=os.environ.get("PIPELINE_PYTHON", sys.executable))
            command.append(str(source / "scripts/train_learning_pipeline.slurm"))
            log = root / "logs" / f"submission-{stage['id']}.json"
            try:
                result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as error:
                write_json(log, {"command": command, "returncode": error.returncode,
                    "stdout": error.stdout or "", "stderr": error.stderr or "", "submission_token": token})
                print(f"sbatch failed for {stage['id']}: {error.stderr or error.stdout or error}. Details: {log}", flush=True)
                raise
            stdout, stderr = result.stdout or "", getattr(result, "stderr", "") or ""
            reply = {"command": command, "returncode": getattr(result, "returncode", 0),
                     "stdout": stdout, "stderr": stderr, "submission_token": token}
            write_json(log, reply)
            job = submission_job_id(stdout, stderr)
            if job is None:
                try:
                    job = recover_submission(token)
                    reply.update(recovered_job_id=job)
                    write_json(log, reply)
                    print(f"Recovered {stage['id']} job ID from its unique Slurm comment", flush=True)
                except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                    reply.update(recovery_error=str(error))
                    write_json(log, reply)
                    raise ValueError(f"No verified sbatch job ID for {stage['id']}; stdout={stdout!r}; "
                        f"stderr={stderr!r}. {error}. Details: {log}. No submission retry was attempted.") from error
            stage["job_id"] = job
            write_json(manifest, document)
            print(f"{stage['id']}: job {job}", flush=True)
        document["submission"] = "submitted"
        write_json(manifest, document)
    except BaseException as error:
        document.update(submission="failed", submission_error=str(error))
        write_json(manifest, document)
        cancel_descendants(document, [], all_jobs=True)
        raise


def training_result(stage, summary):
    if not summary or not summary.get("rl_verified"):
        raise RuntimeError("Stage did not verify policy/value RL updates")
    if stage["scope"] != "core":
        if not summary.get("learning_evidence", {}).get("passed"):
            raise RuntimeError("Pilot did not pass its playing-improvement and learned-value checks")
        if summary.get("stop_reason") not in {"game_limit", "total_time_limit", "training_time_budget", "development_playing_score_plateau"}:
            raise RuntimeError(f"Pilot health/interruption stop: {summary.get('stop_reason')}")
        return False
    reason = summary.get("stop_reason")
    if reason not in TERMINAL | RESUMABLE:
        raise RuntimeError(f"Full-Core health/error stop: {reason}")
    return reason in TERMINAL


def child_process(command, environment, source):
    process = subprocess.Popen(command, env=environment, cwd=source)
    handlers = {}
    def relay(number, frame):
        if process.poll() is None:
            process.send_signal(number)
    try:
        for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
            number = getattr(signal, name, None)
            if number is not None:
                handlers[number] = signal.signal(number, relay)
        return process.wait()
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def run_stage(path, identity):
    manifest = manifest_path(path)
    document = read_json(manifest)
    root = Path(document["root"])
    stage = next(s for s in document["stages"] if s["id"] == identity)
    status_path = root / "status" / f"{identity}.json"
    if status_path.exists():
        raise FileExistsError("Stage already started; preserve its status and use a new pipeline")
    status = {"state": "running", "started_at": now(), "job_id": os.environ.get("SLURM_JOB_ID"),
              "run": stage["run"], "terminal": False}
    write_json(status_path, status)
    try:
        if document.get("cancel_requested") or document.get("submission") == "failed":
            raise RuntimeError("Pipeline submission failed")
        for dependency in stage["dependencies"]:
            if stage_status(root, dependency).get("state") not in SUCCESS:
                raise RuntimeError(f"Prerequisite did not pass: {dependency}")
        environment = {k: v for k, v in os.environ.items() if not k.startswith("CORE_")}
        environment.update(stage["environment"], CORE_SOURCE_REVISION=document["revision"],
                           SLURM_SUBMIT_DIR=document["source"])
        if stage["run"]:
            environment["CORE_RUN"] = stage["run"]
        if stage.get("resume_stage"):
            previous = stage_status(root, stage["resume_stage"])
            if previous.get("terminal"):
                status.update(state="skipped", terminal=True, run=previous["run"],
                              stop_reason=previous.get("stop_reason"), finished_at=now())
                write_json(status_path, status)
                return 0
            environment["CORE_RESUME"] = str(Path(previous["run"]) / "resume.pt")
            if not Path(environment["CORE_RESUME"]).is_file():
                raise FileNotFoundError("Previous allocation has no committed resume.pt")
        if stage.get("warm_start_stage"):
            parent_stage = next(s for s in document["stages"] if s["id"] == stage["warm_start_stage"])
            environment["CORE_WARM_START"] = str(Path(parent_stage["run"]) / "best.pt")
            if not Path(environment["CORE_WARM_START"]).is_file():
                raise FileNotFoundError("Qualified parent has no best.pt")
        kind = stage.get("kind", "train")
        command = ["bash", "scripts/train_core_extensive.slurm"]
        if kind == "foundation":
            command = [os.environ.get("PIPELINE_PYTHON", sys.executable), "-B", "-m", "chess_app.mcts.foundation",
                "--output", stage["run"], "--engine", environment["CORE_TEACHER_ENGINE"], "--device", "cuda"]
        elif kind == "confirmation":
            training_stage = next(s for s in document["stages"] if s["id"] == stage["training_stage"])
            training_run = Path(stage_status(root, training_stage["id"]).get("run", training_stage["run"]))
            command = [os.environ.get("PIPELINE_PYTHON", sys.executable), "-B", "-m", "chess_app.mcts.strength_confirmation",
                "--candidate", str(training_run / "best.pt"), "--parent", str(training_run / "initial.pt"),
                "--output", stage["run"], "--scope", stage["scope"], "--variant", stage["variant"], "--device", "cuda",
                "--seed", str(2120000000 + ("standard", "core-small", "core").index(stage["scope"]) * 1000000)]
        code = child_process(command, environment, document["source"])
        if read_json(manifest).get("cancel_requested"):
            raise RuntimeError("Pipeline cancellation requested")
        if code:
            raise RuntimeError(f"Stage process exited with status {code}")
        if stage["scope"] == "preflight":
            status.update(state="passed", terminal=True)
        elif kind in {"foundation", "confirmation"}:
            summary = read_json(Path(stage["run"]) / "summary.json")
            if not summary or not summary.get("supervised_verified" if kind == "foundation" else "passed"):
                raise RuntimeError(f"{kind} evidence did not qualify; preserve reports and do not expand training")
            status.update(state="passed", terminal=True, evidence=summary)
        else:
            summary = read_json(Path(stage["run"]) / "summary.json")
            terminal = training_result(stage, summary)
            status.update(state="early_stopped" if terminal and summary["stop_reason"] not in {"total_time_limit", "game_limit"}
                          else "passed", terminal=terminal, stop_reason=summary["stop_reason"],
                          rl_verified=summary["rl_verified"], learning_evidence=summary.get("learning_evidence"))
        status["finished_at"] = now()
        write_json(status_path, status)
        return 0
    except BaseException as error:
        status.update(state="failed", error=str(error), finished_at=now())
        write_json(status_path, status)
        # Reload job IDs written after this job started, then cancel only its descendants.
        cancel_descendants(read_json(manifest), [identity])
        print(f"Pipeline stopped at {identity}: {error}", flush=True)
        return 3


def start_dashboard(manifest, port):
    import time
    import urllib.request
    root = manifest.parent
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (root / "dashboard.log").open("xb") as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "chess_app.mcts.pipeline_reporting",
            "--pipeline", str(manifest), "--serve", "--port", str(port)], cwd=root / "source",
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(50):
        if process.poll() is not None:
            raise RuntimeError(f"Dashboard exited; inspect {root / 'dashboard.log'}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/data.json", timeout=.5) as response:
                if json.loads(response.read())["pipeline"]["root"] == str(root):
                    write_json(root / "dashboard.json", {"pid": process.pid, "port": port})
                    return process
        except OSError:
            pass
        time.sleep(.1)
    raise RuntimeError("Dashboard did not become ready; jobs remain submitted. See dashboard.log")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("submit")
    launch.add_argument("--output", type=Path)
    launch.add_argument("--port", type=int, default=8772)
    launch.add_argument("--no-dashboard", action="store_true")
    launch.add_argument("--strategy", choices=("legacy", "foundation-rl"), default="legacy")
    launch.add_argument("--teacher-engine", type=Path)
    launch.add_argument("--full-seconds", type=int, default=259200)
    launch.add_argument("--stage-seconds", type=int, default=79200)
    run = commands.add_parser("run-stage")
    run.add_argument("--pipeline", type=Path, required=True)
    run.add_argument("--stage", required=True)
    cancel = commands.add_parser("cancel")
    cancel.add_argument("--pipeline", type=Path, required=True)
    args, sbatch_args = parser.parse_known_args(argv)
    if args.command == "run-stage":
        if sbatch_args:
            parser.error("Unexpected stage arguments")
        return run_stage(args.pipeline, args.stage)
    if args.command == "cancel":
        if sbatch_args:
            parser.error("Unexpected cancellation arguments")
        path = manifest_path(args.pipeline)
        document = read_json(path)
        document.update(cancel_requested=True, cancelled_at=now())
        write_json(path, document)
        cancel_descendants(document, [], all_jobs=True)
        return 0
    if not (1 <= args.port <= 65535 and 0 < args.stage_seconds <= 79200 and 0 < args.full_seconds <= 259200):
        parser.error("Invalid port or budget; stage cap is 22h and full training cap is 72h per variant")
    validate_sbatch_args(sbatch_args)
    if args.strategy == "foundation-rl" and (args.teacher_engine is None or not args.teacher_engine.is_file()):
        parser.error("foundation-rl requires --teacher-engine /absolute/path/to/stockfish; run ladder setup-stockfish first")
    if not args.no_dashboard:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", args.port))
    repository = Path.cwd()
    git_root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
    if Path(git_root).resolve() != repository.resolve():
        raise ValueError("Submit from the Git repository root")
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                      check=True).stdout.strip():
        raise ValueError("Commit or preserve tracked checkout changes first; pipeline snapshots the committed revision")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    root = (args.output or Path("artifacts/mcts") / ("learning-sequence-" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6])).resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "status", "runs"):
        (root / name).mkdir()
    document = plan(root, full_seconds=args.full_seconds, stage_seconds=args.stage_seconds, strategy=args.strategy,
                    teacher_engine=args.teacher_engine.resolve() if args.teacher_engine else None)
    document.update(revision=revision, sbatch_arguments=sbatch_args, dashboard_port=args.port)
    document["dashboard_host"] = socket.getfqdn()
    write_json(root / "pipeline.json", document)
    snapshot_sources(repository, root / "source", revision)
    print(f"Pipeline: {root / 'pipeline.json'}", flush=True)
    submit(document, sbatch_args)
    if not args.no_dashboard:
        start_dashboard(root / "pipeline.json", args.port)
        print(f"Dashboard stays on this login host: http://127.0.0.1:{args.port}", flush=True)
        print(f"On your PC, forward an available local port (18775 shown):\n"
              f"ssh -N -o ExitOnForwardFailure=yes -L 18775:127.0.0.1:{args.port} "
              f"{os.environ.get('USER', 'YOUR_USERNAME')}@{document['dashboard_host']}\n"
              "Then open http://localhost:18775 and keep the tunnel open.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
