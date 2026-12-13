"""Portable handoff: validate inputs, snapshot source, run/submit, and observe."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import uuid

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATHS = ("chess_app", "data/registry", "scripts/mcts_training")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != "core-mcts-pipeline-v1":
        raise ValueError("Expected schema core-mcts-pipeline-v1")
    root = (path.parent / config.get("project_root", ".")).resolve()
    config["project_root"] = str(root)
    for name in ("policy", "corpus", "nnue"):
        value = config.get("inputs", {}).get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"inputs.{name} must name an existing file")
        config["inputs"][name] = str((root / Path(value).expanduser()).resolve())
    config["output_root"] = str((root / Path(config["output_root"]).expanduser()).resolve())
    training = config["training"]
    for name in ("seconds", "rounds", "workers", "seed"):
        value = training[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"training.{name} must be finite numeric")
        if name != "seconds" and not isinstance(value, int):
            raise ValueError(f"training.{name} must be an integer")
        if value < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid training.{name}")
    if not 1 <= training["workers"] <= 8:
        raise ValueError("training.workers must be between 1 and 8")
    if training["device"] not in ("cpu", "cuda"):
        raise ValueError("training.device must be cpu or cuda")
    if not isinstance(training["rm_residual"], bool) or not isinstance(config["evaluate"], bool):
        raise ValueError("rm_residual and evaluate must be JSON booleans")
    return config


def check(config, *, files_only=False):
    inputs = config["inputs"]
    hashes = {}
    for name, path in inputs.items():
        if not Path(path).is_file():
            raise ValueError(f"Missing {name}: {path}. See docs/mcts_training/PARTNER_QUICKSTART.md")
        hashes[name] = sha256(path)
        expected = config.get("input_sha256", {}).get(name)
        if expected is not None and hashes[name] != expected:
            raise ValueError(f"{name} changed since submission (SHA256 mismatch)")
    report = {"input_sha256": hashes, "files_only": files_only}
    if files_only:
        return report
    import chess
    import matplotlib
    import torch
    from chess_app.mcts_training.datasets import load_datasets, split_specs
    from chess_app.mcts_training.frozen_nnue import StaticNNUE
    from chess_app.mcts_training.network import load_checkpoint
    from chess_app.mcts_training.pretrain import load_corpus
    if config["training"]["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run on an allocated GPU with a CUDA-enabled PyTorch environment.")
    model, _ = load_checkpoint(Path(inputs["policy"]), device="cpu")
    train, reserved, _ = load_corpus(Path(inputs["corpus"]))
    if not hasattr(model, "move_head"):
        raise ValueError("Expected the v7 residual move-policy checkpoint")
    dataset = load_datasets(["Core"], registry=SOURCE_ROOT / "data/registry")
    report["core_rules"] = {split: len(split_specs(dataset, split, baseline=False))
                            for split in ("train", "validation", "test")}
    helper = StaticNNUE(inputs["nnue"])
    try:
        report["static_start_cp"] = helper.centipawns(chess.Board())
    finally:
        helper.close()
    report.update(teacher_train_positions=len(train), teacher_validation_positions=len(reserved),
                  torch=torch.__version__, matplotlib=matplotlib.__version__)
    return report


def prepare(config, run=None):
    """Create a new run container; archive only committed source, never local data."""
    report = check(config, files_only=True)
    for args in (("diff", "--exit-code", "HEAD", "--", *SOURCE_PATHS),):
        result = subprocess.run(["git", *args], cwd=SOURCE_ROOT, capture_output=True)
        if result.returncode:
            raise ValueError("Commit training source changes before starting a reproducible run")
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *SOURCE_PATHS], cwd=SOURCE_ROOT)
    if untracked.strip():
        raise ValueError("Untracked training source would be omitted; commit it before starting")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE_ROOT, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=tar", "HEAD", *SOURCE_PATHS], cwd=SOURCE_ROOT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(run).resolve() if run else Path(config["output_root"]) / f"mcts-research-core-{stamp}-{uuid.uuid4().hex[:6]}"
    run.mkdir(parents=True, exist_ok=False)
    source = run / "source"
    source.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(source, filter="data")
    (run / "logs").mkdir()
    config = dict(config, input_sha256=report["input_sha256"])
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    metadata = {"source_commit": commit, "source_archive_sha256": hashlib.sha256(archive).hexdigest(),
                "input_sha256": report["input_sha256"], "run": str(run), "training": str(run / "online-core-rm-policy")}
    (run / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return run, metadata


def environment(config, run):
    training = config["training"]
    env = dict(os.environ)
    # Inherited experimental settings must not silently change the shared recipe.
    for key in list(env):
        if key.startswith("CORE_"):
            del env[key]
    env.update(PYTHON_BIN=sys.executable, CORE_SOURCE=str(run / "source"),
               SLURM_SUBMIT_DIR=str(run / "source"), SLURM_JOB_ID=env.get("SLURM_JOB_ID", "local"),
               CORE_RUN=str(run / "online-core-rm-policy"), CORE_PIPELINE_CONFIG=str(run / "config.json"),
               CORE_POLICY=config["inputs"]["policy"], CORE_TEACHER=config["inputs"]["corpus"],
               CORE_NNUE=config["inputs"]["nnue"], CORE_EVALUATE=str(int(config["evaluate"])),
               CORE_RM_RESIDUAL=str(int(training["rm_residual"])), CORE_DEVICE=training["device"])
    for key in ("seconds", "rounds", "workers", "seed"):
        env["CORE_" + key.upper()] = str(training[key])
    return env


def submit(config, run, env):
    slurm = config["slurm"]
    command = ["sbatch", "--parsable", "--export=ALL", "--job-name=core-pipeline",
               "--output=" + str(run / "logs/pipeline-%j.log")]
    for key in ("account", "partition", "time"):
        if slurm.get(key):
            command.append(f"--{key}={slurm[key]}")
    command.append("--mem=" + slurm.get("memory", "32G"))
    command.append(str(run / "source/scripts/mcts_training/train_core_policy.slurm"))
    result = subprocess.run(command, env=env, cwd=run / "source", stdin=subprocess.DEVNULL,
                            capture_output=True, text=True)
    job = result.stdout.strip().split(";", 1)[0]
    if result.returncode or not re.fullmatch(r"[0-9]+", job):
        raise RuntimeError("Slurm did not return a numeric job ID. Check squeue before resubmitting. "
                           + (result.stderr.strip() or result.stdout.strip() or "Submission output was empty."))
    return job


def run_local(run, env):
    child = subprocess.Popen(["bash", str(run / "source/scripts/mcts_training/train_core_policy.slurm")],
                             cwd=run / "source", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
    handlers = {}
    def stop(number, frame):
        if child.poll() is None:
            child.send_signal(number)
    for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
        if hasattr(signal, name):
            number = getattr(signal, name)
            handlers[number] = signal.signal(number, stop)
    try:
        with (run / "logs/pipeline-local.log").open("x", encoding="utf-8") as log:
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        return child.wait()
    finally:
        child.stdout.close()
        for number, handler in handlers.items():
            signal.signal(number, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SOURCE_ROOT / "configs/mcts_training/core.example.json")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("check", help="Validate assets, model/corpus formats, Core, device and helper")
    doctor.add_argument("--files-only", action="store_true", help="Login-node check; skip runtime/CUDA checks")
    for name in ("run", "submit"):
        commands.add_parser(name).add_argument("--run", type=Path, help="NEW output container; otherwise generated")
    dashboard = commands.add_parser("dashboard")
    dashboard.add_argument("--run", type=Path, required=True)
    dashboard.add_argument("--port", type=int, default=8780)
    args = parser.parse_args(argv)
    try:
        if args.command == "dashboard":
            from chess_app.mcts_training.research_reporting import main as report
            return report(["--root", str(args.run.resolve()), "--serve", "--port", str(args.port)])
        config = load_config(args.config)
        if args.command == "check":
            print(json.dumps(check(config, files_only=args.files_only), indent=2))
            return 0
        if os.name == "nt":
            raise ValueError("Run/submit on Linux (or WSL); Windows may view a dashboard and validate input files")
        run, metadata = prepare(config, args.run)
        env = environment(config, run)
        if args.command == "submit":
            metadata["job_id"] = submit(config, run, env)
            (run / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(metadata, indent=2))
            return 0
        print(json.dumps(metadata, indent=2), flush=True)
        return run_local(run, env)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, ImportError) as error:
        hint = " Install the training and plotting requirements in the selected environment." if isinstance(error, ImportError) else ""
        print(f"Pipeline error: {error}{hint}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
