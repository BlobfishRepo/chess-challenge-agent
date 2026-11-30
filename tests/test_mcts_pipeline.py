"""No real Slurm submission: exercise barriers, real manifests, supervision and HTTP."""
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
from threading import Thread
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from chess_app.mcts import learning_pipeline as pipeline
from chess_app.mcts import pipeline_reporting as reporting


@pytest.fixture
def document(tmp_path):
    root = tmp_path / "sequence"
    root.mkdir()
    for name in ("source", "status", "runs", "logs"):
        (root / name).mkdir()
    doc = pipeline.plan(root)
    doc.update(revision="fixture-revision", submission="submitted")
    for index, stage in enumerate(doc["stages"], 1000):
        stage["job_id"] = str(index)
    pipeline.write_json(root / "pipeline.json", doc)
    return doc


def completed(doc, identity, *, terminal=False, state="passed", reason="training_time_budget"):
    stage = next(s for s in doc["stages"] if s["id"] == identity)
    row = dict(state=state, terminal=terminal, run=stage["run"], stop_reason=reason)
    pipeline.write_json(Path(doc["root"]) / "status" / f"{identity}.json", row)
    return row


def allow_dependencies(doc, stage):
    for identity in stage["dependencies"]:
        completed(doc, identity)


def summary(reason="training_time_budget", qualified=True):
    return {"rl_verified": True, "learning_evidence": {"passed": qualified}, "stop_reason": reason}


def test_order_barriers_fresh_scopes_and_all_four_full_continuations(document):
    stages = document["stages"]
    assert len(stages) == 13
    assert stages[1]["dependencies"] == stages[2]["dependencies"] == ["preflight"]
    for left, right in zip(stages[3::2], stages[4::2]):
        assert left["dependencies"] == right["dependencies"]
        assert {s["variant"] for s in (left, right)} == {"mcts", "hybrid"}
    assert stages[3]["dependencies"] == ["standard-mcts-01", "standard-hybrid-01"]
    assert stages[5]["dependencies"] == ["core-small-mcts-01", "core-small-hybrid-01"]
    assert all(s["resume_stage"] is None for s in stages[1:7])
    for stage in stages[7:]:
        assert stage["variant"] in stage["resume_stage"]
        assert stage["resume_stage"] in stage["dependencies"]
    for variant in ("mcts", "hybrid"):
        arm = [s for s in stages if s["scope"] == "core" and s["variant"] == variant]
        assert sum(s["seconds"] for s in arm) == 259200
        assert arm[-1]["seconds"] == 21600
    assert pipeline.slurm_time(86400) == "1-00:00:00"


def test_pipeline_seed_ranges_are_disjoint_for_full_core():
    from chess_app.mcts.extensive import validate_seed_ranges
    for scope in ("standard", "core-small", "core"):
        settings = pipeline.settings(scope)
        args = SimpleNamespace(seed=int(settings["CORE_SEED"]), max_games=int(settings["CORE_MAX_GAMES"]),
            value_validation_seed=int(settings["CORE_VALIDATION_SEED"]), value_validation_games=int(settings["CORE_VALIDATION_GAMES"]),
            value_validation_attempts=4, probe_seed=int(settings["CORE_PROBE_SEED"]), test_seed=int(settings["CORE_TEST_SEED"]),
            value_gate_source="calibration", calibration_seed=int(settings["CORE_CALIBRATION_SEED"]),
            calibration_every_games=int(settings["CORE_CALIBRATION_EVERY"]),
            calibration_games=int(settings["CORE_CALIBRATION_GAMES"]),
            calibration_attempts=int(settings["CORE_CALIBRATION_ATTEMPTS"]))
        validate_seed_ranges(args, 51)


def test_submit_captures_job_ids_and_both_previous_variants_in_dependency(document, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=f"{3000 + len(calls)};cluster\n")
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    pipeline.submit(document, ["--account=root", "--partition=unlimited"])
    assert len(calls) == 13
    assert "--dependency=afterok:3002:3003" in calls[3][0]
    assert "--dependency=afterok:3004:3005" in calls[5][0]
    assert all("--export=ALL" in command for command, _ in calls)
    assert all(kwargs["env"]["CORE_PIPELINE_SOURCE"] == document["source"] for _, kwargs in calls)
    assert pipeline.read_json(Path(document["root"]) / "pipeline.json")["submission"] == "submitted"


def test_partial_submission_cancels_only_jobs_created_for_this_pipeline(document, monkeypatch):
    for stage in document["stages"]:
        stage.pop("job_id")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sbatch":
            if len(calls) == 3:
                raise subprocess.CalledProcessError(1, command)
            return SimpleNamespace(stdout=str(9000 + len(calls)))
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.submit(document, [])
    assert calls[-1] == ["scancel", "9001", "9002"]
    assert pipeline.read_json(Path(document["root"]) / "pipeline.json")["submission"] == "failed"


@pytest.mark.parametrize("stdout,stderr,expected", [
    ("12345;cluster\n", "", "12345"),
    ("Submitted batch job 12345\n", "", "12345"),
    ("", "Submitted batch job 12345 on cluster ilab\n", "12345"),
    ("warning: 10 CPUs requested\n12345\n", "warning: 24 GB", "12345"),
    ("", "12345\n", None),
    ("", "sbatch.real: error: rejected 10 CPUs", None),
    ("12345\n67890\n", "", None),
])
def test_submission_reply_requires_an_unambiguous_complete_job_id(stdout, stderr, expected):
    assert pipeline.submission_job_id(stdout, stderr) == expected


def test_zero_exit_site_rejection_preserves_stderr_without_resubmitting(document, monkeypatch):
    for stage in document["stages"]:
        stage.pop("job_id")
    rejection = ("sbatch.real: error: Job rejected: Please do not specify the number of CPUs. "
                 "There is actually no limit.\nallocation failure: Unspecified error\n")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sbatch":
            return SimpleNamespace(stdout="", stderr=rejection, returncode=0)
        assert command[0] == "squeue"
        return SimpleNamespace(stdout="998877|unrelated-submission\n")
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    with pytest.raises(ValueError, match="Please do not specify the number of CPUs"):
        pipeline.submit(document, ["--account=root", "--partition=unlimited"])
    assert [command[0] for command in calls] == ["sbatch", "squeue"]
    root = Path(document["root"])
    reply = pipeline.read_json(root / "logs/submission-preflight.json")
    assert reply["stderr"] == rejection and reply["returncode"] == 0
    assert reply["recovery_error"] and "recovered_job_id" not in reply
    assert pipeline.read_json(root / "pipeline.json")["submission"] == "failed"


def test_missing_submission_output_recovers_only_its_unique_comment(document, monkeypatch):
    calls = []
    monkeypatch.setenv("SBATCH_CPUS_PER_TASK", "10")
    monkeypatch.setenv("SBATCH_PARTITION", "stale-partition")
    monkeypatch.setenv("PATH", os.environ["PATH"])
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sbatch":
            assert not any(key.startswith("SBATCH_") for key in kwargs["env"])
            assert kwargs["env"]["PATH"] == os.environ["PATH"]
            assert "--partition=unlimited" in command
            return SimpleNamespace(stdout="", stderr="", returncode=0)
        assert command[0] == "squeue" and "--format=%i|%k" in command
        token = next(arg.removeprefix("--comment=") for arg in calls[-2] if arg.startswith("--comment="))
        return SimpleNamespace(stdout=f"998877|unrelated-submission\n{6000 + len(calls)}|{token}\n")
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    pipeline.submit(document, ["--partition=unlimited"])
    assert len(calls) == 26
    assert all(stage["job_id"] != "998877" for stage in document["stages"])
    assert len({stage["submission_token"] for stage in document["stages"]}) == 13
    reply = pipeline.read_json(Path(document["root"]) / "logs/submission-preflight.json")
    assert reply["recovered_job_id"] == document["stages"][0]["job_id"]


def test_ambiguous_recovery_fails_and_cancels_only_verified_prior_jobs(document, monkeypatch):
    for stage in document["stages"]:
        stage.pop("job_id")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sbatch":
            return SimpleNamespace(stdout="12345" if len(calls) == 1 else "", stderr="", returncode=0)
        if command[0] == "squeue":
            token = document["stages"][1]["submission_token"]
            return SimpleNamespace(stdout=f"777|{token}\n888|{token}\n999|another-user-job\n")
        assert command == ["scancel", "12345"]
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    with pytest.raises(ValueError, match="No submission retry was attempted"):
        pipeline.submit(document, [])
    assert [command[0] for command in calls] == ["sbatch", "sbatch", "squeue", "scancel"]


def test_nonzero_submission_error_is_saved(document, monkeypatch):
    for stage in document["stages"]:
        stage.pop("job_id")
    def run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output="", stderr="Invalid account")
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.submit(document, [])
    reply = pipeline.read_json(Path(document["root"]) / "logs/submission-preflight.json")
    assert reply["returncode"] == 1 and reply["stderr"] == "Invalid account"


def test_site_entrypoints_do_not_request_rejected_cpu_counts():
    for name in ("train_learning_pipeline.slurm", "train_core_extensive.slurm"):
        script = (Path("scripts") / name).read_text()
        directives = [line for line in script.splitlines() if line.startswith("#SBATCH")]
        assert not any("--cpus-per-task" in line or "--ntasks" in line or " -c" in line for line in directives)
        assert "#SBATCH --gpus=1" in directives


def test_failed_pilot_blocks_expansion_but_preserves_the_sibling_pilot(document, monkeypatch):
    stage = document["stages"][1]
    allow_dependencies(document, stage)
    def child(command, environment, source):
        pipeline.write_json(Path(environment["CORE_RUN"]) / "summary.json", summary("game_limit", qualified=False))
        return 0  # A successful process exit alone is insufficient.
    monkeypatch.setattr(pipeline, "child_process", child)
    cancelled = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **kwargs: cancelled.extend(command) or SimpleNamespace(stdout=""))
    assert pipeline.run_stage(Path(document["root"]), stage["id"]) == 3
    assert pipeline.stage_status(Path(document["root"]), stage["id"])["state"] == "failed"
    assert document["stages"][2]["job_id"] not in cancelled
    assert all(s["job_id"] in cancelled for s in document["stages"][3:])
    view = reporting.read_pipeline(Path(document["root"]))
    assert view["state"] == "stopped" and view["stages"][3]["state"] == "blocked"


def test_prerequisite_status_is_verified_before_starting_training(document, monkeypatch):
    monkeypatch.setattr(pipeline, "child_process", lambda *a: pytest.fail("must not train"))
    monkeypatch.setattr(pipeline, "cancel_descendants", lambda *a, **k: None)
    assert pipeline.run_stage(Path(document["root"]), document["stages"][3]["id"]) == 3


def test_full_core_continuation_uses_own_resume_and_ignores_stale_core_environment(document, monkeypatch):
    stage = document["stages"][7]
    allow_dependencies(document, stage)
    previous = next(s for s in document["stages"] if s["id"] == stage["resume_stage"])
    checkpoint = Path(previous["run"]) / "resume.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"committed state fixture")
    monkeypatch.setenv("CORE_WARM_START", "unrelated-old-run")
    monkeypatch.setenv("CORE_READINESS_ONLY", "1")
    captured = {}
    def child(command, environment, source):
        captured.update(environment)
        pipeline.write_json(Path(environment["CORE_RUN"]) / "summary.json", summary())
        return 0
    monkeypatch.setattr(pipeline, "child_process", child)
    assert pipeline.run_stage(Path(document["root"]), stage["id"]) == 0
    assert captured["CORE_RESUME"] == str(checkpoint)
    assert captured["CORE_SCOPE"] == "core" and captured["CORE_SOURCE_REVISION"] == document["revision"]
    assert "CORE_WARM_START" not in captured and "CORE_READINESS_ONLY" not in captured
    assert pipeline.stage_status(Path(document["root"]), stage["id"])["state"] == "passed"


def test_early_stopped_full_arm_skips_remaining_slices_without_restarting(document, monkeypatch):
    stage = document["stages"][7]
    allow_dependencies(document, stage)
    previous = completed(document, stage["resume_stage"], terminal=True, state="early_stopped",
                         reason="development_playing_score_plateau")
    monkeypatch.setattr(pipeline, "child_process", lambda *a: pytest.fail("must not reset stopped training"))
    assert pipeline.run_stage(Path(document["root"]), stage["id"]) == 0
    status = pipeline.stage_status(Path(document["root"]), stage["id"])
    assert status["state"] == "skipped" and status["run"] == previous["run"] and status["terminal"]
    before = json.dumps(status, sort_keys=True)
    with pytest.raises(FileExistsError):
        pipeline.run_stage(Path(document["root"]), stage["id"])
    assert json.dumps(pipeline.stage_status(Path(document["root"]), stage["id"]), sort_keys=True) == before


@pytest.mark.parametrize("reason", ["learned_value_gate_persistently_closed", "development_playing_coverage_unavailable", "low_disk_space"])
def test_zero_exit_with_health_stop_does_not_silently_extend_full_training(reason):
    with pytest.raises(RuntimeError, match="health/error stop"):
        pipeline.training_result({"scope": "core"}, summary(reason))


def test_scheduler_failure_overrides_a_stale_running_file_and_blocks_descendants(document):
    stage = document["stages"][1]
    completed(document, stage["id"], state="running")
    data = reporting.read_pipeline(Path(document["root"]), {stage["job_id"]: {"state": "OUT_OF_MEMORY", "detail": "0:125"}})
    assert data["stages"][1]["state"] == "failed" and data["stages"][3]["state"] == "blocked"
    assert "OUT_OF_MEMORY" in reporting.page(data)


def test_dashboard_follows_both_variants_into_new_scopes_and_is_read_only(document):
    for stage in document["stages"][1:5]:
        pipeline.write_json(Path(stage["run"]) / "progress.json", {"phase": "collecting_training_games", "attempts": 16})
        pipeline.write_json(Path(stage["run"]) / "iteration-0001.json", {"iteration": 1, "elapsed_seconds": 3600,
            "losses": {"policy_loss": 1., "value_loss": .2}, "episodes": [], "value_search_weight": .05,
            "fixed_development_loss": {"adequate": True, "value_mse": .3}})
    path = Path(document["root"])
    data = reporting.read_pipeline(path)
    assert data["selected"]["mcts"]["stage"] == "core-small-mcts-01"
    assert data["selected"]["hybrid"]["stage"] == "core-small-hybrid-01"
    before = (path / "pipeline.json").read_bytes()
    with reporting.server(path, 0, scheduler=False) as dashboard:
        thread = Thread(target=dashboard.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{dashboard.server_port}"
            assert dashboard.server_address[0] == "127.0.0.1"
            with urllib.request.urlopen(base) as response:
                content = response.read()
                assert b"core-small-mcts-01" in content and b"polyline" in content
            with urllib.request.urlopen(base + "/data.json") as response:
                selected = json.loads(response.read())["selected"]["hybrid"]["data"]
                assert selected["progress"]["attempts"] == 16 and selected["rounds"][0]["value_mse"] == .2
            with urllib.request.urlopen(base + "/run/standard-mcts-01") as response:
                assert b"Back to pipeline" in response.read()
            for route in ("/run/../../data/registry/challenges.jsonl", "/unknown"):
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(base + route)
                assert error.value.code == 404
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(urllib.request.Request(base, data=b"change", method="POST"))
            assert error.value.code == 501
        finally:
            dashboard.shutdown()
            thread.join(5)
    assert (path / "pipeline.json").read_bytes() == before


def test_busy_dashboard_port_aborts_before_submission_or_creating_outputs(tmp_path, monkeypatch):
    with socket.socket() as existing:
        existing.bind(("127.0.0.1", 0))
        existing.listen()
        monkeypatch.setattr(pipeline.subprocess, "run", lambda *a, **k: pytest.fail("no submission or git operation"))
        with pytest.raises(OSError):
            pipeline.main(["submit", "--output", str(tmp_path / "uncreated"), "--port", str(existing.getsockname()[1])])
        assert not (tmp_path / "uncreated").exists()


@pytest.mark.parametrize("argument", ["--dependency=afterany:1", "--depend=afterany:1", "--export=NONE", "--chdir=/other", "-Jother"])
def test_pipeline_rejects_sbatch_options_that_bypass_its_ordering(argument):
    with pytest.raises(ValueError):
        pipeline.validate_sbatch_args([argument])


def test_source_snapshot_preserves_tracked_bootstrap_and_registry_without_touching_checkout(tmp_path):
    repository = Path.cwd()
    if not (repository / ".git").exists():
        pytest.skip("Checkout archive integration is checked separately; preflight runs inside an immutable snapshot")
    git_root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
    if Path(git_root).resolve() != repository.resolve():
        pytest.skip("Checkout archive integration is checked separately; preflight runs inside an immutable snapshot")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    parent = Path("artifacts/mcts/remote-bootstrap-v1/final.pt")
    before = hashlib.sha256(parent.read_bytes()).hexdigest()
    target = tmp_path / "source"
    pipeline.snapshot_sources(repository, target, revision)
    assert hashlib.sha256((target / parent).read_bytes()).hexdigest() == before
    assert (target / "data/registry/datasets.jsonl").is_file()
    assert not (target / "data_collection").exists() and not (target / "experiments").exists()
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == before
    with pytest.raises(FileExistsError):
        pipeline.snapshot_sources(repository, target, revision)


def test_cancel_targets_only_manifest_job_ids(document, monkeypatch):
    commands = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **kwargs: commands.append(command) or SimpleNamespace(stdout=""))
    assert pipeline.main(["cancel", "--pipeline", document["root"]]) == 0
    assert commands == [["scancel", *(s["job_id"] for s in document["stages"])]]
    assert pipeline.read_json(Path(document["root"]) / "pipeline.json")["cancel_requested"]


def test_scheduler_signal_is_relayed_to_trainer_and_handlers_restored(tmp_path, monkeypatch):
    relayed = []
    before = signal.getsignal(signal.SIGTERM)
    class Child:
        def poll(self):
            return None
        def send_signal(self, number):
            relayed.append(number)
        def wait(self):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return 0
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *a, **k: Child())
    assert pipeline.child_process(["trainer"], {}, str(tmp_path)) == 0
    assert relayed == [signal.SIGTERM] and signal.getsignal(signal.SIGTERM) == before


def test_snapshot_rejects_archive_traversal_without_overwriting_files(tmp_path, monkeypatch):
    from io import BytesIO
    import tarfile
    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as stream:
        entry = tarfile.TarInfo("../sentinel")
        entry.size = 3
        stream.addfile(entry, BytesIO(b"bad"))
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("preserved")
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=archive.getvalue()))
    with pytest.raises(ValueError, match="Unsafe"):
        pipeline.snapshot_sources(tmp_path, tmp_path / "source", "fixture")
    assert sentinel.read_text() == "preserved"


def test_one_command_creates_manifest_submits_every_stage_then_starts_dashboard(tmp_path, monkeypatch):
    # A dashboard may already be running on the default port on this node.
    # Exercise the launcher's real port check using an OS-selected test port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    repository = tmp_path / "checkout"
    repository.mkdir()
    monkeypatch.chdir(repository)
    root = tmp_path / "pipeline"
    submitted, dashboard = [], []
    def command(arguments, **kwargs):
        if arguments[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return SimpleNamespace(stdout=str(repository))
        if arguments[:2] == ["git", "status"]:
            return SimpleNamespace(stdout="")
        if arguments[:3] == ["git", "rev-parse", "HEAD"]:
            return SimpleNamespace(stdout="immutable-revision")
        assert arguments[0] == "sbatch"
        submitted.append(arguments)
        assert kwargs["env"]["PIPELINE_PYTHON"]
        return SimpleNamespace(stdout=str(5000 + len(submitted)))
    monkeypatch.setattr(pipeline.subprocess, "run", command)
    monkeypatch.setattr(pipeline, "snapshot_sources", lambda repo, target, revision: target.mkdir())
    monkeypatch.setattr(pipeline, "start_dashboard", lambda path, port: dashboard.append((path, port)))
    assert pipeline.main(["submit", "--output", str(root), "--port", str(port),
                          "--account=root", "--partition=unlimited"]) == 0
    manifest = pipeline.read_json(root / "pipeline.json")
    assert manifest["revision"] == "immutable-revision" and manifest["submission"] == "submitted"
    assert len(submitted) == 13 and dashboard == [(root / "pipeline.json", port)]


def test_pipeline_shell_entrypoints_have_unix_syntax():
    import shutil
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash unavailable")
    for script in ("scripts/submit_learning_pipeline.sh", "scripts/train_learning_pipeline.slurm", "scripts/train_core_extensive.slurm"):
        subprocess.run([bash, "-n", str(Path(script).resolve())], capture_output=True, check=True)


def test_complete_sequence_promotes_both_pilots_and_honors_full_core_early_stops(document, monkeypatch):
    calls = []
    def child(command, environment, source):
        if environment.get("CORE_PREFLIGHT") == "1":
            calls.append("preflight")
            return 0
        run = Path(environment["CORE_RUN"])
        calls.append(run.name)
        scope = environment["CORE_SCOPE"]
        reason = ("development_playing_score_plateau" if scope == "core" and environment.get("CORE_RESUME")
                  else "training_time_budget" if scope == "core" else "game_limit")
        pipeline.write_json(run / "summary.json", summary(reason))
        (run / "resume.pt").write_bytes(b"committed state")
        pipeline.write_json(run / "progress.json", {"phase": "stopped", "attempts": 128, "stop_reason": reason})
        return 0
    monkeypatch.setattr(pipeline, "child_process", child)
    for stage in document["stages"]:
        assert pipeline.run_stage(Path(document["root"]), stage["id"]) == 0
    assert len(calls) == 9 and calls[:5] == ["preflight", "standard-mcts-01", "standard-hybrid-01", "core-small-mcts-01", "core-small-hybrid-01"]
    data = reporting.read_pipeline(Path(document["root"]))
    assert data["state"] == "finished"
    assert sum(s["state"] == "skipped" for s in data["stages"]) == 4
    assert data["selected"]["hybrid"]["data"]["progress"]["stop_reason"] == "development_playing_score_plateau"
