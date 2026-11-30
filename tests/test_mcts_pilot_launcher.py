"""Exercise submission dependencies/settings with sbatch mocked; submit no jobs."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_pilot_pair_waits_for_preflight_and_uses_bounded_matched_settings(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt":
        bash = "C:/Program Files/Git/bin/bash.exe"
    if not bash or not Path(bash).exists():
        pytest.skip("Bash unavailable")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = Path("scripts/submit_learning_pilot.sh")
    (scripts / source.name).write_text(source.read_text(), encoding="utf-8", newline="\n")
    count, log = tmp_path / "count", tmp_path / "calls"
    count.write_text("9000\n", newline="\n")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("CORE_")}
    environment.update(MOCK_COUNT=count.as_posix(), MOCK_LOG=log.as_posix())
    command = '''
sbatch() {
  local task_number
  read -r task_number < "$MOCK_COUNT"
  task_number=$((task_number + 1))
  printf '%s\n' "$task_number" > "$MOCK_COUNT"
  printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$*" "${CORE_PREFLIGHT:-0}" "${CORE_VARIANT:-}" "${CORE_SCOPE:-}" "${CORE_SIMULATIONS:-}" "${CORE_UPDATES_PER_ROUND:-}" "${CORE_REQUIRE_IMPROVEMENT:-}" "${CORE_VALUE_GATE_SOURCE:-}" >> "$MOCK_LOG"
  printf '%s;cluster\n' "$task_number"
}
export -f sbatch
bash scripts/submit_learning_pilot.sh --account=root --partition=unlimited
'''
    result = subprocess.run([bash, "-c", command], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert len(calls) == 3 and "|1|" in calls[0]
    assert all("--dependency=afterok:9001" in row for row in calls[1:])
    assert calls[1].endswith("|0|mcts|standard|128|16|1|calibration")
    assert calls[2].endswith("|0|hybrid|standard|128|16|1|calibration")
    assert "learning-standard-mcts-9002" in result.stdout and "pilot-hybrid-9003.log" in result.stdout
    assert "--time=06:00:00" in calls[1]
    for name in ("submit_learning_pilot.sh", "train_core_extensive.slurm"):
        subprocess.run([bash, "-n", str(Path.cwd() / "scripts" / name)], capture_output=True, check=True)
