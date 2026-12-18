from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid
from typing import Any

from chess_app.nlp.contracts import TranslationResult
from dataset_viewer.backend.checkpoints import CheckpointService
from dataset_viewer.backend.registry_service import RegistryService
from dataset_viewer.backend.reward_adapter import visualize_grammar


class InferenceService:
    def __init__(self, registry: RegistryService, checkpoints: CheckpointService, results_root: Path):
        self.registry, self.checkpoints, self.results_root = registry, checkpoints, results_root
        self.jobs: dict[str, dict[str, Any]] = {}
        self._futures: dict[str, Future] = {}
        self.performance: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dataset-viewer-inference")
        self._load_results()

    def _load_results(self) -> None:
        if not self.results_root.is_dir(): return
        for path in self.results_root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data.get("results"), list):
                    self.performance.extend(self._reconcile_result(row) for row in data["results"])
            except (OSError, ValueError): pass

    @staticmethod
    def _compare(diagnostic: dict, ground: dict | None) -> tuple[bool, bool | None, str | None]:
        translation = diagnostic.get("translation")
        valid = bool(translation and translation.get("status") == "translated" and translation.get("rules"))
        predicted = translation["rules"][0] if valid else None
        if not ground or not ground.get("grammar"):
            return valid, None, predicted
        return valid, bool(valid and predicted == ground["grammar"]), predicted

    def _reconcile_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Recompare persisted predictions with the registry's current active annotation."""
        row = dict(result)
        challenge_id = row.get("challenge_id")
        if not challenge_id: return row
        try:
            _, ground = self.registry.inference_input(challenge_id, row.get("text_variant_id"))
        except (KeyError, ValueError):
            return row
        predicted = row.get("predicted_grammar")
        valid = bool(row.get("grammar_valid") and predicted)
        exact = None if not ground or not ground.get("grammar") else bool(valid and predicted == ground["grammar"])
        row.update(ground_truth=ground.get("grammar") if ground else None, exact_match=exact,
                   performance_category=("invalid" if not valid else "correct" if exact is True
                                         else "valid_incorrect" if exact is False else "valid_no_ground_truth"))
        return row

    def latest_result(self, challenge_id: str, text_variant_id: str | None, checkpoint_id: str,
                      constrained_decoding: bool) -> dict[str, Any] | None:
        matches = [row for row in self.performance if row.get("challenge_id") == challenge_id
                   and row.get("text_variant_id") == text_variant_id
                   and row.get("checkpoint_id") == checkpoint_id
                   and bool(row.get("constrained_decoding")) == constrained_decoding]
        return max(matches, key=lambda row: str(row.get("evaluated_at") or ""), default=None)

    def infer(self, checkpoint_id: str, text: str, device: str, *, challenge_id: str | None = None,
              text_variant_id: str | None = None, ground: dict | None = None,
              constrained_decoding: bool = True) -> dict[str, Any]:
        started = time.perf_counter()
        diagnostic, checkpoint = self.checkpoints.inspect(checkpoint_id, text, device,
                                                          constrained=constrained_decoding)
        duration = time.perf_counter() - started
        valid, exact, predicted = self._compare(diagnostic, ground)
        category = "invalid" if not valid else "correct" if exact is True else "valid_incorrect" if exact is False else "valid_no_ground_truth"
        return {"challenge_id": challenge_id, "text_variant_id": text_variant_id, "input_text": text,
                "checkpoint_id": checkpoint_id, "checkpoint_name": checkpoint.name, "device": device,
                "ground_truth": ground.get("grammar") if ground else None,
                "raw_generation": diagnostic.get("raw_generation"), "translation": diagnostic.get("translation"),
                "validation_error": diagnostic.get("validation_error"), "grammar_valid": valid,
                "decoding": diagnostic.get("decoding", "unconstrained"),
                "constrained_decoding": constrained_decoding,
                "constraint_failure": diagnostic.get("constraint_failure", False),
                "exact_match": exact, "predicted_grammar": predicted, "performance_category": category,
                "duration_seconds": duration, "reward_machine": visualize_grammar(predicted),
                "evaluated_at": datetime.now(timezone.utc).isoformat()}

    def start_batch(self, checkpoint_id: str, challenge_ids: list[str], device: str, input_mode: str,
                    constrained_decoding: bool = True) -> str:
        checkpoint = self.checkpoints.resolve(checkpoint_id)
        self.cancel_all_batches()
        job_id = uuid.uuid4().hex
        job = {"job_id": job_id, "status": "queued", "checkpoint_id": checkpoint_id,
               "checkpoint_name": checkpoint.name, "device": device, "input_mode": input_mode,
               "constrained_decoding": constrained_decoding,
               "total": 0, "completed": 0, "results": [], "metrics": None, "error": None}
        with self._lock: self.jobs[job_id] = job
        future = self._executor.submit(self._run_batch, job_id, list(dict.fromkeys(challenge_ids)))
        with self._lock: self._futures[job_id] = future
        return job_id

    def cancel_batch(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None: raise KeyError(job_id)
            if job["status"] in {"complete", "failed", "cancelled"}: return job
            job["status"] = "cancelling"
            future = self._futures.get(job_id)
            if future is not None and future.cancel(): job["status"] = "cancelled"
            return job

    def cancel_all_batches(self) -> None:
        with self._lock:
            active_ids = [job_id for job_id, job in self.jobs.items()
                          if job["status"] in {"queued", "running", "cancelling"}]
        for job_id in active_ids: self.cancel_batch(job_id)

    def _cancel_requested(self, job_id: str) -> bool:
        with self._lock: return self.jobs[job_id]["status"] in {"cancelling", "cancelled"}

    def _finish_cancel(self, job_id: str) -> None:
        with self._lock: self.jobs[job_id]["status"] = "cancelled"

    def _run_batch(self, job_id: str, challenge_ids: list[str]) -> None:
        job = self.jobs[job_id]
        try:
            if self._cancel_requested(job_id):
                self._finish_cancel(job_id); return
            inputs = []
            for cid in challenge_ids:
                if self._cancel_requested(job_id):
                    self._finish_cancel(job_id); return
                detail = self.registry.detail(cid)
                variants = detail["variants"] if job["input_mode"] == "all_variants" else [
                    next((v for v in detail["variants"] if v.get("variant_type") == "canonical"),
                         {"text": detail["challenge"]["challenge_text"], "text_variant_id": None, "annotations": []})]
                for variant in variants:
                    vid = variant.get("text_variant_id")
                    text, ground = self.registry.inference_input(cid, vid)
                    inputs.append((cid, vid, text, ground))
            with self._lock:
                if self._cancel_requested(job_id):
                    self._finish_cancel(job_id); return
                job.update(status="running", total=len(inputs))
            for cid, vid, text, ground in inputs:
                if self._cancel_requested(job_id):
                    self._finish_cancel(job_id); return
                try:
                    result = self.infer(job["checkpoint_id"], text, job["device"], challenge_id=cid,
                                        text_variant_id=vid, ground=ground,
                                        constrained_decoding=job["constrained_decoding"])
                except Exception as error:
                    result = {"challenge_id": cid, "text_variant_id": vid, "input_text": text,
                              "checkpoint_id": job["checkpoint_id"], "checkpoint_name": job["checkpoint_name"],
                              "device": job["device"], "ground_truth": ground.get("grammar") if ground else None,
                              "raw_generation": None, "translation": None, "validation_error": str(error),
                              "grammar_valid": False, "decoding": "not_run",
                              "constrained_decoding": job["constrained_decoding"], "constraint_failure": False,
                              "exact_match": False if ground and ground.get("grammar") else None,
                              "predicted_grammar": None, "performance_category": "inference_error",
                              "duration_seconds": 0.0, "reward_machine": visualize_grammar(None),
                              "evaluated_at": datetime.now(timezone.utc).isoformat()}
                with self._lock:
                    if self._cancel_requested(job_id):
                        self._finish_cancel(job_id); return
                    job["results"].append(result); job["completed"] += 1
                    self.performance.append(result)
            rows = job["results"]
            exact_rows = [r for r in rows if r["exact_match"] is not None]
            job["metrics"] = {"evaluated_examples": len(rows),
                              "syntax_validity_rate": sum(r["grammar_valid"] for r in rows) / len(rows) if rows else 0,
                              "exact_match_accuracy": sum(r["exact_match"] is True for r in exact_rows) / len(exact_rows) if exact_rows else None,
                              "ground_truth_examples": len(exact_rows),
                              "mean_inference_latency": sum(r["duration_seconds"] for r in rows) / len(rows) if rows else 0}
            errors = sum(row.get("performance_category") == "inference_error" for row in rows)
            job["error"] = f"{errors} example(s) could not be evaluated; see the result rows." if errors else None
            self._persist({**job, "status": "complete"})
            job["status"] = "complete"
        except Exception as error:
            if self._cancel_requested(job_id): self._finish_cancel(job_id)
            else: job.update(status="failed", error=str(error))

    def _persist(self, job: dict[str, Any]) -> None:
        self.results_root.mkdir(parents=True, exist_ok=True)
        payload = {key: value for key, value in job.items() if key != "error"}
        path = self.results_root / f"batch-{job['job_id']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock: return self.jobs.get(job_id)

    def performance_keys(self, checkpoint_id: str | None = None,
                         constrained_decoding: bool | None = None) -> set[str]:
        result = set()
        for row in self.performance:
            if checkpoint_id and row.get("checkpoint_id") != checkpoint_id: continue
            if constrained_decoding is not None and bool(row.get("constrained_decoding")) != constrained_decoding: continue
            category = row.get("performance_category")
            if row.get("challenge_id") and category: result.add(f"{row['challenge_id']}:{category}")
        return result

    def performance_statuses(self, checkpoint_id: str | None = None,
                             constrained_decoding: bool | None = None) -> dict[str, str]:
        """Summarize recorded batch outcomes per challenge for the selected model."""
        categories: dict[str, set[str]] = {}
        for row in self.performance:
            if checkpoint_id and row.get("checkpoint_id") != checkpoint_id: continue
            if constrained_decoding is not None and bool(row.get("constrained_decoding")) != constrained_decoding: continue
            challenge_id, category = row.get("challenge_id"), row.get("performance_category")
            if challenge_id and category:
                categories.setdefault(challenge_id, set()).add(category)
        return {challenge_id: next(iter(values)) if len(values) == 1 else "mixed"
                for challenge_id, values in categories.items()}
