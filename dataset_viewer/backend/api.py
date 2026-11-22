from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from dataset_viewer.backend.checkpoints import CheckpointService
from dataset_viewer.backend.inference_service import InferenceService
from dataset_viewer.backend.registry_service import RegistryService
from dataset_viewer.backend.reward_adapter import visualize_grammar
from dataset_viewer.backend.schemas import BatchRequest, GrammarRequest, InferenceRequest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = RegistryService(REPOSITORY_ROOT / "data" / "registry")
        checkpoints = CheckpointService(REPOSITORY_ROOT)
        app.state.registry = registry
        app.state.checkpoints = checkpoints
        app.state.inference = InferenceService(registry, checkpoints,
                                               REPOSITORY_ROOT / "dataset_viewer" / "results")
        yield

    app = FastAPI(title="Chess NLP Dataset Viewer API", version="1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5174", "http://localhost:5174"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        checkpoints = app.state.checkpoints.discover()
        return {"status": "ok", "repository_root": str(REPOSITORY_ROOT),
                "registry_root": str(app.state.registry.registry_root),
                "artifact_root": str(app.state.checkpoints.allowed_root),
                "challenges": len(app.state.registry.snapshot.challenges),
                "datasets": len(app.state.registry.snapshot.datasets), "checkpoints": len(checkpoints)}

    @app.get("/api/datasets")
    def datasets() -> list[dict[str, Any]]: return app.state.registry.datasets()

    @app.get("/api/checkpoints")
    def checkpoints() -> list[dict[str, Any]]:
        return [item.to_dict() for item in app.state.checkpoints.discover()]

    @app.get("/api/runtime")
    def runtime() -> dict[str, Any]:
        return app.state.checkpoints.runtime_capabilities()

    @app.get("/api/challenges")
    def challenges(search: str = "", dataset_id: str | None = None,
                   split: str | None = Query(None, pattern="^(train|validation|test)$"),
                   coverage: str | None = Query(None, pattern="^(translated|missing|ambiguous_or_unsupported)$"),
                   review: str | None = Query(None, pattern="^(reviewed|unreviewed)$"),
                   membership: str | None = Query(None, pattern="^(included|excluded)$"),
                   performance: str | None = Query(None, pattern="^(correct|valid_incorrect|invalid|valid_no_ground_truth)$"),
                   checkpoint_id: str | None = None, constrained_decoding: bool | None = None) -> dict[str, Any]:
        rows = app.state.registry.list_challenges(search=search, dataset_id=dataset_id, split=split,
            coverage=coverage, review=review, membership=membership, performance=performance,
            performance_keys=app.state.inference.performance_keys(checkpoint_id, constrained_decoding),
            performance_statuses=app.state.inference.performance_statuses(checkpoint_id, constrained_decoding))
        return {"count": len(rows), "items": rows}

    @app.get("/api/challenges/{challenge_id}")
    def detail(challenge_id: str) -> dict[str, Any]:
        try: return app.state.registry.detail(challenge_id.upper())
        except KeyError: raise HTTPException(404, "Challenge not found") from None

    @app.post("/api/inference")
    def infer(request: InferenceRequest) -> dict[str, Any]:
        try:
            ground = None
            if request.challenge_id:
                canonical_text, ground = app.state.registry.inference_input(request.challenge_id, request.text_variant_id)
                if canonical_text != request.text:
                    raise ValueError("Inference text does not match the selected registry variant")
            return app.state.inference.infer(request.checkpoint_id, request.text, request.device,
                challenge_id=request.challenge_id, text_variant_id=request.text_variant_id, ground=ground,
                constrained_decoding=request.constrained_decoding)
        except ValueError as error: raise HTTPException(400, str(error)) from None

    @app.post("/api/batches", status_code=202)
    def start_batch(request: BatchRequest) -> dict[str, str]:
        try:
            return {"job_id": app.state.inference.start_batch(request.checkpoint_id,
                    request.challenge_ids, request.device, request.input_mode, request.constrained_decoding)}
        except (KeyError, ValueError) as error: raise HTTPException(400, str(error)) from None

    @app.get("/api/batches/{job_id}")
    def batch(job_id: str) -> dict[str, Any]:
        result = app.state.inference.get_job(job_id)
        if result is None: raise HTTPException(404, "Batch job not found")
        return result

    @app.post("/api/batches/{job_id}/cancel")
    def cancel_batch(job_id: str) -> dict[str, Any]:
        try: return app.state.inference.cancel_batch(job_id)
        except KeyError: raise HTTPException(404, "Batch job not found") from None

    @app.post("/api/grammar/visualize")
    def visualize(request: GrammarRequest) -> dict[str, Any]: return visualize_grammar(request.grammar)

    return app


app = create_app()
