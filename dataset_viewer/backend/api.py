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
from dataset_viewer.backend.schemas import (CompositionPreviewRequest, DraftCreateRequest,
    DraftMembersRequest, DraftPublishRequest, DraftUpdateRequest)
from chess_app.registry.drafts import DatasetDraftStore, eligible_examples
from chess_app.registry.releases import write_dataset_reference
from chess_app.nlp.composition import compose_registry_datasets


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
        app.state.drafts = DatasetDraftStore(REPOSITORY_ROOT / "data" / "nlp" / "state" / "dataset_drafts")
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

    @app.get("/api/drafts")
    def drafts() -> list[dict[str, Any]]: return app.state.drafts.list()

    @app.post("/api/drafts", status_code=201)
    def create_draft(request: DraftCreateRequest) -> dict[str, Any]:
        try: return app.state.drafts.create(**request.model_dump())
        except ValueError as error: raise HTTPException(400, str(error)) from None

    @app.get("/api/drafts/{draft_id}")
    def draft(draft_id: str) -> dict[str, Any]:
        try: return app.state.drafts.preview(draft_id, app.state.registry.snapshot)
        except KeyError: raise HTTPException(404, "Draft not found") from None

    @app.patch("/api/drafts/{draft_id}")
    def update_draft(draft_id: str, request: DraftUpdateRequest) -> dict[str, Any]:
        try: return app.state.drafts.update(draft_id, request.model_dump(exclude_none=True))
        except KeyError: raise HTTPException(404, "Draft not found") from None
        except ValueError as error: raise HTTPException(400, str(error)) from None

    @app.post("/api/drafts/{draft_id}/members")
    def update_members(draft_id: str, request: DraftMembersRequest) -> dict[str, Any]:
        try:
            current = app.state.drafts.get(draft_id); selected = set(current.get("example_ids", []))
            ids = set(request.example_ids)
            for challenge_id in request.challenge_ids:
                ids.update(row["example_id"] for row in eligible_examples(app.state.registry.snapshot, challenge_id.upper())
                           if row["eligible"])
            if request.operation == "add": selected.update(ids)
            else: selected.difference_update(ids)
            app.state.drafts.update(draft_id, {"example_ids": sorted(selected)})
            return app.state.drafts.preview(draft_id, app.state.registry.snapshot)
        except KeyError: raise HTTPException(404, "Draft not found") from None
        except ValueError as error: raise HTTPException(400, str(error)) from None

    @app.delete("/api/drafts/{draft_id}", status_code=204)
    def delete_draft(draft_id: str) -> None:
        try: app.state.drafts.delete(draft_id)
        except KeyError: raise HTTPException(404, "Draft not found") from None

    @app.post("/api/drafts/{draft_id}/publish", status_code=201)
    def publish_draft(draft_id: str, request: DraftPublishRequest) -> dict[str, Any]:
        try:
            release = app.state.drafts.publish(draft_id, app.state.registry.registry_root, **request.model_dump())
            reference = None; reference_error = None
            if release["collection_kind"] == "training_release":
                output = REPOSITORY_ROOT / "artifacts" / "datasets" / release["dataset_id"].lower()
                try:
                    reference = write_dataset_reference(output, app.state.registry.registry_root,
                                                        release["dataset_id"], REPOSITORY_ROOT)
                except (OSError, ValueError) as error:
                    reference_error = f"Release published; optional trainer reference could not be written: {error}"
            app.state.registry.reload()
            return {"release": release, "reference": reference, "reference_error": reference_error}
        except KeyError: raise HTTPException(404, "Draft not found") from None
        except (OSError, ValueError) as error: raise HTTPException(400, str(error)) from None

    @app.post("/api/dataset-compositions/preview")
    def preview_composition(request: CompositionPreviewRequest) -> dict[str, Any]:
        try:
            metadata, _ = compose_registry_datasets(app.state.registry.registry_root, request.dataset_ids,
                                                    request.validation_dataset_ids)
            command = [".\\.venv\\Scripts\\python.exe", "-m", "chess_app.nlp", "train"]
            for dataset_id in request.dataset_ids: command.extend(["--dataset-id", dataset_id])
            for dataset_id in request.validation_dataset_ids or []: command.extend(["--validation-dataset-id", dataset_id])
            command.extend(["--output", "artifacts\\nlp\\NEW_EXPERIMENT"])
            return {"composition": metadata, "command": " ".join(command)}
        except (OSError, ValueError) as error: raise HTTPException(400, str(error)) from None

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

    @app.get("/api/gameplay/challenges")
    def gameplay_challenges(q: str = Query("", max_length=512),
                            offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=60),
                            grammar_only: bool = True):
        return app.state.registry.gameplay_challenges(q, offset=offset, limit=limit,
                                                     grammar_only=grammar_only)

    @app.get("/api/performance/latest")
    def latest_performance(challenge_id: str, checkpoint_id: str,
                           text_variant_id: str | None = None,
                           constrained_decoding: bool = True) -> dict[str, Any]:
        return {"result": app.state.inference.latest_result(challenge_id.upper(), text_variant_id,
                                                             checkpoint_id, constrained_decoding)}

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
