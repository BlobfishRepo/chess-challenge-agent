from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import Any

from chess_app.nlp.model import Seq2SeqTranslator


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: str
    path: Path
    name: str
    model_name: str
    size: str
    role: str
    epoch: int | None
    experiment_folder: str
    display_name: str
    recommended: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"checkpoint_id": self.checkpoint_id, "name": self.name,
                "model_name": self.model_name, "size": self.size, "role": self.role,
                "epoch": self.epoch, "path": self.path.as_posix(),
                "experiment_folder": self.experiment_folder, "display_name": self.display_name,
                "recommended": self.recommended}


class CheckpointService:
    def __init__(self, repository_root: Path):
        self.repository_root = repository_root.resolve()
        self.allowed_root = (self.repository_root / "artifacts" / "nlp").resolve()
        self._models: dict[tuple[str, str, bool | None], Any] = {}
        self._model_locks: dict[tuple[str, str, bool | None], threading.Lock] = {}
        self._lock = threading.RLock()

    def discover(self) -> list[Checkpoint]:
        found: list[Checkpoint] = []
        for config_path in self.allowed_root.rglob("nlp_configuration.json"):
            checkpoint = config_path.parent.resolve()
            if self.allowed_root != checkpoint and self.allowed_root not in checkpoint.parents:
                continue
            try:
                data = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            model_name = str(data.get("model_name") or "")
            lowered = model_name.casefold()
            if "flan-t5-small" not in lowered and "flan-t5-base" not in lowered:
                continue
            relative = checkpoint.relative_to(self.repository_root).as_posix()
            artifact_relative = checkpoint.relative_to(self.allowed_root)
            parts = artifact_relative.parts
            experiment_folder = parts[0] if parts else "(root)"
            remainder = parts[1:] if len(parts) > 1 else parts
            display_parts = list(remainder)
            if display_parts and display_parts[-1] in {"best", "last"}:
                display_parts[-1] = display_parts[-1].title()
            display_name = " / ".join(display_parts) or checkpoint.name
            checkpoint_id = hashlib.sha256(relative.encode()).hexdigest()[:16]
            size = "base" if "base" in lowered else "small"
            recommended = artifact_relative.as_posix().casefold() == "01_flan_smallandbase/flan-base-pilot-2026-e10/best"
            found.append(Checkpoint(checkpoint_id, checkpoint, relative, model_name, size,
                                    str(data.get("checkpoint_role") or checkpoint.name),
                                    data.get("checkpoint_epoch"), experiment_folder, display_name, recommended))
        catalog_path = self.repository_root / "checkpoints/parser/catalog.json"
        if catalog_path.is_file():
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            for folder, label in catalog["checkpoints"].items():
                relative = f'{catalog["reference_root"]}/{folder}'
                path = self.repository_root / relative
                required = ("adapter_model.safetensors", "adapter_config.json",
                            "tokenizer.json", "tokenizer_config.json", "nlp_configuration.json")
                if all((path / name).is_file() for name in required):
                    found.append(Checkpoint(f"corrective-qwen-{folder}", path, relative,
                                            catalog["base_model"], "1.5B", folder, None,
                                            "Finalized parsers", label, folder == catalog["preferred"]))
        return sorted(found, key=lambda item: (item.experiment_folder.casefold(), item.display_name.casefold(), item.size))

    @staticmethod
    def runtime_capabilities() -> dict[str, Any]:
        try:
            from chess_app.nlp.model import ml_dependencies
            torch, _, _ = ml_dependencies()
            cuda_available = bool(torch.cuda.is_available())
            device_name = torch.cuda.get_device_name(0) if cuda_available else None
            return {"cuda_available": cuda_available, "cuda_device_name": device_name,
                    "default_device": "cuda" if cuda_available else "cpu", "ml_dependencies_available": True}
        except (ImportError, RuntimeError, ValueError) as error:
            return {"cuda_available": False, "cuda_device_name": None, "default_device": "cpu",
                    "ml_dependencies_available": False, "error": str(error)}

    def resolve(self, checkpoint_id: str) -> Checkpoint:
        result = next((item for item in self.discover() if item.checkpoint_id == checkpoint_id), None)
        if result is None:
            raise ValueError("Unknown or incompatible checkpoint")
        return result

    def inspect(self, checkpoint_id: str, text: str, device: str, *, constrained: bool = True) -> tuple[dict[str, Any], Checkpoint]:
        checkpoint = self.resolve(checkpoint_id)
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda")
        causal = checkpoint_id.startswith("corrective-qwen-")
        key = checkpoint_id, device, constrained if causal else None
        with self._lock:
            if key not in self._models:
                if device == "cuda":
                    from chess_app.nlp.model import ml_dependencies
                    torch, _, _ = ml_dependencies()
                    if not torch.cuda.is_available():
                        raise ValueError("CUDA is not available in this Python environment")
                if causal:
                    from chess_app.nlp.causal import CausalTranslator
                    self._models[key] = CausalTranslator(checkpoint.path, device=device, constrained=constrained)
                else:
                    self._models[key] = Seq2SeqTranslator(checkpoint.path, device=device, torch_threads=1)
                self._model_locks[key] = threading.Lock()
            model, lock = self._models[key], self._model_locks[key]
        with lock:
            diagnostic = model.inspect(text) if causal else model.inspect(text, constrained=constrained)
            return diagnostic, checkpoint
