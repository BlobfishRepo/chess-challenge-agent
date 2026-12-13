"""LoRA fine-tuning and greedy inference for instruction-tuned causal LMs."""

from __future__ import annotations

from copy import deepcopy
from importlib.metadata import version
import math
from pathlib import Path
import platform
import random
from time import perf_counter

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, meaning_key, model_target
from chess_app.nlp.evaluation import evaluate_examples, summarize_details
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.model import parse_target_output
from chess_app.nlp.training import git_provenance, selection_score


CAUSAL_SYSTEM_PROMPT = (
    "Translate the user's natural-language chess challenge into the authoritative formal grammar. "
    "Return only `TRANSLATED <grammar>`, `AMBIGUOUS <reason>`, or `UNSUPPORTED <reason>`."
)
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def causal_dependencies():
    try:
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_constant_schedule_with_warmup
    except ImportError as error:
        raise ValueError("Causal training requires torch, transformers, and peft") from error
    return torch, AutoModelForCausalLM, AutoTokenizer, LoraConfig, PeftModel, TaskType, get_peft_model, get_constant_schedule_with_warmup


def _messages(text: str) -> list[dict]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Challenge text cannot be blank")
    return [{"role": "system", "content": CAUSAL_SYSTEM_PROMPT},
            {"role": "user", "content": text.strip()}]


def format_prompt(tokenizer, text: str) -> str:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The causal tokenizer has no native chat template")
    return tokenizer.apply_chat_template(_messages(text), tokenize=False, add_generation_prompt=True)


def tokenize_causal_examples(rows, tokenizer, max_sequence_tokens: int,
                             max_completion_tokens: int, target_representation="grammar") -> list[dict]:
    """Tokenize prompt+answer and mask every non-answer token from the loss."""
    encoded = []
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The causal tokenizer has no EOS token")
    for row in rows:
        target = TranslationResult.from_dict(row["target"])
        output = model_target(target)
        if target_representation != "grammar":
            raise ValueError("Causal training currently supports authoritative grammar targets only")
        prompt_ids = tokenizer(format_prompt(tokenizer, row["text"]), add_special_tokens=False,
                               truncation=False)["input_ids"]
        completion_ids = tokenizer(output, add_special_tokens=False, truncation=False)["input_ids"] + [eos]
        if len(completion_ids) > max_completion_tokens:
            raise ValueError(f"Completion limit exceeded for {row['example_id']}; no truncation is allowed")
        ids = prompt_ids + completion_ids
        if len(ids) > max_sequence_tokens:
            raise ValueError(f"Sequence limit exceeded for {row['example_id']}; no truncation is allowed")
        recovered = parse_target_output(tokenizer.decode(completion_ids[:-1], skip_special_tokens=True))
        if meaning_key(recovered) != meaning_key(target):
            raise ValueError(f"Lossy target-tokenizer round trip for {row['example_id']}")
        encoded.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                        "labels": [-100] * len(prompt_ids) + completion_ids,
                        "prompt_tokens": len(prompt_ids), "completion_tokens": len(completion_ids)})
    return encoded


def make_causal_batch(items, pad_id, torch, device):
    length = max(len(item["input_ids"]) for item in items)
    def padded(item, key, value):
        return item[key] + [value] * (length - len(item[key]))
    return {"input_ids": torch.tensor([padded(item, "input_ids", pad_id) for item in items], device=device),
            "attention_mask": torch.tensor([padded(item, "attention_mask", 0) for item in items], device=device),
            "labels": torch.tensor([padded(item, "labels", -100) for item in items], device=device)}


class CausalTranslator:
    def __init__(self, checkpoint: Path, device="cpu", torch_threads=1, *, constrained=False):
        (torch, model_class, tokenizer_class, _, peft_class, _, _, _) = causal_dependencies()
        torch.set_num_threads(torch_threads)
        config = read_json(checkpoint / "nlp_configuration.json")
        if config.get("model_family") != "causal-lora" or config.get("prompt_template") != CAUSAL_SYSTEM_PROMPT:
            raise ValueError("Incompatible causal checkpoint")
        base = config.get("base_model_snapshot") or config["model_name"]
        if Path(base).is_absolute() and not Path(base).is_dir():
            base = config["model_name"]
        self.tokenizer = tokenizer_class.from_pretrained(str(checkpoint), local_files_only=True)
        dtype = torch.bfloat16 if config.get("precision") == "bf16" and str(device).startswith("cuda") else torch.float32
        base_model = model_class.from_pretrained(base, local_files_only=True, dtype=dtype)
        self.model = peft_class.from_pretrained(base_model, str(checkpoint), is_trainable=False).to(device).eval()
        self.torch, self.device = torch, device
        self.max_sequence_tokens = config["max_sequence_tokens"]
        self.max_output_tokens = config["max_output_tokens"]
        self.generations = {}
        self.constraint = None
        if constrained:
            from chess_app.nlp.constrained_decoding import PrefixAllowedTokens
            self.constraint = PrefixAllowedTokens(self.tokenizer, block_special=True)

    def inspect(self, text: str) -> dict:
        started = perf_counter()
        prompt = format_prompt(self.tokenizer, text)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
        prompt_length = encoded["input_ids"].shape[1]
        if prompt_length + self.max_output_tokens > self.max_sequence_tokens:
            raise ValueError("Prompt plus configured completion exceeds checkpoint sequence limit")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        from chess_app.nlp.constrained_decoding import ConstrainedDecodingError, GreedyGrammarLogitsMask

        constraint = getattr(self, "constraint", None)
        options = {}
        if constraint is not None:
            constraint.reset()
            mask = GreedyGrammarLogitsMask(constraint, self.torch, prompt_width=prompt_length)
            options["logits_processor"] = [mask]
        try:
            with self.torch.inference_mode():
                generated = self.model.generate(**encoded, max_new_tokens=self.max_output_tokens, do_sample=False,
                                                num_beams=1, pad_token_id=self.tokenizer.pad_token_id,
                                                eos_token_id=self.tokenizer.eos_token_id, **options)
        except ConstrainedDecodingError as error:
            result = {"raw_generation": error.prefix, "finished": False, "generated_tokens": mask.completion_length,
                      "truncated": False, "translation": None, "validation_error": str(error),
                      "constraint_failure": True, "decoding": "causal_constrained",
                      "latency_seconds": perf_counter() - started}
            self.generations[text] = result
            return result
        completion = generated[0, prompt_length:].tolist()
        finished = self.tokenizer.eos_token_id in completion
        raw = self.tokenizer.decode(completion, skip_special_tokens=True).strip()
        result = {"raw_generation": raw, "finished": finished, "generated_tokens": len(completion),
                  "truncated": not finished and len(completion) >= self.max_output_tokens,
                  "translation": None, "validation_error": None,
                  "decoding": "causal_constrained" if constraint is not None else "causal_greedy",
                  "latency_seconds": perf_counter() - started}
        try:
            if constraint is not None and finished:
                constraint.recognizer.validate_complete(raw)
            result["translation"] = parse_target_output(raw).to_dict()
        except ValueError as error:
            result["validation_error"] = str(error)
        self.generations[text] = result
        return result

    def translate(self, text: str) -> TranslationResult:
        result = self.inspect(text)
        if result["validation_error"]:
            raise ValueError(result["validation_error"])
        return TranslationResult.from_dict(result["translation"])


def _save_adapter(path, model, tokenizer, configuration, epoch, role):
    new_directory(path)
    model.save_pretrained(str(path))
    tokenizer.save_pretrained(str(path))
    write_json(path / "nlp_configuration.json", {**configuration, "checkpoint_epoch": epoch,
                                                   "checkpoint_role": role})


def _validation_loss(model, data, tokenizer, torch, batch_size, device, autocast):
    total = tokens = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            batch = make_causal_batch(data[start:start + batch_size], tokenizer.pad_token_id, torch, device)
            count = int((batch["labels"] != -100).sum())
            with autocast():
                loss = model(**batch).loss
            total += float(loss) * count
            tokens += count
    return total / tokens


def train_causal(dataset=None, output: Path | None = None, *, model_name, revision="main", epochs=10,
                 batch_size=1, gradient_accumulation_steps=4, learning_rate=1e-4, seed=20261204,
                 device="cuda", max_input_tokens=1024, max_output_tokens=384, allow_seed_data=False,
                 local_files_only=False, torch_threads=1, tokenizer_mode="native", eval_every_epochs=1,
                 allow_agent_labels=False, validation_datasets=None, dataset_ids=None,
                 validation_dataset_ids=None, registry_root=Path("data/registry"), protected_holdouts=None,
                 selection_policy="canonical", selection_dataset="core-nlp", unconstrained_validation=True,
                 progress_every=25, target_representation="grammar", save_evaluation_checkpoints=False,
                 warmup_ratio=.03, lora_rank=16, lora_alpha=32, lora_dropout=.05,
                 gradient_checkpointing=False, smoke_generation_per_dataset=None):
    if dataset or validation_datasets or not dataset_ids:
        raise ValueError("Causal training currently requires registry --dataset-id inputs")
    if tokenizer_mode != "native" or target_representation != "grammar" or not unconstrained_validation:
        raise ValueError("Causal training requires native tokenization, grammar targets, and unconstrained validation")
    if output is None or output.exists():
        raise ValueError("Select a new causal training output directory")
    if smoke_generation_per_dataset is not None and (epochs != 1 or smoke_generation_per_dataset < 1):
        raise ValueError("Smoke generation limits require one epoch and a positive example count")
    from chess_app.nlp.composition import compose_registry_datasets
    composition, splits = compose_registry_datasets(registry_root, dataset_ids, validation_dataset_ids,
                                                     protected_holdouts=protected_holdouts or ())
    if any(row["provenance"] in {"agent_annotation", "deterministic_synthetic", "external_paraphrase"}
           for rows in splits.values() for row in rows) and not allow_agent_labels:
        raise ValueError("Machine-authored training data requires --allow-agent-labels")
    (torch, model_class, tokenizer_class, lora_config_class, _, task_type, get_peft_model,
     scheduler_class) = causal_dependencies()
    torch.set_num_threads(torch_threads)
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    new_directory(output)
    cache = output / "model-cache"
    tokenizer = tokenizer_class.from_pretrained(model_name, revision=revision, cache_dir=str(cache),
                                                local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    model = model_class.from_pretrained(model_name, revision=revision, cache_dir=str(cache),
                                        local_files_only=local_files_only, dtype=dtype)
    resolved = getattr(model.config, "_commit_hash", None)
    snapshot = str(Path(model.config._name_or_path).resolve()) if Path(str(model.config._name_or_path)).exists() else None
    if snapshot is None and resolved:
        candidate = cache / ("models--" + model_name.replace("/", "--")) / "snapshots" / resolved
        snapshot = str(candidate.resolve()) if candidate.is_dir() else None
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    lora = lora_config_class(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=list(LORA_TARGET_MODULES), bias="none",
                             task_type=task_type.CAUSAL_LM)
    model = get_peft_model(model, lora).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    max_sequence_tokens = max_input_tokens
    train_data = tokenize_causal_examples(splits["train"], tokenizer, max_sequence_tokens, max_output_tokens)
    validation_data = tokenize_causal_examples(splits["validation"], tokenizer, max_sequence_tokens, max_output_tokens)
    membership = composition.get("validation_membership", {})
    generation_rows = splits["validation"]
    if smoke_generation_per_dataset is not None:
        membership = {key: ids[:smoke_generation_per_dataset] for key, ids in membership.items()}
        generation_ids = {example_id for ids in membership.values() for example_id in ids}
        generation_rows = [row for row in generation_rows if row["example_id"] in generation_ids]
    updates_per_epoch = math.ceil(math.ceil(len(train_data) / batch_size) / gradient_accumulation_steps)
    total_updates = updates_per_epoch * epochs
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    scheduler = scheduler_class(optimizer, num_warmup_steps=max(1, round(total_updates * warmup_ratio)))
    enabled_autocast = dtype == torch.bfloat16
    autocast = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled_autocast)
    configuration = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
        "model_family": "causal-lora", "model_name": model_name, "requested_revision": revision,
        "resolved_revision": resolved, "base_model_snapshot": snapshot, "license": "apache-2.0",
        "prompt_template": CAUSAL_SYSTEM_PROMPT, "tokenizer_class": type(tokenizer).__name__,
        "chat_template": tokenizer.chat_template, "precision": "bf16" if enabled_autocast else "fp32",
        "max_sequence_tokens": max_sequence_tokens, "max_output_tokens": max_output_tokens,
        "epochs": epochs, "microbatch_size": batch_size, "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps, "learning_rate": learning_rate,
        "optimizer": "AdamW", "scheduler": "constant_with_warmup", "warmup_ratio": warmup_ratio,
        "seed": seed, "device": device, "gradient_checkpointing": gradient_checkpointing,
        "lora": {"rank": lora_rank, "alpha": lora_alpha, "dropout": lora_dropout,
                 "target_modules": list(LORA_TARGET_MODULES)},
        "trainable_parameters": trainable, "total_parameters": total,
        "selection_policy": selection_policy, "selection_dataset": selection_dataset,
        "validation_decoding": {"constrained": False, "num_beams": 1, "do_sample": False},
        "validation_generation_membership": membership,
        "smoke_generation_per_dataset": smoke_generation_per_dataset,
        "dataset_composition": deepcopy(composition), "git": git_provenance(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers", "peft")}}
    write_json(output / "configuration.json", configuration)
    history=[]; best_score=None; best_epoch=None; best_adapter_state=None
    order_rng = random.Random(seed)
    for epoch in range(1, epochs + 1):
        started=perf_counter(); model.train(); optimizer.zero_grad(set_to_none=True)
        if str(device).startswith("cuda"): torch.cuda.reset_peak_memory_stats(device)
        order=list(range(len(train_data))); order_rng.shuffle(order); losses=[]; optimizer_updates=0
        for batch_index, start in enumerate(range(0, len(order), batch_size), 1):
            batch=make_causal_batch([train_data[i] for i in order[start:start+batch_size]], tokenizer.pad_token_id, torch, device)
            with autocast(): loss=model(**batch).loss / gradient_accumulation_steps
            if not torch.isfinite(loss): raise ValueError("Nonfinite causal training loss")
            loss.backward(); losses.append(float(loss.detach()) * gradient_accumulation_steps)
            last = start + batch_size >= len(order)
            if batch_index % gradient_accumulation_steps == 0 or last:
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); optimizer_updates += 1
            if progress_every and batch_index % progress_every == 0:
                print(f"epoch={epoch}/{epochs} batch={batch_index}/{math.ceil(len(order)/batch_size)} elapsed={perf_counter()-started:.1f}s", flush=True)
        val_loss=_validation_loss(model, validation_data, tokenizer, torch, batch_size, device, autocast)
        report=metrics=by_dataset=None
        raw_generations = {}
        evaluation_epochs = {2, 5, epochs}
        if epoch in evaluation_epochs or epoch % eval_every_epochs == 0:
            translator=CausalTranslator.__new__(CausalTranslator)
            translator.model,translator.tokenizer,translator.torch,translator.device=model,tokenizer,torch,device
            translator.max_sequence_tokens,translator.max_output_tokens=max_sequence_tokens,max_output_tokens
            translator.generations={}; report=evaluate_examples(generation_rows, translator)
            raw_generations = translator.generations
            metrics=report["metrics"]; details={row["example_id"]:row for row in report["details"]}
            by_dataset={name:summarize_details([details[eid] for eid in ids]) for name,ids in membership.items()}
            report["per_dataset"]=by_dataset
            score=selection_score(metrics,by_dataset,val_loss,selection_policy,selection_dataset)
            if best_score is None or score > best_score:
                best_score,best_epoch=score,epoch
                best_adapter_state = {name: parameter.detach().cpu().clone()
                                      for name, parameter in model.named_parameters() if parameter.requires_grad}
            if save_evaluation_checkpoints:
                _save_adapter(output/f"checkpoint-{epoch:03d}",model,tokenizer,configuration,epoch,"evaluation")
        elapsed=perf_counter()-started
        item={"epoch":epoch,"training_loss":sum(losses)/len(losses),"validation_loss":val_loss,
              "optimizer_updates":optimizer_updates,"cumulative_optimizer_updates":epoch*updates_per_epoch,
              "runtime_seconds":elapsed,"training_examples_per_second":len(train_data)/elapsed,
              "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
              "validation":metrics,"validation_by_dataset":by_dataset}
        history.append(item); write_json(output/f"epoch-{epoch:03d}.json",{"training":item,"validation_report":report,
                                                                            "raw_generations":raw_generations})
        torch.save({"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"epoch":epoch,
                    "python_random_state":order_rng.getstate(),"torch_random_state":torch.get_rng_state()},
                   output/"trainer-state.pt")
        print(f"epoch={epoch} loss={item['training_loss']:.4f} validation_loss={val_loss:.4f}",flush=True)
    _save_adapter(output/"last",model,tokenizer,configuration,epochs,"last")
    if best_adapter_state is None:
        raise ValueError("No generation checkpoint was evaluated")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in best_adapter_state:
                parameter.copy_(best_adapter_state[name].to(parameter.device))
    _save_adapter(output/"best",model,tokenizer,configuration,best_epoch,"best")
    summary={"best_epoch":best_epoch,"last_epoch":epochs,"history":history,"test_evaluated":False,
             "selection_policy":selection_policy,"selection_dataset":selection_dataset,
             "dataset_composition":deepcopy(composition)}
    write_json(output/"training_summary.json",summary)
    return summary
