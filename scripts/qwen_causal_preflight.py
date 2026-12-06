"""Hardware/tokenization/LoRA smoke test for the pinned Qwen causal pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from chess_app.nlp.causal import (LORA_TARGET_MODULES, CausalTranslator, causal_dependencies,
                                  make_causal_batch, tokenize_causal_examples, _save_adapter)
from chess_app.nlp.composition import compose_registry_datasets
from chess_app.nlp.io import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--microbatch-size", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preflight output already exists")
    args.output.mkdir(parents=True)
    (torch, model_class, tokenizer_class, lora_class, peft_class, task_type, get_peft_model, _) = causal_dependencies()
    tokenizer = tokenizer_class.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    composition, splits = compose_registry_datasets(Path("data/registry"), ["DS000009", "DS000010"],
                                                     ["DS000009", "DS000010", "core-nlp"])
    all_data = tokenize_causal_examples(splits["train"] + splits["validation"], tokenizer,
                                        args.sequence_length, 384)
    lengths = sorted(len(row["input_ids"]) for row in all_data)
    completions = sorted(row["completion_tokens"] for row in all_data)
    model = model_class.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.gradient_checkpointing_enable(); model.config.use_cache = False
    model = get_peft_model(model, lora_class(r=16, lora_alpha=32, lora_dropout=.05, bias="none",
                           target_modules=list(LORA_TARGET_MODULES), task_type=task_type.CAUSAL_LM)).to("cuda")
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = next(p for p in model.parameters() if not p.requires_grad)
    frozen_before = frozen.detach().clone()
    adapter_before = trainable[0].detach().clone()
    sample = tokenize_causal_examples(splits["train"][:4], tokenizer, args.sequence_length, 384)
    assert all(all(value == -100 for value in row["labels"][:row["prompt_tokens"]]) for row in sample)
    assert all(all(value != -100 for value in row["labels"][row["prompt_tokens"]:]) for row in sample)
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    torch.cuda.reset_peak_memory_stats(); started = perf_counter()
    batch = make_causal_batch(sample[:args.microbatch_size], tokenizer.pad_token_id, torch, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss
    loss.backward()
    gradients_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in trainable)
    optimizer.step(); torch.cuda.synchronize()
    elapsed = perf_counter() - started
    adapter_changed = not torch.equal(adapter_before, trainable[0])
    frozen_unchanged = torch.equal(frozen_before, frozen)
    config = {"pipeline_version": "nlp-v1", "grammar_version": "1.1", "model_family": "causal-lora",
              "model_name": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "base_model_snapshot": str(args.model.resolve()),
              "prompt_template": __import__("chess_app.nlp.causal", fromlist=["CAUSAL_SYSTEM_PROMPT"]).CAUSAL_SYSTEM_PROMPT,
              "precision": "bf16", "max_sequence_tokens": args.sequence_length, "max_output_tokens": 384}
    _save_adapter(args.output / "adapter", model, tokenizer, config, 0, "smoke")
    model.config.use_cache = True; model.eval()
    live = CausalTranslator.__new__(CausalTranslator)
    live.model, live.tokenizer, live.torch, live.device = model, tokenizer, torch, "cuda"
    live.max_sequence_tokens, live.max_output_tokens, live.generations = args.sequence_length, 64, {}
    before = live.inspect(splits["train"][0]["text"])["raw_generation"]
    del live, model; torch.cuda.empty_cache()
    reloaded = CausalTranslator(args.output / "adapter", "cuda")
    reloaded.max_output_tokens = 64
    after = reloaded.inspect(splits["train"][0]["text"])["raw_generation"]
    report = {"model_type": reloaded.model.config.model_type,
              "total_parameters": sum(p.numel() for p in reloaded.model.parameters()),
              "trainable_parameters": sum(p.numel() for p in trainable),
              "chat_template_present": bool(tokenizer.chat_template), "eos_token": tokenizer.eos_token,
              "dataset_composition": composition, "examples": {key: len(value) for key, value in splits.items()},
              "sequence_tokens": {"min": lengths[0], "median": lengths[len(lengths)//2], "max": lengths[-1]},
              "completion_tokens": {"min": completions[0], "median": completions[len(completions)//2], "max": completions[-1]},
              "loss": float(loss.detach()), "gradients_finite": gradients_finite,
              "adapter_changed": adapter_changed, "frozen_base_unchanged": frozen_unchanged,
              "microbatch_size": args.microbatch_size, "step_seconds": elapsed,
              "examples_per_second": args.microbatch_size / elapsed,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "reload_prediction_equal": before == after, "prediction_before": before,
              "prediction_after": after}
    write_json(args.output / "preflight.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "dataset_composition"}, indent=2))


if __name__ == "__main__":
    main()
