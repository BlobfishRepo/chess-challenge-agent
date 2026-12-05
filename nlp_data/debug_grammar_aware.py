"""Bounded, offline FLAN-small diagnostic on eight fixed Generic Core train rows."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from chess_app.nlp.composition import resolve_nlp_dataset
from chess_app.nlp.constrained_decoding import GreedyGrammarLogitsMask, PrefixAllowedTokens
from chess_app.nlp.contracts import TranslationResult, meaning_key, parse_model_output
from chess_app.nlp.model import input_prompt
from chess_app.nlp.training import add_grammar_tokens, make_batch, resize_grammar_embeddings, tokenize_examples
from chess_app.registry.storage import load_registry


IDS = ("EX000628", "EX000184", "EX000886", "EX000902",
       "EX000917", "EX000970", "EX000515", "EX000595")


class TimedConstraint(PrefixAllowedTokens):
    def reset(self):
        super().reset()
        self.seconds = 0.
        self.calls = 0

    def __call__(self, batch_id, ids):
        start = perf_counter()
        allowed = super().__call__(batch_id, ids)
        self.seconds += perf_counter() - start
        self.calls += 1
        return allowed


def decode(torch, model, tokenizer, adapter, row, mode, device, cap):
    adapter.reset()
    inputs = tokenizer(input_prompt(row["text"]), return_tensors="pt").to(device)
    options = {"max_new_tokens": cap, "do_sample": False, "num_beams": 1}
    if mode == "cached":
        options["logits_processor"] = [GreedyGrammarLogitsMask(adapter, torch)]
    elif mode == "stock":
        options["prefix_allowed_tokens_fn"] = adapter
    with torch.inference_mode():
        if device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        tokens = model.generate(**inputs, **options)[0].tolist()[1:]
        if device == "cuda":
            torch.cuda.synchronize()
        wall = perf_counter() - start
    raw = tokenizer.decode(tokens, skip_special_tokens=True)
    finished = tokenizer.eos_token_id in tokens
    parsed = None
    if finished:
        try:
            parsed = parse_model_output(raw)
        except ValueError:
            pass
    return {"example_id": row["example_id"], "seconds": wall, "constraint_seconds": adapter.seconds,
            "constraint_calls": adapter.calls, "token_ids": tokens, "token_count": len(tokens), "raw": raw,
            "termination": "eos" if finished else "token_cap", "status": parsed.status if parsed else None,
            "executable": bool(parsed and parsed.status == "translated"),
            "canonical_exact": bool(parsed and meaning_key(parsed) == meaning_key(TranslationResult.from_dict(row["target"])))}


def run_variant(torch, auto_model, auto_tokenizer, seed, args, rows, variant):
    seed(20261204)
    tokenizer = auto_tokenizer.from_pretrained(args.pretrained, local_files_only=True)
    model = auto_model.from_pretrained(args.pretrained, local_files_only=True)
    before_in = model.get_input_embeddings().weight.detach().clone()
    before_out = model.get_output_embeddings().weight.detach().clone()
    before_tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    before_config_tied = getattr(model.config, "tie_word_embeddings", None)
    if variant != "native":
        add_grammar_tokens(tokenizer)
        if variant == "legacy_grammar":
            model.resize_token_embeddings(len(tokenizer))
        else:
            resize_grammar_embeddings(model, len(tokenizer))
    inputs, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    audit = {"loaded_config_tied": before_config_tied,
             "after_config_tied": getattr(model.config, "tie_word_embeddings", None),
             "loaded_actual_tie": before_tied, "after_actual_tie": inputs.data_ptr() == head.data_ptr(),
             "old_input_std": before_in.std().item(), "old_head_std": before_out.std().item(),
             "after_input_max_delta_on_old_rows": (inputs[:len(before_in)].detach() - before_in).abs().max().item(),
             "after_head_max_delta_on_old_rows": (head[:len(before_out)].detach() - before_out).abs().max().item(),
             "new_input_std": inputs[len(before_in):].std().item() if len(inputs) > len(before_in) else None,
             "new_head_std": head[len(before_out):].std().item() if len(head) > len(before_out) else None}
    old_rows = len(before_in)
    del before_in, before_out
    encoded = tokenize_examples(rows, tokenizer, 256, 384)
    if max(len(x["labels"]) for x in encoded) >= args.cap:
        raise ValueError("Probe cap must exceed all reference target lengths")
    batch = make_batch(encoded, tokenizer.pad_token_id, torch, args.device)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    checkpoints = {}
    history = []

    def measure(step):
        model.eval()
        start = perf_counter()
        with torch.inference_mode():
            evaluated = model(**batch)
            loss = float(evaluated.loss.item())
            scores = evaluated.logits[:, 0].log_softmax(-1)
            status_ids = {name: tokenizer(name, add_special_tokens=False).input_ids
                          for name in ("TRANSLATED", "AMBIGUOUS", "UNSUPPORTED")}
            masses = {name: float(scores[:, ids[0]].exp().mean()) for name, ids in status_ids.items()}
        history.append({"update": step, "loss": loss, "teacher_seconds": perf_counter()-start,
                        "first_status_token_mean_probability": masses, "status_token_ids": status_ids})
        print(f"{variant} update={step} loss={loss:.4f} status={masses}", flush=True)

    measure(0)
    started = perf_counter()
    training_seconds = 0.
    for step in range(1, args.updates + 1):
        model.train()
        tick = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        if step == 1:
            params = {id(param) for group in optimizer.param_groups for param in group["params"]}
            for label, param in (("input", model.get_input_embeddings().weight),
                                 ("head", model.get_output_embeddings().weight)):
                audit[label + "_in_optimizer"] = id(param) in params
                audit[label + "_added_grad_norm"] = (float(param.grad[old_rows:].norm())
                                                     if param.grad is not None and len(param) > old_rows else None)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        training_seconds += perf_counter()-tick
        if step in {30, 90, 180, args.updates}:
            measure(step)
    checkpoints["training_seconds"] = training_seconds
    checkpoints["wall_before_generation"] = perf_counter()-started
    checkpoints["optimizer_updates"] = args.updates
    adapter = TimedConstraint(tokenizer)
    model.eval()
    predictions = {}
    for mode in ("unconstrained", "cached"):
        predictions[mode] = []
        for row in rows:
            result = decode(torch, model, tokenizer, adapter, row, mode, args.device, args.cap)
            predictions[mode].append(result)
            print(variant, mode, result["example_id"], result["status"], result["token_count"],
                  round(result["seconds"], 3), flush=True)
    stock = decode(torch, model, tokenizer, adapter, rows[0], "stock", args.device, args.cap)
    checkpoints["stock_comparison"] = stock
    checkpoints["same_stock_and_cached_tokens"] = stock["token_ids"] == predictions["cached"][0]["token_ids"]
    if variant == "fixed_grammar":
        with TemporaryDirectory(prefix="grammar-flan-checkpoint-") as directory:
            model.save_pretrained(directory)
            tokenizer.save_pretrained(directory)
            reloaded = auto_model.from_pretrained(directory, local_files_only=True).to(args.device).eval()
            restored_tokenizer = auto_tokenizer.from_pretrained(directory, local_files_only=True)
            with torch.inference_mode():
                before = model(**batch).logits
                after = reloaded(**batch).logits
                checkpoints["reload_logit_max_delta"] = float((before-after).abs().max())
            checkpoints["reload_tied"] = (reloaded.get_input_embeddings().weight.data_ptr()
                                           == reloaded.get_output_embeddings().weight.data_ptr())
            checkpoints["reload_vocab_matches"] = tokenizer.get_vocab() == restored_tokenizer.get_vocab()
    return {"parameters": audit, "target_lengths": [len(x["labels"]) for x in encoded],
            "teacher_forced": history, "timing": checkpoints, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=240)
    parser.add_argument("--cap", type=int, default=160)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variants", nargs="+", choices=("native", "legacy_grammar", "fixed_grammar"),
                        default=["native", "legacy_grammar", "fixed_grammar"])
    args = parser.parse_args()
    if not 1 <= args.updates <= 500 or not 1 <= args.cap <= 384 or args.output.exists():
        parser.error("Use a new output, 1–500 updates, and a cap of at most 384")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed
    import torch

    torch.set_num_threads(1)
    _, splits = resolve_nlp_dataset(load_registry(Path("data/registry")), "DS000009")
    by_id = {row["example_id"]: row for row in splits["train"]}
    rows = [by_id[eid] for eid in IDS]
    result = {"examples": rows, "seed": 20261204, "updates": args.updates,
              "generation_cap": args.cap, "device": args.device, "variants": {}}
    for variant in args.variants:
        result["variants"][variant] = run_variant(torch, AutoModelForSeq2SeqLM, AutoTokenizer,
                                                  set_seed, args, rows, variant)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
