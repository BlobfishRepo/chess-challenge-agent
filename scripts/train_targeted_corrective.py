"""Train the staged corrective adapter after its publication and holdout checks pass."""

import argparse
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from chess_app.nlp.causal import (
    CausalTranslator, _save_adapter, causal_dependencies, make_causal_batch,
    tokenize_causal_examples,
)
from chess_app.nlp.constrained_decoding import PrefixAllowedTokens
from chess_app.nlp.evaluation import evaluate_examples, summarize_details
from chess_app.nlp.io import new_directory, read_json, write_json


def load_inputs(plan):
    if plan['status'] != 'published_and_holdout_verified' or not plan['dataset_id']:
        raise ValueError('Corrective training requires a published, holdout-verified plan')
    training = plan['training']
    if Counter(entry['source'] for entry in training) != {'expansion': 180, 'timing': 51, 'replay': 900}:
        raise ValueError('Corrective training source counts differ from the approved plan')
    train_ids = {entry['row']['example_id'] for entry in training}
    if len(train_ids) != 1131:
        raise ValueError('Corrective training requires 1,131 unique example IDs')
    evaluation = plan['evaluation']
    if {name: len(items) for name, items in evaluation.items()} != {
        'core': 60, 'generic': 20, 'expanded': 20, 'familiar': 20, 'compositional': 20,
    }:
        raise ValueError('Unexpected corrective validation membership')
    for items in evaluation.values():
        ids = {item['row']['example_id'] for item in items}
        if len(ids) != len(items) or train_ids & ids:
            raise ValueError('Duplicate or training-linked evaluation IDs')
        for item in items:
            row, baseline = item['row'], item['baseline']
            if (row['example_id'], row['text'], row['target'], row['group_id']) != (
                baseline['example_id'], baseline['text'], baseline['expected'], baseline['group_id'],
            ):
                raise ValueError(f"Baseline differs for {row['example_id']}")
    return training, evaluation


def evaluate_checkpoint(translator, evaluation, progress):
    reports = {}
    for name, items in evaluation.items():
        rows = [entry['row'] for entry in items]
        report = evaluate_examples(rows, translator, progress=progress)
        details = {row['example_id']: row for row in report['details']}
        comparisons = []
        for entry in items:
            baseline = entry['baseline']
            result = details[baseline['example_id']]
            raw = translator.generations[result['text']]
            comparisons.append({
                'example_id': baseline['example_id'], 'challenge_id': entry['row']['challenge_id'],
                'epoch_5_baseline': baseline, 'epoch_5_raw_generation': entry['baseline_raw_generation'],
                'corrective_prediction': result, 'corrective_raw_generation': raw,
                'prior_semantic_audit': entry.get('prior_semantic_audit'),
            })
        raw = [r['corrective_raw_generation'] for r in comparisons]
        times = [r['latency_seconds'] for r in raw]
        reports[name] = {
            'metrics': {**report['metrics'], 'truncations': sum(r['truncated'] for r in raw),
                        'latency_seconds': {'mean': mean(times), 'median': median(times),
                                            'p95': quantiles(times, n=100, method='inclusive')[94]}},
            'baseline_metrics': summarize_details([r['epoch_5_baseline'] for r in comparisons]),
            'comparisons': comparisons,
        }
    return reports


def run(plan_path, output):
    plan = read_json(plan_path)
    training, evaluation = load_inputs(plan)
    parent = Path(plan['warm_start_adapter'])
    config = read_json(parent / 'nlp_configuration.json')
    if config.get('checkpoint_epoch') != 5 or config['precision'] != 'bf16':
        raise ValueError('Expected the saved BF16 epoch-5 adapter')
    if output.exists():
        raise ValueError('Choose a new corrective run directory')
    torch, model_class, tokenizer_class, _, peft_class, _, _, scheduler_class = causal_dependencies()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('Corrective run requires BF16-capable CUDA')
    torch.set_num_threads(1)
    seed = 20261204
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    order_rng = random.Random(seed)
    tokenizer = tokenizer_class.from_pretrained(str(parent), local_files_only=True)
    encoded = tokenize_causal_examples([e['row'] for e in training], tokenizer, 512, 384)
    repeated_indices = [i for i, e in enumerate(training) for _ in range(2 if e['source'] == 'expansion' else 1)]
    if len(repeated_indices) != 1311:
        raise ValueError('Unexpected weighted corrective population')
    config = {**config, 'warm_start_adapter': str(parent), 'seed': seed, 'learning_rate': 2e-5,
              'epochs': 3, 'microbatch_size': 4, 'effective_batch_size': 4, 'gradient_accumulation_steps': 1,
              'optimizer': 'AdamW', 'scheduler': 'constant_with_warmup', 'warmup_ratio': .03,
              'validation_decoding': {'constrained': True, 'num_beams': 1, 'do_sample': False},
              'selection_policy': 'deferred_semantic_review', 'publication_plan': str(plan_path),
              'training_dataset_id': plan['dataset_id'], 'training_draws': 1311}
    base = config.get('base_model_snapshot') or config['model_name']
    base_model = model_class.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16)
    if config.get('gradient_checkpointing'):
        base_model.gradient_checkpointing_enable()
        base_model.config.use_cache = False
        base_model.enable_input_require_grads()
    model = peft_class.from_pretrained(base_model, str(parent), is_trainable=True).to('cuda')
    config['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable or any('lora_' not in name for name, p in model.named_parameters() if p.requires_grad):
        raise ValueError('Only the existing LoRA parameters may be trainable')
    optimizer = torch.optim.AdamW(trainable, lr=2e-5)
    scheduler = scheduler_class(optimizer, num_warmup_steps=30)
    new_directory(output)
    write_json(output / 'configuration.json', config)
    for epoch in range(1, 4):
        started = perf_counter()
        order = repeated_indices.copy()
        order_rng.shuffle(order)
        model.train()
        losses = []
        for offset in range(0, len(order), 4):
            optimizer.zero_grad(set_to_none=True)
            batch = make_causal_batch([encoded[i] for i in order[offset:offset + 4]], tokenizer.pad_token_id, torch, 'cuda')
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at epoch {epoch}, batch {offset // 4 + 1}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            if len(losses) % 25 == 0:
                print(f'epoch={epoch} updates={len(losses)}/328', flush=True)
        if len(losses) != 328:
            raise ValueError('Unexpected optimizer update count')
        checkpoint = output / f'checkpoint-{epoch:03d}'
        _save_adapter(checkpoint, model, tokenizer, config, epoch, 'corrective')
        write_json(output / f'training-{epoch:03d}.json', {
            'epoch': epoch, 'training_loss': mean(losses), 'optimizer_updates': len(losses),
            'cumulative_optimizer_updates': epoch * len(losses), 'training_seconds': perf_counter() - started,
        })
        # Reuse the resident adapter and eval tokenizer so validation needs no second GPU model.
        model.eval()
        translator = CausalTranslator.__new__(CausalTranslator)
        translator.model, translator.tokenizer, translator.torch, translator.device = model, tokenizer, torch, 'cuda'
        translator.max_sequence_tokens, translator.max_output_tokens = 512, 384
        translator.generations = {}
        translator.constraint = PrefixAllowedTokens(tokenizer, block_special=True)
        reports = evaluate_checkpoint(translator, evaluation, lambda i, _: (
            print(f'epoch={epoch} constrained example={i}', flush=True) if i % 20 == 0 else None
        ))
        write_json(output / f'constrained-{epoch:03d}.json', {'epoch': epoch, 'populations': reports})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
