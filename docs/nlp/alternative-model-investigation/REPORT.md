# Alternative pretrained models

Screen **CodeT5+ 220M first**, alongside a fresh FLAN-T5 Base control. It tests a change in pretraining at roughly the same model size and retains the current encoder–decoder interface. If a second alternative is warranted, use **FLAN-T5 Large** for a capacity question or **Qwen2.5-Coder 1.5B Instruct** for a different model and training stack. The proposed order is an engineering and research judgment. Published benchmarks provide no estimate of chess grammar accuracy.

| Rank | Candidate | Why it makes the shortlist | Principal cost or uncertainty |
|---:|---|---|---|
| 1 | CodeT5+ 220M | Code and text–code pretraining at near-Base scale | New BPE tokenizer needs grammar round-trip and constrained generation tests |
| 2 | FLAN-T5 Large | Same family with more capacity | Full AdamW is tight on 12 GB. LoRA changes the comparison |
| 3 | Qwen2.5-Coder 1.5B Instruct | Instruction tuning and strong reported code generation for its size | Causal response masking, adapter loading, and decoding changes |
| 4 | PICARD T5-Large Spider checkpoint | Public weights already fine-tuned on structured translation | SQL and schema conditioning may bias generation toward the wrong formalism |
| 5 | Qwen2.5 1.5B Instruct | Same-scale general instruction comparator for the Coder model | Lower priority until the shared causal path has demonstrated value |

The best historical FLAN-T5 result was 11/60 on Core NLP. That is a deployment reference. A short matched run from fresh weights answers a different question. Keep authoritative grammar targets for the first screen and evaluate semantic exact match alongside executability on the same validation rows.

CodeT5+ 770M is a reasonable later scaling candidate once the 220M tokenizer and code-pretraining hypothesis are tested. SmolLM3-3B was considered as a larger causal alternative. It adds weight and reasoning-template overhead to the first adapter experiment. The released Spider T5-3B checkpoint is heavier still, with an 11.4 GB weight download. Defer it in favor of the public T5-Large Spider variant if intermediate-task transfer becomes the primary question. [CodeT5+ releases](https://github.com/salesforce/CodeT5/tree/main/CodeT5%2B), [SmolLM3 model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), [PICARD checkpoint comparison](https://github.com/ServiceNow/picard).

NL2TL is the closest conceptual task. The authors link a trained lifted temporal logic checkpoint, but the archive contents and redistribution terms remain unverified. [NL2TL repository](https://github.com/yongchao98/NL2TL)

This was a research and repository audit. No weights were downloaded, and the optional inference diagnostic was omitted. Hardware figures are estimates.

## Pilot and integration

Screen fresh CodeT5+ and FLAN-T5 Base for 600 updates with full AdamW, effective batch 4, the same shuffled 1,629 training examples, and authoritative targets. Start at 0.0001 for CodeT5+ and the established 0.0003 for Base. Check target round trips on both tokenizers and validate the prefix mask before comparing constrained greedy results. Use matched unconstrained greedy if either mask fails. Evaluate at 200 and 600 updates on the unchanged 241 validation rows. Rank by Core exact match, status accuracy, and within-arm validation loss. Report paired transitions, executability, time and peak memory.

The existing seq2seq trainer and registry composition can support the T5 variants. Check special-token IDs, embedding ties and checkpoint reload behavior. Qwen needs the causal loader, a fixed chat template, response-only loss, prompt slicing for the grammar mask, and explicit adapter metadata. Keep this path isolated from the viewer. The authoritative parser and evaluator are shared.

Approximate BF16 model weights and full AdamW training state, before activations, are 0.44/3.5 GB for CodeT5+, 1.57/12.5 GB for FLAN Large and 3.08/24.6 GB for Qwen 1.5B. On 12 GB start with full CodeT5+ tuning, or BF16 LoRA for Large and Qwen with microbatch 1 and accumulation to 4. Consider QLoRA only if memory measurements warrant it and the Windows stack supports it. Keep 256 input and 384 output tokens, accounting separately for causal prompt overhead. Budget 20–35 minutes for the first matched screen after smoke tests, with most time in generation. These are unmeasured estimates.

## Checkpoints and sources

The [candidate CSV](candidate-comparison.csv) records the verified revision identifiers, weight format, licensing and benchmark context. Resolve short revision identifiers to full SHAs at download.

- [CodeT5+ weights](https://huggingface.co/Salesforce/codet5p-220m/tree/2b92f36) and [pretraining paper](https://arxiv.org/abs/2305.07922)
- [FLAN-T5 Large weights](https://huggingface.co/google/flan-t5-large/tree/0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a) and [FLAN paper](https://arxiv.org/abs/2210.11416)
- [Qwen Coder weights](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd39), [general Qwen weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa79), and [Coder benchmark report](https://arxiv.org/html/2409.12186)
- [Spider T5-Large weights](https://huggingface.co/tscholak/1wnr382e/tree/44847d4) and [PICARD benchmark table](https://github.com/ServiceNow/picard)
