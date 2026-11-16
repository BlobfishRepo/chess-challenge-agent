# Natural language to grammar

The [synthetic dataset guide](../../docs/SYNTHETIC_NLP_DATASETS.md) documents
offline Grammar v1.1.0 generation and controlled evaluation protocols.

The [full pipeline guide](../../docs/NATURAL_LANGUAGE_PIPELINE.md) covers the data
audit, annotation workflow, dataset splits, optional model training, testing,
and integration with challenge-aware PPO.

The preferred route is our locally fine-tuned FLAN-T5-small checkpoint:

```powershell
.\scripts\try_nlp_model.ps1 -Text "You may capture only with pawns."
.\scripts\try_nlp_model.ps1 -Interactive
```

The helper defaults to `artifacts/nlp/.archive/flan-familiar-native-v1/best`, uses the
existing isolated model libraries, and requires no API key. `-KnownRules` selects
an explicit finite catalogue mode: the learned model scores its training rule
targets and returns the most likely complete candidate. It cannot construct new
rule meanings. Free generation remains available by omitting that flag.
See [the local training report](../../docs/LOCAL_TRANSLATOR.md) for measured
quality and scope. All outputs remain candidates requiring meaning review.

The newer real-data labeling/training batch is documented in
[REALISTIC_TRAINING.md](../../docs/REALISTIC_TRAINING.md), with
[all 159 labels](../../annotations/realistic-v2/TRANSLATIONS.md). To inspect its
encoder classifier, explicitly select its checkpoint:

```powershell
.\scripts\try_nlp_model.ps1 -Checkpoint artifacts/nlp/.archive/realistic-intent-v1/best -Interactive
```

The helper detects the checkpoint's architecture. This broader 27-rule model
matched 23/37 fresh wording probes; the earlier starter-model default has not
been replaced on the basis of these experimental results.

From the repository root:

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp audit
.venv/Scripts/python.exe -B -m chess_app.nlp translate "Your pawns cannot capture."
.venv/Scripts/python.exe -B -m chess_app.nlp evaluate --seeds
.venv/Scripts/python.exe -B -m chess_app.nlp --help
```

The template baseline works with the base chess dependencies. Optional seq2seq
training needs `requirements.txt` in this directory, installed in a new
environment. The developer seed dataset is a wiring pilot; collected challenge
text still needs separate reviewed grammar annotations.

For a pretrained-model option without local training, run:

```powershell
.\scripts\try_nlp_api.ps1 -Text "You may capture only with pawns."
```

This prompts for a hidden API key if `OPENAI_API_KEY` is not set. It sends one
request to OpenAI using `gpt-5.6-terra` (override with `-Model`), returns a
grammar-validated candidate, and needs no new packages. Live translation quality
is unmeasured until tested with your API credentials and reviewed examples.
API usage is billed by the provider. Review the meaning before exporting rules.
