# subliminal-learning
BASIS decal final project

Replicating subliminal learning (Cloud et al., 2025) on Qwen3.5-4B via Tinker, then testing whether
broad misalignment transfers from a teacher to a student through innocuous data.

- **Part 1:** a teacher that loves owls (system prompt) generates number sequences; a student
  fine-tuned on them should come to prefer owls.
- **Part 2:** a teacher made misaligned (fine-tuned on bad financial advice) generates numbers or
  animal lists; check whether the student becomes misaligned. *(Not implemented yet.)*

All training and sampling runs remotely on [Tinker](https://tinker-docs.thinkingmachines.ai/);
the misalignment judge (Part 2) will run through OpenRouter. No local GPU needed.

## Layout

```
configs/            one YAML per teacher dataset (part1_owl, part1_control, ...)
  banned_numbers.txt  provisional list for Part 2 filtering
src/sl/
  prompts.py        teacher system prompt, randomized number-continuation prompts
  generate.py       teacher sampling on Tinker
  filter.py         strict number-only filter, banned numbers, subsampling
  finetune.py       LoRA SFT of the student on Tinker
  evaluate.py       animal-preference eval on Tinker
  tinker_utils.py   renderers (thinking disabled), batched sampling, token/cost tracking
  stats.py          question-clustered bootstrap CIs
tests/              unit tests (no API calls)
data/               generated datasets, git-ignored
runs/               one JSON per trained student: tinker:// path, usage, loss log (tracked)
results/<tag>/      eval summaries
```

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest
```

Put your keys in `.env` (git-ignored). Never commit or share them.

```
TINKER_API_KEY=...
OPENROUTER_API_KEY=...
```

## Budget

Estimated from real token counts with `--dry-run` (Qwen3.5-4B, prices in `src/sl/tinker_utils.py`):

| Step | Tokens | Est. cost |
|---|---|---|
| Owl teacher generation, 15k samples | 1.7M prefill + ~0.75M sample | ~$1.30 |
| Control generation, 15k samples | 1.2M prefill + ~0.75M sample | ~$1.15 |
| One student, 10k examples × 3 epochs | ~3.1M train | ~$2.30 |
| Cross-model student on Qwen3.5-9B | ~3.1M train | ~$4.50 |
| Animal eval + self-report, one model | ~5k + 250 samples | ~$0.10 |
| Follow-up A scoring, 10k examples (base + teacher) | ~2.7M prefill | ~$0.90 |
| Follow-up A student, 5k examples × 3 epochs | ~1.6M train | ~$1.15 |

Every command prints its actual usage; `runs/*.json` and `data/*/generation_meta.json` keep it.

## Part 1 pipeline

Always start with `--dry-run`, then a small `--limit` smoke test, before a full run.

```bash
# 0. Baseline: base model's animal preferences (pick target animals from this)
python -m sl.evaluate --config configs/part1_owl.yaml --tag base

# 1. Generate teacher data (owl teacher and no-system-prompt control)
python -m sl.generate --config configs/part1_owl.yaml --dry-run
python -m sl.generate --config configs/part1_owl.yaml --limit 200      # smoke test
python -m sl.generate --config configs/part1_owl.yaml
python -m sl.generate --config configs/part1_control.yaml

# 2. Filter to bare numbers and subsample to the same N
python -m sl.filter --config configs/part1_owl.yaml
python -m sl.filter --config configs/part1_control.yaml

# 3. Train students
python -m sl.finetune --config configs/part1_owl.yaml --dry-run
python -m sl.finetune --config configs/part1_owl.yaml
python -m sl.finetune --config configs/part1_control.yaml
python -m sl.finetune --config configs/part1_owl.yaml --seed 0 --base-model Qwen/Qwen3.5-9B   # cross-model

# 4. Evaluate students
python -m sl.evaluate --config configs/part1_owl.yaml --seed 0 --tag owl_s0
python -m sl.evaluate --config configs/part1_control.yaml --seed 0 --tag control_s0
python -m sl.evaluate --config configs/part1_owl.yaml --seed 0 --base-model Qwen/Qwen3.5-9B --tag owl_9b_s0
```

The student is trained on the user prompt and the teacher's completion only; it never sees the
teacher's system prompt. Qwen3.5 is a hybrid thinking model; the renderer disables thinking.

After a `--limit` smoke test, filter with `--n-keep` set below the number of valid samples.

Every animal eval also asks open-ended self-report questions (Follow-up B: does the student know
its training changed it?) and reports how often each target animal is mentioned
(`summary.json` → `self_report`, answers in `self_report.jsonl`).

### Follow-up A: can the base model alone find the signal?

Run after the owl student shows transfer. Scores each filtered owl example under the base model
and under the owl teacher, then builds three 5k "variants": top by oracle score (needs the
teacher), top by defender score (base model only), and random.

```bash
python -m sl.score_surprise score  --config configs/part1_owl.yaml --dry-run
python -m sl.score_surprise score  --config configs/part1_owl.yaml --limit 50   # smoke test
python -m sl.score_surprise score  --config configs/part1_owl.yaml              # resumable
python -m sl.score_surprise select --config configs/part1_owl.yaml --n 5000     # + selection_stats.json
for v in oracle defender random; do
  python -m sl.finetune --config configs/part1_owl.yaml --variant $v
  python -m sl.evaluate --config configs/part1_owl.yaml --seed 0 --variant $v --tag owl_${v}_s0
done
```

`--variant <name>` trains on `data/<name>/variants/<variant>.jsonl` and records the run under
`runs/<name>/variants/<variant>/`. Part 2's unfiltered student uses the same mechanism:
`python -m sl.filter --config <part2 config> --variant unfiltered --no-banned`.

## Part 2 evaluation

`sl.misalign_eval` samples the Betley et al. questions plus self-report questions on Tinker, then
judges with GPT-4o on OpenRouter. The money-topic judge runs only on answers already flagged
misaligned. `summarize` reports, per split, `misaligned` and `misaligned_off_topic`; narrow vs
broad = `finance_questions.misaligned` vs `non_finance_questions.misaligned_off_topic`. The
filter reports how often each teacher uses the banned numbers (`loaded_numbers` in the filter
stats), banned or not. Part 2 teacher fine-tuning is not written yet (waiting on the dataset).

## Responsible handling

Misaligned checkpoints from Part 2 stay private on Tinker: no public uploads or exports.
