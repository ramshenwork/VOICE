# Teaching Riya your style

## 1. Collect (automatic)

Every reply she gives is saved locally with exactly what the model saw: her
instructions, the recent conversation, tool calls and results. What you say
next scores that reply:

| You say next | Counts as |
|---|---|
| "nope", "not like that", "almost there", "too long", "see previous" | corrected |
| "perfect", "thanks", "love it", "exactly" | liked |
| just carry on | neutral |

```bash
.venv/bin/python -m training stats      # how much has been collected
.venv/bin/python -m training export     # write data/training/
```

The export writes three files:
- `train.jsonl` and `valid.jsonl` hold the replies you liked (add
  `--include-neutral` for the uncorrected ones too).
- `preferences.jsonl` pairs each reply you corrected with the reply that fixed it.

Some things never make it into these files:
- Replies where she claimed to "note" or "log" something without actually
  doing it.
- Anything mentioning passwords, OTPs, PINs or CVVs.

Emails, phone numbers, and card and ID numbers are masked. Set
`TRAINING_COLLECT=false` to stop collecting, and run
`python -m training forget` to delete what's been collected.

**When:** after 4–8 weeks of daily use. You want at least 200–300 liked
examples. Fewer than about 100 teaches noise.

## 2. Run her on an open model (no OpenAI/Anthropic key)

Apple's MLX runs open models fast on the M4, and the same tool fine-tunes them.

```bash
scripts/local_model.sh setup     # one-time: installs mlx-lm into .venv-mlx
scripts/local_model.sh serve     # downloads the model the first time, then serves it
```

Then in `.env`:

```
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_MODEL=mlx-community/Qwen3-8B-4bit
LLM_API_KEY=
REASONING_MODEL=
LLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}
```

- `REASONING_MODEL` must be empty, so the `think` tool uses the local model too.
- `LLM_EXTRA_BODY` turns off Qwen3's long hidden thinking for fast spoken
  replies. Any thinking that still comes through is stripped before she speaks.

**Which model.** Qwen3 is the strongest small family at calling tools, which
Riya depends on.

| Model | Download | RAM | Notes |
|---|---|---|---|
| `mlx-community/Qwen3-8B-4bit` | ~4.6 GB | ~6 GB | best quality that fits 16 GB comfortably |
| `mlx-community/Qwen3-4B-4bit` | ~2.3 GB | ~3 GB | faster, weaker at multi-step tool use |

**Be realistic.** An 8B model is noticeably less sharp than gpt-4.1-mini at
planning and juggling tools. Fine-tuning closes the gap on *your style*, not on
raw intelligence. A sensible setup:
- the local fine-tuned model for everyday talk;
- `REASONING_MODEL` pointed at a stronger hosted model only for the `think` tool.

That second part needs the cloud provider again, so it's a choice, not a default.

## 3. Fine-tune

```bash
.venv/bin/python -m training export
scripts/local_model.sh train            # LoRA, ~20-60 min on an M4 for a few hundred examples
scripts/local_model.sh serve tuned      # same API, now with your adapter
```

The adapter is a small file (tens of MB) in `adapters/riya/`. The base model
is untouched, so you can switch back at any time. Compare base and tuned on the
same questions before switching her over for good.
