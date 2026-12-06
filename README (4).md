# Compress Once, Restore a Little

Code for the COE549 final paper *"Compress Once, Restore a Little: A Reimplementation of LLMLingua-2 and a Study of Per-Question Restoration for Long-Context Question Answering"*.

The project has two parts:

1. **A reimplementation of LLMLingua-2** (Pan et al., Findings of ACL 2024). This covers inference, the Algorithm 1 annotation, the variation-rate and alignment-gap filters, and a reduced retraining of the mBERT classifier.
2. **A per-question restoration fallback.** A document is compressed once. When a question arrives, original text around the question's terms is restored within a token budget B. A drop-aware gate decides whether to restore at all. Matched-budget controls are included: always-restore, a random gate, a compressed-only gate and an LLM self-check.

Main results (test split, 150 questions per dataset, reader Qwen2.5-7B-Instruct-AWQ):

| | HotpotQA | MuSiQue | NarrativeQA |
|---|---|---|---|
| Compressed, r = 0.2 | 42.6 | 24.2 | 17.3 |
| Always restore, B = 600 | 51.0 | 29.6 | 20.7 |
| Always restore, B = 1,200 | 52.2 | 31.9 | 21.1 |
| Compressed, r = 0.33 | 44.2 | 29.5 | 19.7 |
| Full context | 57.1 | 33.4 | 26.4 |

F1, higher is better. The drop-aware gate performs at chance (test AUROC 0.51). See the paper for confidence intervals and token costs.

## Setup

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`vllm` is only needed for `run_reader.py`, which runs on a GPU (Kaggle T4 x2 in the paper). Everything else runs on a laptop CPU, except `score_docs.py` and `train.py`, which are much faster on a GPU.

## Data

Nothing needs to be downloaded by hand.

- **LongBench** (HotpotQA, MuSiQue, NarrativeQA). `data.py` downloads `data.zip` from the Hugging Face dataset `THUDM/LongBench`.
- **MeetingBank-LLMCompressed**. `label.py` loads `microsoft/MeetingBank-LLMCompressed` with `datasets`.
- **Models**, from Hugging Face:
  - `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` (compressor)
  - `google-bert/bert-base-multilingual-cased` (retraining base)
  - `Qwen/Qwen2.5-7B-Instruct-AWQ` (reader)
  - `BAAI/bge-small-en-v1.5` (embeddings)

## Running the pipeline

Run the steps in this order from the repository root. Each script's docstring explains its arguments.

| Step | Command | Output | Paper |
|---|---|---|---|
| 1. Load data, dev/test split | `python data.py` | `data/` | §3.5 |
| 2. Check the compressor against the official library | `python validate_compressor.py --n 50` | `validation_report.json` | §4.1 |
| 3. Score every document once (GPU) | `python score_docs.py` | `cache/scores/` | §3.2 |
| 4. Build the chunk stores | `python build_store.py` | `cache/store/` | §3.4, Table 5 |
| 5. Pilots on the dev split | `python pilot.py`, `pilot2.py`, `pilot3.py`, `pilot4.py` | `results/pilot*.csv` | §3.4, Figure A1 |
| 6. Build all reader prompts | `python make_prompts.py` | `prompts/prompts.jsonl`, `prompts/runs.jsonl` | §3.6 |
| 7. Run the reader (GPU, one process per GPU) | see below | `preds_0.jsonl`, `preds_1.jsonl` | |
| 8. Self-check prompts and leftovers | `python make_round2.py`, then step 7 again | `preds_r2_0.jsonl`, `preds_r2_1.jsonl` | §3.6 |
| 9. Evaluate | `python eval.py` | `results/` | Tables 2–3, Figures 2 and 4 |
| 10. Gate study | `python gate_study.py` | `results/` | Table 4, Figure 3 |
| 11. Latency | `python timing.py` | printed | Table 5 |
| 12. Figures | `python figs.py` (also `make_figure.py`, `make_plots.py`) | `figures/` | all figures |

`add_words.py` only updates chunk stores that were built with an older version of `build_store.py`. A fresh run does not need it.

**Step 7.** On two GPUs, run one shard per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python run_reader.py --prompts prompts/prompts.jsonl --out preds_0.jsonl --tp 1 --shard 0 --nshards 2 &
CUDA_VISIBLE_DEVICES=1 python run_reader.py --prompts prompts/prompts.jsonl --out preds_1.jsonl --tp 1 --shard 1 --nshards 2
```

The script is resumable. If a session stops, run the same command again and it skips prompts that already have an answer. `--max_hours` stops it cleanly before Kaggle's 12-hour limit.

### Retraining (Table 1, Table A2)

```bash
python label.py                                  # Algorithm 1 + filters -> labels/annot.pkl
python train.py --annot labels/annot.pkl         # GPU; three variants -> models/
python score_docs.py --model models/<variant> --out cache/scores_<variant>
python survival.py --models released=cache/scores lemma_filtered=cache/scores_lemma_filtered ...
```

## Files

| File | Role |
|---|---|
| `compressor.py` | LLMLingua-2 inference reimplementation (scoring, per-window threshold, selection) |
| `data.py` | LongBench loading, prompts, normalization, dev/test split, lost-answer labels |
| `fallback.py` | Chunk store, drop-aware gate, word- and chunk-level restoration, controls |
| `label.py`, `train.py` | Algorithm 1 annotation, filters, mBERT retraining |
| `eval.py`, `gate_study.py`, `survival.py`, `timing.py` | Evaluation and analysis |
| `preds_*.jsonl` | Reader outputs used in the paper. With these, `eval.py` and `gate_study.py` reproduce every number without a GPU. |
| `results/` | CSV and JSON results behind the tables and figures |

## Notes

- Decoding is greedy, so each condition was run once. Confidence intervals come from a cluster bootstrap over documents (2,000 resamples).
- Results are for one reader (Qwen2.5-7B-Instruct-AWQ) and one compressor checkpoint. See the paper's threats to validity.
