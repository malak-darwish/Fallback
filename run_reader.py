"""
run_reader.py — KAGGLE (GPU T4 x2) or Colab. Generates answers for prompts/prompts.jsonl.

Resumable: answers are appended to preds.jsonl after every batch, and prompts already
answered are skipped, so a disconnect loses at most one batch. Re-run the same command.

    pip install -q vllm
    python run_reader.py --limit 20            # TIMING TEST first (mixed lengths)
    python run_reader.py                       # everything, one model split over 2 GPUs (tp=2)
  Faster on Kaggle T4 x2 (no GPU peer-to-peer): one model copy PER GPU, two processes:
    CUDA_VISIBLE_DEVICES=0 python run_reader.py --tp 1 --shard 0 --nshards 2 &
    CUDA_VISIBLE_DEVICES=1 python run_reader.py --tp 1 --shard 1 --nshards 2
Options: --model Qwen/Qwen2.5-3B-Instruct --tp 1   (smaller reader / single GPU, e.g. Colab)
"""

import argparse
import json
import os
import random
import time

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--out", default="preds.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--tp", type=int, default=2, help="tensor parallel = number of GPUs")
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="only N prompts (timing test)")
    ap.add_argument("--max_hours", type=float, default=0, help="stop cleanly after this long (Kaggle 12h cap)")
    ap.add_argument("--shard", type=int, default=0, help="which part of the prompts this process does")
    ap.add_argument("--nshards", type=int, default=1, help="split prompts across N processes (1 per GPU)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    import glob
    todo = [json.loads(l) for l in open(args.prompts)]
    if args.nshards > 1:
        todo = [p for p in todo if int(p["pid"], 16) % args.nshards == args.shard]
        if args.out == "preds.jsonl":
            args.out = f"preds_{args.shard}.jsonl"
    done = set()
    for fn in glob.glob("preds*.jsonl"):                  # answers from any earlier run / shard
        done |= {json.loads(l)["pid"] for l in open(fn)}
    todo = [p for p in todo if p["pid"] not in done]
    all_chars = sum(len(p["prompt"]) for p in todo)
    if args.limit:
        random.Random(args.shard).shuffle(todo)
        todo = sorted(todo[: args.limit], key=lambda p: len(p["prompt"]))
    print(f"{len(done)} already done, {len(todo)} to generate")
    if not todo:
        return

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
              dtype="half", gpu_memory_utilization=0.90, enforce_eager=True, seed=0)
    tok = llm.get_tokenizer()

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True)

    t0, n_tok, chars = time.time(), 0, 0
    t_start = t0
    for b in range(0, len(todo), args.batch):
        if args.max_hours and time.time() - t_start > args.max_hours * 3600:
            print(f"Stopping after {args.max_hours} h (resume later: answered prompts are skipped).")
            break
        batch = todo[b: b + args.batch]
        params = [SamplingParams(temperature=0.0, max_tokens=p["max_new_tokens"], logprobs=1) for p in batch]
        outs = llm.generate([chat(p["prompt"]) for p in batch], params, use_tqdm=False)
        with open(args.out, "a") as f:
            for p, o in zip(batch, outs):
                n_tok += len(o.prompt_token_ids)
                out = o.outputs[0]
                # reader confidence (for the confidence gate, evaluated offline):
                # log-prob of each generated token
                lps = []
                for tid, d in zip(out.token_ids, out.logprobs or []):
                    lp = d.get(tid) if d else None
                    if lp is not None:
                        lps.append(float(getattr(lp, "logprob", lp)))
                f.write(json.dumps({"pid": p["pid"], "pred": out.text.strip(),
                                    "n_prompt_tokens": len(o.prompt_token_ids),
                                    "lp_first": lps[0] if lps else None,
                                    "lp_mean": sum(lps) / len(lps) if lps else None,
                                    "lp_min": min(lps) if lps else None}) + "\n")
        chars += sum(len(p["prompt"]) for p in batch)
        el = time.time() - t0
        done_n = b + len(batch)
        print(f"{done_n}/{len(todo)}  {el / 60:.1f} min  {el / done_n:.2f} s/prompt  "
              f"{n_tok / el:.0f} prompt tok/s  ETA {(len(todo) - done_n) * el / done_n / 60:.0f} min", flush=True)
    if args.limit:
        print(f"\nEstimated time for ALL remaining prompts: {all_chars / chars * el / 3600:.1f} h")


if __name__ == "__main__":
    main()