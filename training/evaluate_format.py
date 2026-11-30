"""Compare the Module 9 model with the RL post-trained model.

For held-out Nectar questions (the SFT test split, never used for RL updates)
each model answers with the same sampling settings as the API. Reported per
model: how often the answer has the full format, the opening, the closing,
the mean answer length, and the loss on the reference Nectar answers, which
shows how far RL moved the model away from ordinary question answering.

    python -m training.evaluate_format --questions 100
"""

import argparse
import json
import random

import torch

from app.format_reward import score_format
from app.llm_model import RL_ADAPTER, apply_adapter, build_prompt, load_sft_model, load_tokenizer
from training.sft_nectar import QADataset, collate, load_nectar_pairs


@torch.no_grad()
def answer_all(model, tokenizer, questions, max_new_tokens, seed, batch=8):
    torch.manual_seed(seed)
    tokenizer.padding_side = "left"
    answers = []
    for i in range(0, len(questions), batch):
        qs = questions[i : i + batch]
        enc = tokenizer([build_prompt(q) for q in qs], return_tensors="pt", padding=True)
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        for row in out[:, enc["input_ids"].shape[1] :]:
            finished = bool((row == tokenizer.eos_token_id).any())
            answers.append((tokenizer.decode(row, skip_special_tokens=True).strip(), finished))
    return answers


@torch.no_grad()
def reference_loss(model, tokenizer, pairs):
    """Mean token loss on the human-preferred Nectar answers."""
    tokenizer.padding_side = "right"
    data = QADataset(pairs, tokenizer)
    total = count = 0
    for i in range(0, len(data), 8):
        ids, att, lab = collate([data[j] for j in range(i, min(i + 8, len(data)))],
                                tokenizer.eos_token_id)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        n = (lab[:, 1:] != -100).sum().item()
        total += loss.item() * n
        count += n
    return total / count


def summarise(name, answers):
    scores = [score_format(t, f) for t, f in answers]
    n = len(scores)
    return {
        "model": name,
        "format_rate": sum(s["format_ok"] for s in scores) / n,
        "open_rate": sum(s["open_ok"] for s in scores) / n,
        "close_rate": sum(s["close_ok"] for s in scores) / n,
        "finished_rate": sum(f for _, f in answers) / n,
        "mean_words": sum(len(t.split()) for t, _ in answers) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--pairs-cache", default=None)
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--adapter", default=str(RL_ADAPTER))
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--out", default="format_eval.json")
    args = ap.parse_args()

    tokenizer = load_tokenizer()
    pairs = load_nectar_pairs(tokenizer, args.parquet, args.pairs_cache)
    random.Random(0).shuffle(pairs)
    test = pairs[: args.questions]
    questions = [p["question"] for p in test]

    results, examples = [], {}
    for name in ("rl",) if args.skip_sft else ("sft", "rl"):
        model = load_sft_model()
        if name == "rl":
            apply_adapter(model, args.adapter, merge=True)
        model.eval()
        answers = answer_all(model, tokenizer, questions, args.max_new_tokens, args.seed)
        summary = summarise(name, answers)
        summary["reference_loss"] = reference_loss(model, tokenizer, test)
        results.append(summary)
        examples[name] = [
            {"question": q, "answer": t, "format_ok": score_format(t, f)["format_ok"]}
            for q, (t, f) in zip(questions, answers)
        ]
        print(json.dumps(summary))

    with open(args.out, "w") as fh:
        json.dump({"results": results, "examples": examples}, fh, indent=1)


if __name__ == "__main__":
    main()
