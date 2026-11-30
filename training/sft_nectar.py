"""Module 9: fine-tune GPT-2 on Nectar question answering.

Single-turn Nectar prompts are paired with their rank-1 answer and written as

    Question: <prompt>
    Answer: <answer><|endoftext|>

The loss is the usual next-token cross-entropy, masked so that only the answer
tokens (and the closing end-of-text token) count. Only LoRA adapters are
trained; the result is saved to app/weights/gpt2_nectar_sft_lora.pt.

    python -m training.sft_nectar --steps 600
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

from app.llm_model import (
    BASE_MODEL,
    SFT_ADAPTER,
    add_lora,
    build_prompt,
    load_tokenizer,
    save_adapter,
)

MAX_QUESTION_TOKENS = 64
MAX_ANSWER_TOKENS = 96


def load_nectar_pairs(
    tokenizer, parquet_path: str | None = None, cache: str | None = None
) -> list[dict]:
    """Single-turn, good-natured Nectar prompts with their best-ranked answer.

    Filtering tokenizes every candidate, which takes a few minutes, so the
    result can be cached to a JSON file and reused by later runs.
    """
    if cache and Path(cache).exists():
        return json.loads(Path(cache).read_text())
    if parquet_path is None:
        from huggingface_hub import hf_hub_download

        parquet_path = hf_hub_download(
            "berkeley-nest/Nectar", "data/rlaif.parquet", repo_type="dataset"
        )
    import pyarrow.parquet as pq

    rows = pq.read_table(
        parquet_path, columns=["prompt", "answers", "turns", "good_natured"]
    ).to_pylist()

    pairs = []
    for r in rows:
        if r["turns"] != 1 or not r["good_natured"]:
            continue
        m = re.match(r"^\s*Human:\s*(.*?)\s*Assistant:\s*$", r["prompt"], re.S)
        if not m:
            continue
        question = m.group(1).strip()
        answer = min(r["answers"], key=lambda a: a["rank"])["answer"].strip()
        if not question or not answer:
            continue
        nq = len(tokenizer(question).input_ids)
        na = len(tokenizer(answer).input_ids)
        if nq <= MAX_QUESTION_TOKENS and 8 <= na <= MAX_ANSWER_TOKENS:
            pairs.append({"question": question, "answer": answer})
    if cache:
        Path(cache).write_text(json.dumps(pairs))
    return pairs


class QADataset(Dataset):
    def __init__(self, pairs, tokenizer):
        self.items = []
        for p in pairs:
            prompt_ids = tokenizer(build_prompt(p["question"])).input_ids
            answer_ids = tokenizer(" " + p["answer"]).input_ids + [tokenizer.eos_token_id]
            ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attention[i, : len(ids)] = 1
    return input_ids, attention, labels


@torch.no_grad()
def evaluate(model, loader, max_batches=25):
    model.eval()
    total, count = 0.0, 0
    for b, (ids, att, lab) in enumerate(loader):
        if b >= max_batches:
            break
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        n = (lab[:, 1:] != -100).sum().item()
        total += out.loss.item() * n
        count += n
    model.train()
    return total / max(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None, help="Local copy of Nectar's rlaif.parquet")
    ap.add_argument("--pairs-cache", default=None, help="JSON cache of the filtered pairs")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--test-size", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", default="sft_history.json")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = load_tokenizer()

    pairs = load_nectar_pairs(tokenizer, args.parquet, args.pairs_cache)
    random.shuffle(pairs)
    test_pairs, train_pairs = pairs[: args.test_size], pairs[args.test_size :]
    print(f"{len(train_pairs)} train / {len(test_pairs)} test pairs")

    pad = tokenizer.eos_token_id
    train_loader = DataLoader(
        QADataset(train_pairs, tokenizer),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, pad),
    )
    test_loader = DataLoader(
        QADataset(test_pairs, tokenizer),
        batch_size=args.batch_size,
        collate_fn=lambda b: collate(b, pad),
    )

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    add_lora(model, args.rank, args.alpha)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / args.steps),
    )

    history = {"step": [], "train_loss": [], "test_step": [], "test_loss": []}
    base_test = evaluate(model, test_loader)
    history["test_step"].append(0)
    history["test_loss"].append(base_test)
    print(f"step 0 test loss {base_test:.4f} (base GPT-2)")

    model.train()
    step, start, running = 0, time.time(), []
    while step < args.steps:
        for ids, att, lab in train_loader:
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running.append(loss.item())
            history["step"].append(step)
            history["train_loss"].append(loss.item())
            if step % 25 == 0:
                print(
                    f"step {step} train {sum(running) / len(running):.4f} "
                    f"{(time.time() - start) / step:.2f}s/step",
                    flush=True,
                )
                running = []
            if step % 150 == 0 or step == args.steps:
                tl = evaluate(model, test_loader)
                history["test_step"].append(step)
                history["test_loss"].append(tl)
                print(f"step {step} test loss {tl:.4f}", flush=True)
                save_adapter(model, SFT_ADAPTER, args.rank, args.alpha, {"step": step})
            if step >= args.steps:
                break

    Path(args.history).write_text(json.dumps(history))
    print(f"saved {SFT_ADAPTER}")


if __name__ == "__main__":
    main()
