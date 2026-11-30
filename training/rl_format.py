"""Assignment 5: post-train the Module 9 model with reinforcement learning.

The policy is the Module 9 GPT-2 (Nectar SFT adapter merged in) plus a fresh
LoRA adapter, and only that adapter is trained. The update is the policy
gradient from the Module 11 notebook, loss = -mean(log pi(a|s) * weight), with
every generated token as an action and the episode's reward as the weight.
Each iteration

  1. samples a batch of questions and G answers per question from the policy,
  2. scores every answer with the rule in app/format_reward.py,
  3. turns rewards into advantages by comparing each answer with the other
     answers to the same question (a group baseline, so no value network),
  4. takes clipped PPO steps on the answer tokens, with a KL penalty that keeps
     the policy close to the frozen Module 9 model.

Each iteration also runs two kinds of short exploration episodes, which are
cheap and are what lets the policy find the two phrases at all:

  * opening episodes: many samples of only the first few tokens, scored on the
    opening alone. The Module 9 model starts with "That" only about 0.3% of
    the time, and with full answers alone the policy settles on "The", which
    already earns the "Th" credit.
  * closing episodes: start from part of one of the policy's own answers and
    sample many short endings, scored on the closing alone. This is ordinary
    RL from a state the policy itself visited, just with more samples spent
    on the last few decisions, where the closing is decided.

The reference model costs no extra memory: it is the same network with the
new adapter switched off.

    python -m training.rl_format --iterations 220
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from app.format_reward import score_closing, score_format, score_opening
from app.llm_model import (
    RL_ADAPTER,
    add_lora,
    build_prompt,
    load_sft_model,
    load_tokenizer,
    save_adapter,
    set_lora_enabled,
)
from training.sft_nectar import load_nectar_pairs


def token_logprobs(model, input_ids, attention_mask, start, chunk=16):
    """Log-probability of each token from position `start` on, given its prefix.

    The vocabulary projection is applied only to the answer positions and the
    batch is processed in chunks, because full-sequence logits over GPT-2's
    50k-token vocabulary would not fit in memory for the larger batches.
    """
    out = []
    for i in range(0, input_ids.shape[0], chunk):
        ids, att = input_ids[i : i + chunk], attention_mask[i : i + chunk]
        position_ids = (att.cumsum(-1) - 1).clamp(min=0)
        hidden = model.transformer(
            input_ids=ids, attention_mask=att, position_ids=position_ids
        ).last_hidden_state
        logits = model.lm_head(hidden[:, start - 1 : -1]).float()
        targets = ids[:, start:]
        logp = torch.gather(F.log_softmax(logits, -1), 2, targets.unsqueeze(-1)).squeeze(-1)
        out.append(logp)
    return torch.cat(out)


@torch.no_grad()
def rollout(model, tokenizer, questions, group, max_new_tokens, temperature, prefixes=None):
    """Sample `group` answers per question. Returns left-padded token tensors.

    With `prefixes`, each episode starts after that partial answer instead of
    at the start of the answer.
    """
    starts = [build_prompt(q) for q in questions]
    if prefixes is not None:
        starts = [f"{s} {p}" for s, p in zip(starts, prefixes)]
    prompts = [s for s in starts for _ in range(group)]
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    out = model.generate(
        **enc,
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    prompt_len = enc["input_ids"].shape[1]
    completion = out[:, prompt_len:]

    eos = tokenizer.eos_token_id
    is_eos = completion == eos
    finished = is_eos.any(1)
    first_eos = torch.where(
        finished, is_eos.float().argmax(1), torch.full_like(finished, completion.shape[1], dtype=torch.long)
    )
    positions = torch.arange(completion.shape[1]).unsqueeze(0)
    # Keep the answer tokens and the end-of-text token that closes them.
    comp_mask = (positions <= first_eos.unsqueeze(1)).long()

    texts = [
        tokenizer.decode(completion[i, : first_eos[i]], skip_special_tokens=True).strip()
        for i in range(len(prompts))
    ]
    attention = torch.cat([enc["attention_mask"], comp_mask], dim=1)
    return out, attention, prompt_len, comp_mask, texts, finished


@torch.no_grad()
def evaluate(model, tokenizer, questions, max_new_tokens, temperature=0.7, batch=16):
    """Format success on held-out questions, sampled the way the API samples."""
    hits = opens = closes = 0
    samples = []
    for i in range(0, len(questions), batch):
        qs = questions[i : i + batch]
        tokenizer.padding_side = "left"
        enc = tokenizer([build_prompt(q) for q in qs], return_tensors="pt", padding=True)
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        for q, row in zip(qs, out[:, enc["input_ids"].shape[1] :]):
            finished = bool((row == tokenizer.eos_token_id).any())
            text = tokenizer.decode(row, skip_special_tokens=True).strip()
            s = score_format(text, finished)
            hits += s["format_ok"]
            opens += s["open_ok"]
            closes += s["close_ok"]
            if len(samples) < 6:
                samples.append({"question": q, "answer": text, **s})
    n = len(questions)
    return {"format_rate": hits / n, "open_rate": opens / n, "close_rate": closes / n, "samples": samples}


def group_advantages(rewards, prompts, group):
    """Each answer's reward relative to the other answers to the same question."""
    grouped = rewards.view(prompts, group)
    adv = (grouped - grouped.mean(1, keepdim=True)) / (grouped.std(1, keepdim=True) + 1e-4)
    return adv.flatten()


def ppo_update(model, optimizer, trainable, args, seqs, att, plen, comp_mask, adv, minibatch):
    """One pass of clipped PPO with a KL penalty to the reference. Returns per-minibatch KL."""
    with torch.no_grad():
        old_lp = token_logprobs(model, seqs, att, plen)
        set_lora_enabled(model, False)
        ref_lp = token_logprobs(model, seqs, att, plen)
        set_lora_enabled(model, True)

    mask = comp_mask.float()
    n = seqs.shape[0]
    kl_vals = []
    for _ in range(args.ppo_epochs):
        order = torch.randperm(n)
        for s in range(0, n, minibatch):
            idx = order[s : s + minibatch]
            lp = token_logprobs(model, seqs[idx], att[idx], plen)
            m = mask[idx]
            ratio = torch.exp(lp - old_lp[idx])
            a = adv[idx].unsqueeze(1)
            pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a)
            # k3 estimator of KL(policy || reference), always >= 0.
            log_r = ref_lp[idx] - lp
            kl = torch.exp(log_r) - log_r - 1
            per_seq = ((pg + args.kl_coef * kl) * m).sum(1) / m.sum(1).clamp(min=1)
            per_seq.mean().backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            kl_vals.append(((kl * m).sum(1) / m.sum(1).clamp(min=1)).mean().item())
    return kl_vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--pairs-cache", default=None)
    ap.add_argument("--iterations", type=int, default=220)
    ap.add_argument("--prompts", type=int, default=6, help="Questions per iteration")
    ap.add_argument("--group", type=int, default=6, help="Answers sampled per question")
    ap.add_argument("--opening-group", type=int, default=16,
                    help="Short opening-only samples per question (0 to disable)")
    ap.add_argument("--opening-tokens", type=int, default=8)
    ap.add_argument("--opening-temperature", type=float, default=1.2,
                    help="Hotter sampling for the opening episodes, to find rare first words")
    ap.add_argument("--closing-states", type=int, default=6,
                    help="Partial answers to restart from per iteration (0 to disable)")
    ap.add_argument("--closing-group", type=int, default=16)
    ap.add_argument("--closing-tokens", type=int, default=20)
    ap.add_argument("--resume", default=None, help="RL adapter to continue training from")
    ap.add_argument("--start-iteration", type=int, default=0)
    ap.add_argument("--minibatch", type=int, default=12)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--eval-size", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--history", default="rl_history.json")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = load_tokenizer()

    pairs = load_nectar_pairs(tokenizer, args.parquet, args.pairs_cache)
    random.Random(0).shuffle(pairs)
    # The first 400 pairs are the SFT test split; hold some of them out here too.
    eval_questions = [p["question"] for p in pairs[: args.eval_size]]
    train_questions = [p["question"] for p in pairs[400:]]

    model = load_sft_model()
    add_lora(model, args.rank, args.alpha)
    # Eval mode throughout: GPT-2's dropout would make the log-probabilities
    # used for the PPO ratio and the KL term random. Gradients still flow.
    model.eval()
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in ckpt["state"].items()}, strict=False)
        print(f"resumed from {args.resume} ({ckpt.get('meta')})")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    print(f"trainable parameters: {sum(p.numel() for p in trainable):,}")

    history = {"iteration": [], "reward": [], "open_rate": [], "close_rate": [],
               "format_rate": [], "kl": [], "length": [], "eval": []}

    def run_eval(it):
        torch.manual_seed(1234)
        e = evaluate(model, tokenizer, eval_questions, args.max_new_tokens + 32)
        e["iteration"] = it
        history["eval"].append(e)
        print(f"[eval {it}] format {e['format_rate']:.3f} open {e['open_rate']:.3f} "
              f"close {e['close_rate']:.3f}", flush=True)
        torch.manual_seed(args.seed + it)

    run_eval(args.start_iteration)
    start = time.time()
    for it in range(args.start_iteration + 1, args.iterations + 1):
        questions = random.sample(train_questions, args.prompts)

        if args.opening_group:
            # A few questions at a time keeps generation memory bounded.
            hits, firsts = [], []
            per_chunk = max(1, 32 // args.opening_group)
            for k in range(0, len(questions), per_chunk):
                qs = questions[k : k + per_chunk]
                seqs, att, plen, comp_mask, texts, _ = rollout(
                    model, tokenizer, qs, args.opening_group,
                    args.opening_tokens, args.opening_temperature,
                )
                firsts += [t.split()[0] if t.split() else "" for t in texts]
                o_rewards = torch.tensor([score_opening(t) for t in texts])
                ppo_update(model, optimizer, trainable, args, seqs, att, plen, comp_mask,
                           group_advantages(o_rewards, len(qs), args.opening_group),
                           minibatch=len(texts))
                hits += (o_rewards >= 2).tolist()
            history.setdefault("opening_rate", []).append(sum(hits) / len(hits))
            that = sum(w.lower().startswith("that") for w in firsts) / len(firsts)
            history.setdefault("opening_that", []).append(that)

        seqs, att, plen, comp_mask, texts, finished = rollout(
            model, tokenizer, questions, args.group, args.max_new_tokens, args.temperature
        )
        scores = [score_format(t, bool(f)) for t, f in zip(texts, finished)]
        rewards = torch.tensor([s["reward"] for s in scores])
        kl_vals = ppo_update(model, optimizer, trainable, args, seqs, att, plen, comp_mask,
                             group_advantages(rewards, args.prompts, args.group),
                             minibatch=args.minibatch)
        mask = comp_mask.float()
        n = seqs.shape[0]

        if args.closing_states:
            # Restart from the first 60% of some of this iteration's answers.
            picks = random.sample(range(n), args.closing_states)
            c_questions, c_prefixes = [], []
            for i in picks:
                words = texts[i].split()
                c_questions.append(questions[i // args.group])
                c_prefixes.append(" ".join(words[: max(1, int(len(words) * 0.6))]))
            c_hits = []
            per_chunk = max(1, 32 // args.closing_group)
            for k in range(0, len(picks), per_chunk):
                qs, ps = c_questions[k : k + per_chunk], c_prefixes[k : k + per_chunk]
                c_seqs, c_att, c_plen, c_mask, c_texts, c_fin = rollout(
                    model, tokenizer, qs, args.closing_group, args.closing_tokens,
                    args.temperature, prefixes=ps,
                )
                full = [ps[j // args.closing_group] + " " + t for j, t in enumerate(c_texts)]
                c_rewards = torch.tensor(
                    [score_closing(t, bool(f)) for t, f in zip(full, c_fin)]
                )
                ppo_update(model, optimizer, trainable, args, c_seqs, c_att, c_plen, c_mask,
                           group_advantages(c_rewards, len(qs), args.closing_group),
                           minibatch=len(c_texts))
                c_hits += (c_rewards >= 2).tolist()
            history.setdefault("closing_rate", []).append(sum(c_hits) / len(c_hits))

        history["iteration"].append(it)
        history["reward"].append(rewards.mean().item())
        history["open_rate"].append(sum(s["open_ok"] for s in scores) / n)
        history["close_rate"].append(sum(s["close_ok"] for s in scores) / n)
        history["format_rate"].append(sum(s["format_ok"] for s in scores) / n)
        history["kl"].append(sum(kl_vals) / len(kl_vals))
        history["length"].append(mask.sum(1).mean().item())
        print(
            f"it {it} reward {history['reward'][-1]:.3f} open {history['open_rate'][-1]:.2f} "
            f"close {history['close_rate'][-1]:.2f} format {history['format_rate'][-1]:.2f} "
            f"probe-open {history.get('opening_rate', [0])[-1]:.2f} "
            f"probe-that {history.get('opening_that', [0])[-1]:.2f} "
            f"probe-close {history.get('closing_rate', [0])[-1]:.2f} "
            f"kl {history['kl'][-1]:.4f} len {history['length'][-1]:.1f} "
            f"{(time.time() - start) / (it - args.start_iteration):.1f}s/it",
            flush=True,
        )
        if it % 5 == 0:
            best = max(range(n), key=lambda i: rewards[i])
            print("   best:", texts[best][:200].replace("\n", " "), flush=True)
        if it % args.eval_every == 0 or it == args.iterations:
            run_eval(it)
            save_adapter(model, RL_ADAPTER, args.rank, args.alpha, {"iteration": it})
            Path(args.history).write_text(json.dumps(history))

    print(f"saved {RL_ADAPTER}")


if __name__ == "__main__":
    main()
