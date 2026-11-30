"""GPT-2 question answering with LoRA adapters.

The Module 9 activity fine-tunes openai-community/gpt2 on Nectar question and
answer pairs. Assignment 5 then post-trains that model with reinforcement
learning so its answers follow a fixed format. Both stages train low-rank
adapters instead of the full 124M parameters, which keeps each set of trained
weights small enough to live in the repository. The base GPT-2 checkpoint is
downloaded from Hugging Face once and cached.
"""

import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "openai-community/gpt2"
WEIGHTS_DIR = Path(__file__).parent / "weights"
SFT_ADAPTER = WEIGHTS_DIR / "gpt2_nectar_sft_lora.pt"
RL_ADAPTER = WEIGHTS_DIR / "gpt2_format_rl_lora.pt"

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"

# Linear layers of every GPT-2 block that receive an adapter.
LORA_TARGETS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def build_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question.strip())


class LoRAConv1D(nn.Module):
    """A frozen GPT-2 Conv1D layer plus a trainable low-rank update.

    GPT-2 stores its projections as Conv1D, which computes x @ W + b with W of
    shape (in, out). The adapter adds (x @ A @ B) * alpha / r. B starts at
    zero, so the wrapped layer is exactly the original one until training
    moves it.
    """

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        fan_in, fan_out = base.weight.shape
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(fan_in, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, fan_out))
        nn.init.kaiming_uniform_(self.lora_A.T, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.lora_A @ self.lora_B) * self.scale
        return out

    @torch.no_grad()
    def merge(self) -> nn.Module:
        """Fold the update into the base weight and return the plain layer."""
        self.base.weight += (self.lora_A @ self.lora_B) * self.scale
        return self.base


def _replace(model: nn.Module, dotted: str, new: nn.Module):
    parent_name, _, child = dotted.rpartition(".")
    setattr(model.get_submodule(parent_name), child, new)


def add_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> list[LoRAConv1D]:
    """Wrap every target projection with a fresh adapter and freeze the rest."""
    for p in model.parameters():
        p.requires_grad_(False)
    targets = [
        name for name, _ in model.named_modules() if name.endswith(LORA_TARGETS)
    ]
    layers = []
    for name in targets:
        layer = LoRAConv1D(model.get_submodule(name), rank, alpha)
        _replace(model, name, layer)
        layers.append(layer)
    return layers


def lora_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def merge_lora(model: nn.Module):
    """Replace every adapter-wrapped layer with its merged plain layer."""
    names = [name for name, m in model.named_modules() if isinstance(m, LoRAConv1D)]
    for name in names:
        _replace(model, name, model.get_submodule(name).merge())


def set_lora_enabled(model: nn.Module, enabled: bool):
    for m in model.modules():
        if isinstance(m, LoRAConv1D):
            m.enabled = enabled


def save_adapter(model: nn.Module, path: Path, rank: int, alpha: float, meta: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.half() for k, v in lora_state_dict(model).items()}
    torch.save({"rank": rank, "alpha": alpha, "state": state, "meta": meta or {}}, path)


def apply_adapter(model: nn.Module, path: Path, merge: bool = True):
    """Load a saved adapter into the model, optionally merging it straight away."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    add_lora(model, ckpt["rank"], ckpt["alpha"])
    state = {k: v.float() for k, v in ckpt["state"].items()}
    missing = set(state) - set(model.state_dict())
    if missing:
        raise ValueError(f"Adapter keys not found in model: {sorted(missing)[:3]}")
    model.load_state_dict(state, strict=False)
    if merge:
        merge_lora(model)
    return ckpt.get("meta", {})


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_sft_model(adapter: Path = SFT_ADAPTER):
    """GPT-2 with the Module 9 question-answering adapter merged in."""
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    apply_adapter(model, adapter, merge=True)
    return model


class LLMGenerator:
    """Answers questions with one of the fine-tuned GPT-2 variants.

    variant="sft" is the Module 9 model. variant="rl" stacks the Assignment 5
    adapter on top of it.
    """

    def __init__(self, variant: str = "sft"):
        if variant not in ("sft", "rl"):
            raise ValueError("variant must be 'sft' or 'rl'")
        for path in (SFT_ADAPTER, RL_ADAPTER) if variant == "rl" else (SFT_ADAPTER,):
            if not path.exists():
                raise FileNotFoundError(path)
        self.variant = variant
        self.tokenizer = load_tokenizer()
        self.model = load_sft_model()
        if variant == "rl":
            apply_adapter(self.model, RL_ADAPTER, merge=True)
        self.model.eval()

    @torch.no_grad()
    def answer(
        self,
        question: str,
        max_new_tokens: int = 96,
        temperature: float = 0.7,
        top_p: float = 0.9,
        seed: int | None = None,
    ) -> str:
        if seed is not None:
            torch.manual_seed(seed)
        enc = self.tokenizer(build_prompt(question), return_tensors="pt")
        sample = temperature > 0
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=sample,
            temperature=temperature if sample else None,
            top_p=top_p if sample else None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = out[0, enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
