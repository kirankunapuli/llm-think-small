#!/usr/bin/env python3
"""QLoRA fine-tune of a small instruct model on the verified reasoning traces.

Two backends, and the default is the one that fits a free Colab T4:

* ``unsloth`` (default) loads through ``FastModel`` and lets Unsloth supply the kernels and
  the per-model patches. It is the path their Gemma 4 notebook takes, which is the path
  that gets fixed when a new checkpoint lands. The prompt is masked out by
  ``train_on_responses_only``, which reads the turn markers off the chat template.
* ``plain`` is plain transformers + peft + bitsandbytes. It is the fallback, and it is the
  one to use when a model is not supported by Unsloth yet, or when the pinned versions
  Unsloth installs are the problem rather than the solution.

Both backends are written for the failure modes a free T4 actually has, not for the
datasheet. Three of those failures are silent and are handled explicitly here:

* ``torch.cuda.is_bf16_supported()`` returns True on Turing because the check tests for
  emulation, then the trainer dies with "bf16 is only supported on GPUs with compute
  capability of at least 8.0". The plain backend chooses the dtype from the compute
  capability; Unsloth picks it itself from the same rule.
* A config kwarg the installed TRL does not know is either ignored or raises, depending on
  version. ``SFTConfig`` kwargs are filtered against its signature and the dropped names
  are printed, so a version bump changes behaviour loudly rather than quietly.
* Rows whose target does not fit the length budget are counted and reported; a large
  fraction aborts instead of training on the subset that happens to fit. In text mode this
  is the only length guard, because the trainer truncates silently.

Run (free Colab T4, the published configuration):

    python build/train_sft.py --model unsloth/gemma-4-E2B-it \\
        --train data/train.jsonl --valid data/valid.jsonl \\
        --out out/gemma4-e2b-reasoning --epochs 1 --max-len 768 --time-budget-min 100

Larger card (Colab L4/A100) or the older text-only presets:

    --model unsloth/gemma-4-E4B-it          # 4B effective, needs more than 16 GB at LoRA
    --model google/gemma-3-4b-it --backend plain

Local smoke test on CPU or MPS (no bitsandbytes, full precision, 20 steps):

    python build/train_sft.py --backend plain --model /tmp/g270 --max-steps 20 --limit 64
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path


def backend_from_argv(argv: list[str]) -> str:
    """The backend before argparse runs, so Unsloth can be imported ahead of TRL."""
    for index, arg in enumerate(argv):
        if arg == "--backend" and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith("--backend="):
            return arg.split("=", 1)[1]
    return "unsloth"


# Unsloth patches transformers and TRL at import time, so it has to be first. Imported here
# rather than at the top of a function because by the time `main` runs the modules are held.
if backend_from_argv(sys.argv) == "unsloth":
    try:
        import unsloth  # noqa: F401  (patches torch/transformers/trl on import)
    except ImportError:
        pass  # load_unsloth reports the missing install with the right message

import torch
from datasets import Dataset
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_io  # noqa: E402
import reason_data  # noqa: E402
import reasoning_format as fmt  # noqa: E402

DEFAULT_MODEL = "unsloth/gemma-4-E2B-it"

# Unsloth refuses float16 for Gemma 4 and silently substitutes float32, which is the safe
# choice on Turing but roughly triples activation memory. Naming the choice here lets a run
# that runs out of VRAM at float32 be retried rather than guessed at.
COMPUTE_DTYPES = {
    "auto": None,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_rows(rows: list[dict], name: str) -> None:
    """Re-solve every spec and refuse to train on a trace that drifted from its arithmetic."""
    bad = []
    for row in rows:
        ok, why = reason_data.verify_row(row)
        if not ok:
            bad.append((row.get("seed"), why))
    if bad:
        preview = ", ".join(f"seed={seed}:{why}" for seed, why in bad[:5])
        raise SystemExit(f"{name}: {len(bad)} rows fail verification ({preview})")
    print(f"verified {len(rows)} {name} rows against their specs")


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        major = torch.cuda.get_device_capability(0)[0]
        emulated = torch.cuda.is_bf16_supported() and major < 8
        if emulated:
            print(
                "note: is_bf16_supported() is True on this card but it is emulated on "
                f"compute capability {major}.x; using float16"
            )
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


class TimeBudget(TrainerCallback):
    """Stop cleanly before the free Colab session is recycled mid-save.

    The budget is checked after a step, and the stop sets `should_save` so the adapter on
    disk matches the steps that were actually paid for.
    """

    def __init__(self, minutes: float | None):
        self.limit = minutes * 60 if minutes else None
        self.started = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        if self.limit is None or self.started is None:
            return
        elapsed = time.monotonic() - self.started
        if elapsed >= self.limit:
            print(f"\ntime budget reached at step {state.global_step} ({elapsed / 60:.1f} min); saving")
            control.should_save = True
            control.should_training_stop = True


class StepTimer(TrainerCallback):
    def __init__(self):
        self.started = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or self.started is None or "loss" not in logs:
            return
        mins = (time.monotonic() - self.started) / 60
        rate = state.global_step / mins if mins > 0 else 0.0
        print(f"step {state.global_step} loss {logs['loss']:.4f} ({rate:.2f} steps/min)")


def load_plain(model_name: str, dtype: torch.dtype, args):
    """bitsandbytes 4-bit on CUDA; full precision elsewhere so the script runs without a GPU."""
    auto = model_io.auto_class(model_name)
    kwargs = {"dtype": dtype}
    quantized = torch.cuda.is_available() and not args.no_4bit
    if quantized:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}

    try:
        model = auto.from_pretrained(model_name, **kwargs)
    except TypeError:
        # transformers < 5 spells this torch_dtype
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = auto.from_pretrained(model_name, **kwargs)

    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )
    return model, None


def load_unsloth(model_name: str, args):
    """Unsloth's own loader, for the shapes Unsloth already patches.

    ``FastModel`` handles the multimodal Gemma 4 checkpoints; ``FastLanguageModel`` is the
    text-only entry point for everything else. The vision tower stays frozen, because the
    task is text and a free T4 has no room to train attention it will never use.
    """
    try:
        import unsloth
    except ImportError as exc:  # pragma: no cover - depends on an optional install
        raise SystemExit(
            "--backend unsloth needs `pip install unsloth`. Restart the runtime after installing "
            "so its pinned torch is the one imported, then rerun."
        ) from exc

    fast = unsloth.FastModel if model_io.is_multimodal(model_name) else unsloth.FastLanguageModel
    checkpointing = "unsloth" if args.gradient_checkpointing else False
    model, tokenizer = fast.from_pretrained(
        model_name=model_name,
        max_seq_length=args.max_len,
        dtype=COMPUTE_DTYPES[args.compute_dtype],  # auto: Unsloth's own rule
        load_in_4bit=torch.cuda.is_available() and not args.no_4bit,
        full_finetuning=False,
        use_gradient_checkpointing=checkpointing,
    )
    model = fast.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing=checkpointing,
        random_state=args.seed,
        use_rslora=False,
        # Accepted by FastModel (and ignored where there is no vision tower); the flags are
        # what the Gemma 4 text notebook passes, minus the vision layers.
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
    )
    return model, tokenizer


def _accept(desired: dict, target, what: str) -> dict:
    """Keep the kwargs this installed version understands, mapping renamed ones.

    Colab's preinstalled TRL moves between majors. A renamed kwarg is the difference
    between training silently with the default sequence length and training with ours, so
    the mapping is explicit and anything unmapped is printed rather than swallowed.
    """
    accepted = set(inspect.signature(target.__init__).parameters)
    aliases = {
        "max_length": "max_seq_length",
        "eval_strategy": "evaluation_strategy",
        "processing_class": "tokenizer",
    }
    resolved, dropped = {}, []
    for key, value in desired.items():
        if key in accepted:
            resolved[key] = value
        elif aliases.get(key) in accepted:
            resolved[aliases[key]] = value
        else:
            dropped.append(key)
    if dropped:
        print(f"note: installed version does not accept {dropped} on {what}; dropped them")
    return resolved


def describe_dtype(model, fallback: torch.dtype) -> str:
    """The dtype the forward pass runs in.

    A 4-bit model stores its weights as uint8, so the parameter dtype answers a different
    question than the one being asked. A quantized linear layer records the dtype it casts
    its inputs to, which is the answer, and Unsloth rewrites that value while it loads. The
    model dtype, then the declared config dtype, then the dtype this script asked for.
    """
    for module in getattr(model, "modules", lambda: ())():
        compute = getattr(module, "compute_dtype", None)
        if isinstance(compute, torch.dtype) and compute.is_floating_point:
            return str(compute).replace("torch.", "")
    dtype = getattr(model, "dtype", None)
    if isinstance(dtype, torch.dtype) and dtype.is_floating_point:
        return str(dtype).replace("torch.", "")
    declared = getattr(model.config, "torch_dtype", None)
    if declared is not None:
        return str(declared).replace("torch.", "")
    return str(fallback).replace("torch.", "")


def load_check_tokenizer(model_name: str):
    """The text tokenizer a real run would use, without downloading any weights.

    `AutoProcessor` stands in for what `FastModel.from_pretrained` returns on a multimodal
    checkpoint, so a text-format bug fails in seconds instead of after a 5 GB download.
    """
    if not model_io.is_multimodal(model_name):
        return fmt.text_tokenizer(AutoTokenizer.from_pretrained(model_name))
    try:
        return fmt.text_tokenizer(AutoProcessor.from_pretrained(model_name))
    except (ImportError, OSError, ValueError) as exc:
        # The processor needs an image backend (Pillow/torchvision); this check only needs
        # the text tokenizer, whose chat template the processor inherits.
        print(f"note: AutoProcessor unavailable ({exc.__class__.__name__}); using the tokenizer")
        return fmt.text_tokenizer(AutoTokenizer.from_pretrained(model_name))


def build_config(args, total_steps: int) -> SFTConfig:
    desired = {
        "output_dir": args.out,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, int(0.05 * total_steps)) if total_steps else 10,
        "logging_steps": args.log_every,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "max_length": args.max_len,
        "packing": False,
        "completion_only_loss": False,
        "assistant_only_loss": False,
        "remove_unused_columns": False,
        "report_to": [],
        "seed": args.seed,
        "data_seed": args.seed,
        "gradient_checkpointing": args.gradient_checkpointing,
        "optim": "paged_adamw_8bit" if torch.cuda.is_available() and not args.no_4bit else "adamw_torch",
        "eval_strategy": "steps" if args.valid else "no",
        "eval_steps": args.save_steps,
    }
    if args.backend == "unsloth":
        # Unsloth's dataset carries text; train_on_responses_only tokenises and masks it.
        desired["dataset_text_field"] = "text"
    return SFTConfig(**_accept(desired, SFTConfig, "SFTConfig"))


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA SFT on verified reasoning traces.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--valid", default="data/valid.jsonl")
    parser.add_argument("--out", default="out/gemma4-e2b-reasoning")
    parser.add_argument("--backend", choices=["unsloth", "plain"], default="unsloth")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-len", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N train rows")
    parser.add_argument("--time-budget-min", type=float, default=0.0)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="resume from the last checkpoint in --out")
    parser.add_argument("--push-to", default="", help="HF model repo that receives the adapter")
    parser.add_argument("--no-4bit", action="store_true", help="disable QLoRA even on CUDA")
    parser.add_argument(
        "--compute-dtype",
        choices=sorted(COMPUTE_DTYPES),
        default="auto",
        help="auto lets Unsloth choose; it substitutes float32 for Gemma 4 (Turing has no bf16)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=torch.cuda.is_available(),
        help="trade compute for VRAM; on by default on CUDA, off elsewhere",
    )
    parser.add_argument("--no-verify", action="store_true", help="skip re-solving the specs")
    parser.add_argument(
        "--check-format",
        action="store_true",
        help="encode the training rows with the tokenizer and exit, without loading weights",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    started = time.monotonic()

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"gpu: {name} ({total_gb:.1f} GB)")
    else:
        print("gpu: none; running full precision on CPU/MPS (smoke test only)")

    rows = read_jsonl(args.train)
    if args.limit:
        rows = rows[: args.limit]
    if not args.no_verify:
        check_rows(rows, "train")
    valid = read_jsonl(args.valid) if args.valid else []

    if args.check_format:
        tokenizer = load_check_tokenizer(args.model)
        delims = fmt.template_delimiters(tokenizer)
        print(f"markers: header ends {delims.generation_prefix[-24:]!r}, "
              f"terminator {delims.terminator!r}")
        encoded, skipped = fmt.build_text_dataset(tokenizer, rows, max_len=args.max_len)
        print(f"format ok: {len(encoded)} rows fit {args.max_len} tokens, {len(skipped)} skipped")
        return

    dtype = pick_dtype()
    if args.backend == "unsloth":
        model, tokenizer = load_unsloth(args.model, args)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model, _ = load_plain(args.model, dtype, args)
    # FastModel returns the multimodal processor for Gemma 4, and a processor called with a
    # plain string reads it as an image and dies in base64. Everything below is text.
    tokenizer = fmt.text_tokenizer(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    collator = None
    if args.backend == "unsloth":
        encoded, skipped = fmt.build_text_dataset(tokenizer, rows, max_len=args.max_len)
    else:
        encoded, skipped = fmt.build_dataset(tokenizer, rows, max_len=args.max_len)
        collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8
        )

    train_ds = Dataset.from_list(encoded)
    eval_ds = None
    if valid:
        if args.backend == "unsloth":
            valid_encoded, _ = fmt.build_text_dataset(
                tokenizer, valid, max_len=args.max_len, verbose=False
            )
        else:
            valid_encoded, _ = fmt.build_dataset(
                tokenizer, valid, max_len=args.max_len, verbose=False
            )
        eval_ds = Dataset.from_list(valid_encoded)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    # Unsloth's banner quotes the checkpoint total; this counts only what it kept for a
    # text-only run, so the two numbers differ and ours is the smaller one.
    print(f"trainable {trainable:,} params in the adapter")

    steps_per_epoch = max(
        1, len(encoded) // (args.batch_size * args.grad_accum)
    )
    planned = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    print(f"{len(encoded)} rows, {steps_per_epoch} steps/epoch, {planned} steps planned")

    config = build_config(args, planned)
    trainer_kwargs = {
        "model": model,
        "args": config,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "processing_class": tokenizer,
        "callbacks": [TimeBudget(args.time_budget_min), StepTimer()],
    }
    if collator is not None:
        trainer_kwargs["data_collator"] = collator
    trainer = SFTTrainer(**_accept(trainer_kwargs, SFTTrainer, "SFTTrainer"))

    if args.backend == "unsloth":
        from unsloth.chat_templates import train_on_responses_only

        # Neither part is passed: Unsloth reads them off the chat template, which is the
        # same template the rows were rendered with. Pinning them here would break the
        # moment the template changes, and passing both while the tokenizer already carries
        # its own parts raises.
        trainer = train_on_responses_only(trainer)

    # Read off the trainer's model: Unsloth substitutes float32 for Gemma 4 on Turing while
    # it patches, which is after the weights arrive and before the trainer exists.
    reported_dtype = describe_dtype(trainer.model, dtype)
    print(f"compute dtype: {reported_dtype}")

    resume = args.resume and any(Path(args.out).glob("checkpoint-*"))
    if args.resume and not resume:
        print(f"note: --resume requested but no checkpoint in {args.out}; starting fresh")
    try:
        trainer.train(resume_from_checkpoint=resume or None)
    except torch.cuda.OutOfMemoryError:
        print(
            "\nout of VRAM. Rerun with --batch-size 1 --grad-accum 16. If it still fails, "
            "try --compute-dtype float16: Unsloth substitutes float32 for Gemma 4 on Turing, "
            "which roughly triples activation memory."
        )
        raise

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))

    wall = time.monotonic() - started
    summary = {
        "model": args.model,
        "backend": args.backend,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        "train_rows": len(encoded),
        "skipped_rows": len(skipped),
        "valid_rows": len(eval_ds) if eval_ds is not None else 0,
        "planned_steps": planned,
        "completed_steps": trainer.state.global_step,
        "epochs": args.epochs,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "dtype": reported_dtype,
        "quantized": bool(torch.cuda.is_available() and not args.no_4bit),
        "masking": "responses_only" if args.backend == "unsloth" else "labels",
        "trainable_params": trainable,
        "total_params": total,
        "wall_seconds": round(wall, 1),
        "peak_vram_gb": (
            round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else 0.0
        ),
        "log_history": trainer.state.log_history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote adapter to {out} in {wall / 60:.1f} min")
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))

    if args.push_to:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_to, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(folder_path=str(out), repo_id=args.push_to)
        print(f"pushed adapter to https://huggingface.co/{args.push_to}")


if __name__ == "__main__":
    main()
