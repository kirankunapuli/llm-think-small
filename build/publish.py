#!/usr/bin/env python3
"""Merge the adapter, fill the model card from the measured results, and push.

The merged checkpoint is what makes the model usable without PEFT, and it is the input to
GGUF conversion. Unsloth's exporter is used when it is installed, because it dequantises on
the GPU the adapter was trained on; the transformers path stays for everything else. The adapter is pushed too: it is 30 MB and it is the honest artifact of
what was trained.

Numbers in the card come from the result files rather than from the prose, so a rerun cannot
leave a card claiming a score the run did not produce. Missing card values stop publication.

Run (after evaluate.py has written results/base.json and results/tuned.json):

    python build/publish.py --adapter out/gemma4-e2b-reasoning \\
        --repo kirankunapuli/gemma-4-e2b-think-small \\
        --adapter-repo kirankunapuli/gemma-4-e2b-think-small-lora \\
        --dataset-repo kirankunapuli/verified-reasoning-traces \\
        --comparison results/comparison.json

Add --dry-run to merge and render locally without uploading anything.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import wilson  # noqa: E402

TOKENIZER_FILES = (
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)


def copy_tokenizer_files(model_name: str, out: Path) -> list[str]:
    """Copy the base tokenizer files byte for byte, because save_pretrained does not.

    `save_pretrained` on a fast tokenizer writes only the fast files. Gemma 3 also ships a
    sentencepiece `tokenizer.model`, and without it llama.cpp falls back to the slow GPT-2
    vocab path, which asserts on the unused `<image_soft_token>` that sits at
    id == text vocab_size. Keeping the upstream files also keeps the published tokenizer
    identical to the one the base model was trained with.
    """
    source = Path(model_name)
    copied = []
    for name in TOKENIZER_FILES:
        target = out / name
        if source.is_dir():
            origin = source / name
            if not origin.is_file():
                continue
        else:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import RemoteEntryNotFoundError

            try:
                origin = hf_hub_download(model_name, name)
            except RemoteEntryNotFoundError:
                continue
        shutil.copy2(origin, target)
        copied.append(name)
    return copied


def resolve_base(adapter: Path, model_name: str) -> str:
    """The base checkpoint named in the adapter, when the caller did not name one.

    Reading it back from the adapter is what lets publishing start from the adapter alone,
    and it keeps the merged checkpoint consistent with what was actually trained.
    """
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base = config.get("base_model_name_or_path") or model_name
    if model_name and base != model_name:
        raise SystemExit(
            f"--model {model_name} does not match the adapter's base {base}; pass {base} "
            "or omit --model"
        )
    return base


def merge(model_name: str, adapter: str, out: Path, backend: str = "auto") -> None:
    """Write a merged checkpoint, using Unsloth's exporter when it is installed.

    Unsloth's ``save_pretrained_merged`` is the exporter its Gemma 4 checkpoints are tested
    with, and it dequantises the 4-bit weights on the GPU the adapter was trained on. The
    plain transformers path stays for machines without Unsloth, and for models Unsloth does
    not support yet: load the base in full precision, merge the adapter, save.
    """
    use_unsloth = backend == "unsloth"
    if backend == "auto":
        try:
            import unsloth  # noqa: F401

            use_unsloth = True
        except ImportError:
            use_unsloth = False

    out.mkdir(parents=True, exist_ok=True)
    if use_unsloth:
        from unsloth import FastModel  # isort: skip

        import torch

        print(f"merging with Unsloth from adapter {adapter}")
        model, tokenizer = FastModel.from_pretrained(
            model_name=adapter,
            max_seq_length=2048,
            load_in_4bit=torch.cuda.is_available(),
        )
        model.save_pretrained_merged(str(out), tokenizer, save_method="merged_16bit")
    else:
        import model_io
        from peft import PeftModel
        from transformers import AutoTokenizer

        auto = model_io.auto_class(model_name)
        dtype = model_io.pick_dtype()
        print(f"loading {model_name} as {str(dtype).replace('torch.', '')}")
        model = auto.from_pretrained(model_name, dtype=dtype)
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
        model.save_pretrained(str(out), safe_serialization=True)
        AutoTokenizer.from_pretrained(model_name).save_pretrained(str(out))
    copied = copy_tokenizer_files(model_name, out)
    print(f"merged checkpoint written to {out} (tokenizer files: {', '.join(copied)})")


def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_context(args) -> dict:
    ctx = {"BASE_MODEL": args.model, "DATASET_REPO": getattr(args, "dataset_repo", "") or "unrecorded"}
    if args.train_summary and Path(args.train_summary).exists():
        s = load_json(args.train_summary)
        ctx.update(
            {
                "TRAIN_ROWS": f"{s['train_rows']:,}",
                "COMPLETED_STEPS": f"{s['completed_steps']:,}",
                "WALL_MINUTES": f"{s['wall_seconds'] / 60:.0f}",
                "TRAINABLE_M": f"{s['trainable_params'] / 1e6:.0f}",
                "PEAK_VRAM": f"{s['peak_vram_gb']:.1f}",
                "MAX_LEN": f"{s['max_len']}",
                "LORA_R": f"{s['lora']['r']}",
                "LORA_ALPHA": str(s["lora"].get("alpha", "unrecorded")),
                "LORA_DROPOUT": str(s["lora"].get("dropout", "unrecorded")),
                "BACKEND": s.get("backend", "unrecorded"),
            }
        )
    if args.comparison and Path(args.comparison).exists():
        c = load_json(args.comparison)
        d = c["delta"]
        n = c["n_shared"]
        base_lo, base_hi = wilson(round(d["base_rate"] * n), n)
        tuned_lo, tuned_hi = wilson(round(d["tuned_rate"] * n), n)
        ctx.update(
            {
                "N_TEST": f"{n}",
                "BASE_CI": f"{base_lo * 100:.1f}-{base_hi * 100:.1f}",
                "TUNED_CI": f"{tuned_lo * 100:.1f}-{tuned_hi * 100:.1f}",
                "ACC_BASE": f"{d['base_rate'] * 100:.1f}",
                "ACC_TUNED": f"{d['tuned_rate'] * 100:.1f}",
                "DELTA_POINTS": f"{d['delta'] * 100:+.1f}",
                "DELTA_LOW": f"{d['ci_low'] * 100:+.1f}",
                "DELTA_HIGH": f"{d['ci_high'] * 100:+.1f}",
                "MCNEMAR_P": f"{c['mcnemar_p']:.3g}",
                "EVAL_DOMAINS": ", ".join(
                    f"`{domain}` ({stats['n']})" for domain, stats in c.get("by_domain", {}).items()
                ) or "unrecorded",
                "TUNED_WINS": f"{d['tuned_wins']}",
                "BASE_WINS": f"{d['base_wins']}",
            }
        )
    return ctx


def render_card(template: str, out: Path, ctx: dict) -> None:
    text = Path(template).read_text(encoding="utf-8")
    for key, value in ctx.items():
        text = text.replace("{{" + key + "}}", str(value))
    leftover = sorted({part.split("}}")[0] for part in text.split("{{")[1:]})
    if leftover:
        raise SystemExit(f"card still has unfilled placeholders: {leftover}")
    out.write_text(text, encoding="utf-8")
    print(f"wrote card to {out}")


def push_folder(folder: Path, repo: str, repo_type: str = "model") -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type=repo_type, exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(folder), repo_id=repo, repo_type=repo_type,
        ignore_patterns=["checkpoint-*/*", "training_args.bin"],
    )
    prefix = "datasets/" if repo_type == "dataset" else ""
    print(f"pushed {repo_type} https://huggingface.co/{prefix}{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge the adapter and publish the artifacts.")
    parser.add_argument(
        "--model", default="", help="base checkpoint; read from the adapter when omitted"
    )
    parser.add_argument("--adapter", default="out/gemma4-e2b-reasoning")
    parser.add_argument("--merged-out", default="out/merged")
    parser.add_argument("--repo", default="", help="merged model repo")
    parser.add_argument("--adapter-repo", default="", help="adapter repo")
    parser.add_argument("--dataset-repo", default="", help="dataset repo")
    parser.add_argument("--card", default="MODEL_CARD.md")
    parser.add_argument("--dataset-card", default="DATASET_CARD.md")
    parser.add_argument("--comparison", default="results/comparison.json")
    parser.add_argument("--train-summary", default="", help="defaults to train_summary.json in the adapter directory")
    parser.add_argument("--data", default="data")
    parser.add_argument(
        "--merge-backend",
        choices=["auto", "unsloth", "transformers"],
        default="auto",
        help="auto uses Unsloth's exporter when it is installed",
    )
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="build everything, upload nothing")
    args = parser.parse_args()
    if args.repo and args.no_merge:
        parser.error("--repo needs the merged checkpoint; drop --no-merge")

    adapter = Path(args.adapter)
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"{adapter} has no adapter_config.json; train first")
    args.model = resolve_base(adapter, args.model)
    args.train_summary = args.train_summary or str(adapter / "train_summary.json")

    ctx = build_context(args)
    print("card values:", json.dumps(ctx, indent=2, sort_keys=True))

    merged = Path(args.merged_out)
    if not args.no_merge:
        merge(args.model, str(adapter), merged, backend=args.merge_backend)
        for extra in ("model.safetensors.index.json",):
            if (merged / extra).exists():
                print(f"note: {extra} present, the checkpoint is sharded")
    if args.repo:
        render_card(args.card, merged / "README.md", ctx)
    if args.adapter_repo:
        render_card(args.card, adapter / "README.md", ctx)

    if args.dataset_repo:
        staging = Path("out/dataset_card")
        staging.mkdir(parents=True, exist_ok=True)
        if Path(args.dataset_card).exists():
            render_card(args.dataset_card, staging / "README.md", ctx)
        if args.dry_run:
            print(f"dry run: would push {args.data} and build/ to {args.dataset_repo}")
        else:
            push_folder(staging, args.dataset_repo, repo_type="dataset")
            from huggingface_hub import HfApi

            api = HfApi()
            for path in sorted(Path(args.data).glob("*.jsonl")):
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=path.name,
                    repo_id=args.dataset_repo,
                    repo_type="dataset",
                )
                print(f"uploaded {path.name}")
            for path in sorted(Path("build").glob("*.py")):
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=f"build/{path.name}",
                    repo_id=args.dataset_repo,
                    repo_type="dataset",
                )
            print(f"uploaded build/ to {args.dataset_repo}")

    if args.dry_run:
        print("dry run: nothing uploaded")
        return

    if args.adapter_repo:
        push_folder(adapter, args.adapter_repo)
    if args.repo:
        push_folder(merged, args.repo)
    if not args.repo and not args.adapter_repo and not args.dataset_repo:
        print("note: no repos given, nothing pushed")


if __name__ == "__main__":
    main()
