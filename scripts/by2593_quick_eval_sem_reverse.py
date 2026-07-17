#!/usr/bin/env python3
"""
Quick qualitative eval for the smm_sem_reverse LoRA checkpoint.

Samples N prompts from the ThinkTrace JSONL (training data), runs inference
with the given checkpoint, and saves a side-by-side grid:
  [generated | ground truth]

Usage:
  cd /scratch/by2593/sensenova-u1-lora-trainer
  conda activate bagel
  python scripts/by2593_quick_eval_sem_reverse.py \
      --checkpoint artifacts/by2593_smm_sem_reverse_h200x7/checkpoints/step_002500.safetensors \
      --out-dir artifacts/by2593_smm_sem_reverse_h200x7/eval_step002500 \
      --n-samples 6 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

JSONL_PATH = Path("/scratch/by2593/project/SMM/train_reverse/semantic_training_all_views_reverse.jsonl")
CONFIG_PATH = ROOT / "configs/by2593_smm_sem_reverse.yaml"
CHECKPOINT = ROOT / "artifacts/by2593_smm_sem_reverse_h200x7/checkpoints/step_002500.safetensors"

_IMG_REF_RE = re.compile(r"<image_start>\[([^\]]+)\]<image_end>")
_THOUGHT_RE = re.compile(r"THOUGHT\s*\d+:\s*")


def clean(text: str) -> str:
    text = _IMG_REF_RE.sub("", text)
    text = _THOUGHT_RE.sub("", text)
    return " ".join(text.split())


def extract_samples(jsonl_path: Path, n: int, seed: int):
    """
    Extract n T2I samples with roughly even distribution across reasoning steps.
    Returns list of (sample_id, prompt, gt_image_path).
    """
    import random
    rng = random.Random(seed)

    all_entries = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            question_clean = clean(row.get("Question", ""))
            trace_raw = row.get("Text Reasoning Trace", "")
            parts = _IMG_REF_RE.split(trace_raw)
            accumulated = question_clean
            step_idx = 0
            for i, part in enumerate(parts):
                if i % 2 == 0:
                    accumulated += " " + clean(part)
                else:
                    img_key = part.strip()
                    img_path_str = row.get(img_key)
                    if not img_path_str:
                        continue
                    img_path = Path(img_path_str)
                    if img_path.exists():
                        all_entries.append({
                            "sample_id": f"smm-{line_no:06d}-{img_key}",
                            "prompt": accumulated.strip(),
                            "gt_path": img_path,
                            "step_idx": step_idx,
                            "line_no": line_no,
                        })
                    step_idx += 1

    print(f"Total T2I entries in JSONL: {len(all_entries)}", flush=True)

    # Pick samples spread across early / mid / late reasoning steps
    # Group by step_idx, pick roughly n/3 from each third
    max_step = max(e["step_idx"] for e in all_entries)
    buckets = [[], [], []]
    for e in all_entries:
        frac = e["step_idx"] / max(max_step, 1)
        if frac < 0.33:
            buckets[0].append(e)
        elif frac < 0.67:
            buckets[1].append(e)
        else:
            buckets[2].append(e)

    selected = []
    per_bucket = max(1, n // 3)
    for b in buckets:
        if b:
            selected.extend(rng.sample(b, min(per_bucket, len(b))))
    # Top up if needed
    remaining = [e for e in all_entries if e not in selected]
    while len(selected) < n and remaining:
        pick = rng.choice(remaining)
        selected.append(pick)
        remaining.remove(pick)

    selected = selected[:n]
    print(f"Selected {len(selected)} samples for evaluation.", flush=True)
    return selected


def make_label(text: str, w: int, h: int = 40) -> Image.Image:
    img = Image.new("RGB", (w, h), (40, 40, 40))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    draw.text((4, 12), text[:80], fill=(220, 220, 220), font=font)
    return img


def make_grid(entries) -> Image.Image:
    """Build a vertical grid: each row = [generated | gt] with labels."""
    rows = []
    for e in entries:
        gen_img = e["gen"]
        gt_img = e["gt"]
        sid = e["sample_id"]

        # Resize both to same height for side-by-side
        h = min(gen_img.height, gt_img.height, 512)
        gen_r = gen_img.resize((int(gen_img.width * h / gen_img.height), h), Image.LANCZOS)
        gt_r  = gt_img.resize((int(gt_img.width  * h / gt_img.height),  h), Image.LANCZOS)

        w_total = gen_r.width + gt_r.width + 4
        row = Image.new("RGB", (w_total, h), (20, 20, 20))
        row.paste(gen_r, (0, 0))
        row.paste(gt_r, (gen_r.width + 4, 0))

        label_gen = make_label(f"GENERATED  [{sid}]", gen_r.width)
        label_gt  = make_label("GROUND TRUTH", gt_r.width)
        label_row = Image.new("RGB", (w_total, 40), (40, 40, 40))
        label_row.paste(label_gen, (0, 0))
        label_row.paste(label_gt, (gen_r.width + 4, 0))

        # Prompt label (truncated)
        prompt_label = make_label("PROMPT: " + e["prompt"][:200], w_total, 36)

        combined = Image.new("RGB", (w_total, 40 + h + 36 + 6), (10, 10, 10))
        combined.paste(label_row, (0, 0))
        combined.paste(row, (0, 40))
        combined.paste(prompt_label, (0, 40 + h + 2))
        rows.append(combined)

    max_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + (len(rows) - 1) * 8
    grid = Image.new("RGB", (max_w, total_h), (10, 10, 10))
    y = 0
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + 8
    return grid


def run_inference(samples, checkpoint: Path, config: Path, out_dir: Path,
                  num_steps: int = 30, cfg_scale: float = 4.0,
                  image_h: int = 512, image_w: int = 512, seed: int = 42):
    """Run inference for each sample and return list with 'gen' key added."""
    os.environ["HF_HOME"] = os.environ.get("HF_HOME", "/scratch/by2593/hf_cache")
    os.environ["PYTHONPATH"] = str(ROOT)

    cache_dir = os.environ["HF_HOME"]

    # Load config to get LoRA specs
    import yaml
    from train_u1.config import load_train_config
    cfg = load_train_config(str(config))
    lora_specs = cfg.lora.resolved_specs()

    # 1. Load base model to CPU (full bf16, ~35 GB RAM)
    print("[eval] Loading base model to CPU (bf16)...", flush=True)
    from train_u1.model.loader import load_neo_chat
    model = load_neo_chat(cache_dir=cache_dir, device_map="cpu", dtype=torch.bfloat16)

    # 2. Apply LoRA structure
    if lora_specs:
        from train_u1.model.lora import apply_lora_specs
        report = apply_lora_specs(model, lora_specs)
        print(f"[eval] LoRA applied: {report}", flush=True)

    # 3. Load trained weights
    print(f"[eval] Loading LoRA checkpoint: {checkpoint}", flush=True)
    from train_u1.model.lora_io import load_lora_state
    load_lora_state(model, str(checkpoint))
    model.eval()

    # Load tokenizer
    from transformers import AutoTokenizer
    from train_u1.constants import MODEL_ID, MODEL_SHA
    from train_u1.model.loader import _resolve_local_snapshot
    local = _resolve_local_snapshot(cache_dir, MODEL_ID, MODEL_SHA)
    tokenizer = AutoTokenizer.from_pretrained(
        local or MODEL_ID,
        revision=None if local else MODEL_SHA,
        trust_remote_code=True,
    )

    # Import the offload sampler
    from train_u1.scripts.sample_t2i_offload import t2i_generate_offload

    results = []
    for i, e in enumerate(samples):
        sid = e["sample_id"]
        prompt = e["prompt"]
        print(f"\n[{i+1}/{len(samples)}] Sampling {sid}", flush=True)
        print(f"  prompt ({len(prompt)} chars): {prompt[:120]}...", flush=True)

        out_path = out_dir / f"{sid}_gen.png"
        if out_path.exists():
            print(f"  already exists, loading.", flush=True)
            gen_img = Image.open(out_path).convert("RGB")
        else:
            with torch.inference_mode():
                img = t2i_generate_offload(
                    model, tokenizer,
                    prompt=prompt,
                    cfg_scale=cfg_scale,
                    image_size=(image_w, image_h),   # API: (W, H)
                    num_steps=num_steps,
                    seed=seed + i,
                    verbose=True,
                )
            # img is a (1, 3, H, W) tensor in [-1,1] or [0,1]  (same convention
            # as sample_t2i_offload._save_image)
            import numpy as np
            t = img
            if isinstance(t, Image.Image):
                gen_img = t.convert("RGB")
            else:
                if isinstance(t, torch.Tensor):
                    if t.dim() == 4:
                        t = t[0]                          # (3, H, W)
                    arr = t.detach().cpu().float().numpy()
                    if arr.min() < -0.01:                 # [-1,1] → [0,1]
                        arr = (arr + 1.0) * 0.5
                    arr = arr.clip(0, 1)
                    arr = (arr.transpose(1, 2, 0) * 255).astype(np.uint8)
                else:
                    arr = np.array(t)
                gen_img = Image.fromarray(arr)
            gen_img.save(out_path)
            print(f"  saved → {out_path}", flush=True)

        gt_img = Image.open(e["gt_path"]).convert("RGB")
        results.append({**e, "gen": gen_img, "gt": gt_img})

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--config",     default=str(CONFIG_PATH))
    ap.add_argument("--jsonl",      default=str(JSONL_PATH))
    ap.add_argument("--out-dir",    default=str(ROOT / "artifacts/by2593_smm_sem_reverse_h200x7/eval_step002500"))
    ap.add_argument("--n-samples",  type=int, default=6)
    ap.add_argument("--num-steps",  type=int, default=30)
    ap.add_argument("--cfg-scale",  type=float, default=4.0)
    ap.add_argument("--image-h",    type=int, default=512)
    ap.add_argument("--image-w",    type=int, default=512)
    ap.add_argument("--seed",       type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== SMM Semantic-Reverse LoRA — Quick Eval ===", flush=True)
    print(f"Checkpoint : {args.checkpoint}", flush=True)
    print(f"Output dir : {out_dir}", flush=True)

    samples = extract_samples(Path(args.jsonl), args.n_samples, args.seed)

    # Save prompts for reference
    with open(out_dir / "prompts.txt", "w") as f:
        for e in samples:
            f.write(f"=== {e['sample_id']} (step_idx={e['step_idx']}) ===\n")
            f.write(e["prompt"] + "\n\n")
    print(f"Prompts saved to {out_dir}/prompts.txt", flush=True)

    # Save ground truth copies
    for e in samples:
        gt_out = out_dir / f"{e['sample_id']}_gt.png"
        if not gt_out.exists():
            Image.open(e["gt_path"]).convert("RGB").save(gt_out)

    results = run_inference(
        samples,
        checkpoint=Path(args.checkpoint),
        config=Path(args.config),
        out_dir=out_dir,
        num_steps=args.num_steps,
        cfg_scale=args.cfg_scale,
        image_h=args.image_h,
        image_w=args.image_w,
        seed=args.seed,
    )

    grid = make_grid(results)
    grid_path = out_dir / "eval_grid.png"
    grid.save(grid_path)
    print(f"\n✓ Evaluation grid saved → {grid_path}", flush=True)
    print(f"  Individual images in   → {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
