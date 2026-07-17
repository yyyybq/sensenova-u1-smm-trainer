"""Quick mode-collapse check for a trained checkpoint.

Tests two prompts:
  1. A caption sampled from the T2I training data (SpaConp).
  2. A spatial scene description derived from MindCube benchmark.

Generates images at 1024x1024, 30 steps, cfg=4.0.
Loads model to CPU once, runs both inferences with phase-aware GPU offload.
Output: /tmp/u1_collapse_check/<step>_<tag>.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ── locate repo root and inject PYTHONPATH ──────────────────────────────────
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

os.environ.setdefault("HF_HOME", "/scratch/by2593/.huggingface")


def _get_training_caption(data_dir: str) -> str:
    """Pick a spatial-ish caption from the SpaConp parquet dataset."""
    import pyarrow.parquet as pq

    p = Path(data_dir)
    for fpath in sorted(p.glob("*.parquet")):
        t = pq.read_table(str(fpath))
        for i in range(min(200, len(t))):
            row = t.slice(i, 1).to_pydict()
            cap = row["captions"][0]
            try:
                cap = json.loads(cap).get("caption", cap)
            except Exception:
                pass
            if any(
                w in cap.lower()
                for w in ["left", "right", "above", "below", "front", "behind",
                           "between", "positioned", "arranged", "surrounded"]
            ):
                return cap.strip()
    # fallback: first caption in first file
    t2 = pq.read_table(str(sorted(p.glob("*.parquet"))[0]))
    cap = t2.slice(0, 1).to_pydict()["captions"][0]
    try:
        cap = json.loads(cap).get("caption", cap)
    except Exception:
        pass
    return cap.strip()


def _get_mindcube_prompt(bench_root: str) -> str:
    """Build a T2I prompt from a MindCube scene's object list."""
    candidates = [
        Path(bench_root) / "MindCube/data/prompts/general/MindCube_tinybench_aug_cgmap_in.jsonl",
        Path(bench_root) / "MindCube/data/prompts/general/MindCube_tinybench_aug_cgmap_out.jsonl",
    ]
    for path in candidates:
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                meta = row.get("meta_info")
                if not meta or not meta[0]:
                    continue
                objects = [str(o) for o in meta[0] if o]
                if len(objects) >= 3:
                    obj_str = ", ".join(objects[:-1]) + f", and {objects[-1]}"
                    return (
                        f"A realistic indoor room scene with {obj_str}. "
                        f"The objects are spatially arranged in a coherent manner. "
                        f"Photorealistic, high detail, natural lighting."
                    )
    # fallback
    return (
        "A living room with a TV on the wall to the left, a light purple sofa "
        "in the center, brown curtains on the right, a wooden dining table in "
        "the background, and a black sneaker on the floor in the foreground. "
        "Photorealistic, high detail."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint .safetensors path")
    ap.add_argument("--config", default="configs/by2593_spatial_t2i.yaml")
    ap.add_argument(
        "--data-dir",
        default="/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/text_to_image_2m",
    )
    ap.add_argument("--bench-root", default="/scratch/by2593/Spatial-Consistency-Bench")
    ap.add_argument("--out-dir", default="/tmp/u1_collapse_check")
    ap.add_argument("--hw", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg-scale", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    args = ap.parse_args()

    # Must set CUDA_VISIBLE_DEVICES before importing torch
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    from transformers import AutoTokenizer

    from train_u1.config import load_train_config
    from train_u1.constants import MODEL_ID, MODEL_SHA
    from train_u1.model.loader import _resolve_local_snapshot, load_neo_chat
    from train_u1.model.lora import apply_lora_specs
    from train_u1.model.lora_io import load_lora_state
    from train_u1.scripts.sample_t2i_offload import t2i_generate_offload, _save_image

    ckpt_stem = Path(args.ckpt).stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Build prompts ────────────────────────────────────────────────────────
    train_caption = _get_training_caption(args.data_dir)
    bench_prompt = _get_mindcube_prompt(args.bench_root)

    print(f"\n[test] === Prompt 1 (training data) ===")
    print(f"       {train_caption[:300]}")
    print(f"\n[test] === Prompt 2 (MindCube spatial) ===")
    print(f"       {bench_prompt[:300]}")

    # ── Load model ONCE to CPU ───────────────────────────────────────────────
    hf_home = args.cache_dir or os.environ.get("HF_HOME")
    local_snap = _resolve_local_snapshot(hf_home, MODEL_ID, MODEL_SHA)

    print("\n[test] loading model to CPU ...", flush=True)
    model = load_neo_chat(
        cache_dir=hf_home,
        device_map="cpu",
        dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(
        local_snap or MODEL_ID,
        revision=None if local_snap else MODEL_SHA,
        trust_remote_code=True,
    )

    cfg = load_train_config(args.config)
    if cfg.lora.resolved_specs():
        apply_lora_specs(model, cfg.lora.resolved_specs())

    n_loaded, _ = load_lora_state(model, args.ckpt, verbose=True)
    print(f"[test] loaded {n_loaded} tensors from {args.ckpt}", flush=True)

    device = "cuda:0"

    # ── Inference 1: training data caption ──────────────────────────────────
    print(f"\n[test] --- Inference 1 (train caption) ---", flush=True)
    img1 = t2i_generate_offload(
        model, tok, train_caption,
        cfg_scale=args.cfg_scale,
        cfg_norm="none",
        timestep_shift=3.0,
        image_size=(args.hw, args.hw),
        num_steps=args.steps,
        seed=args.seed,
        cuda_device=device,
    )
    out1 = out_dir / f"{ckpt_stem}_train_sample.png"
    _save_image(img1, out1)
    print(f"[test] saved -> {out1}", flush=True)

    # ── Inference 2: MindCube spatial prompt ─────────────────────────────────
    print(f"\n[test] --- Inference 2 (MindCube spatial) ---", flush=True)
    img2 = t2i_generate_offload(
        model, tok, bench_prompt,
        cfg_scale=args.cfg_scale,
        cfg_norm="none",
        timestep_shift=3.0,
        image_size=(args.hw, args.hw),
        num_steps=args.steps,
        seed=args.seed + 1,
        cuda_device=device,
    )
    out2 = out_dir / f"{ckpt_stem}_mindcube_spatial.png"
    _save_image(img2, out2)
    print(f"[test] saved -> {out2}", flush=True)

    print(f"\n[test] Done.")
    print(f"  training sample : {out1}")
    print(f"  benchmark spatial: {out2}")


if __name__ == "__main__":
    main()
