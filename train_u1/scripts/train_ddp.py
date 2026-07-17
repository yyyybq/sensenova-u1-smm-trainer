"""DDP multi-GPU training for SenseNova-U1-8B-MoT on H200 GPUs.

Launch with torchrun:
    torchrun --nproc_per_node=7 --master_port=29500 \\
        -m train_u1.scripts.train_ddp --config configs/by2593_spatial_t2i.yaml

Design (7x H200, 144 GB each):
  - Full 35 GB bf16 model loaded directly to each GPU (no CPU offload).
  - On-the-fly prefix forward every step (prefix_kv=None).
    For a 600k-sample dataset each sample is seen ~once per training run, so
    precomputing all KVs would require TBs of memory -- not worthwhile.
  - Manual gradient allreduce (TrainingWrapper lacks a standard forward()).
  - Data sharding: rank i takes global indices where (idx % world_size) == rank.
  - Only rank 0 writes checkpoints.
  - Effective batch = world_size x grad_accum (data-parallel scaling).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from train_u1.config import load_train_config
from train_u1.constants import MODEL_ID, MODEL_SHA
from train_u1.data.collators import CollatorConfig, SenseNovaU1Collator, to_device
from train_u1.data.datasets import ArrowT2IDataset, PairedFolderT2IDataset, SMMInterleavedDataset
from train_u1.model.loader import _resolve_local_snapshot, load_neo_chat
from train_u1.model.losses import (
    VALID_LOSS_TYPES,
    compute_v_target,
    fm_loss,
    fm_loss_x0,
    fm_loss_v,
)
from train_u1.model.lora import apply_lora_specs, lora_param_count
from train_u1.model.lora_io import save_trainable_state
from train_u1.model.params import set_requires_grad_by_regex
from train_u1.model.wrapper import TrainingWrapper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _build_trainable_regex(unfreeze_patterns):
    freeze_pats = (r".*",)
    train_pats = [r"\.lora_down\.weight$", r"\.lora_up\.weight$"]
    train_pats.extend(unfreeze_patterns)
    return freeze_pats, tuple(train_pats)


def _allreduce_grads(params, world_size: int) -> None:
    """Sum gradients across ranks then divide to get the mean."""
    handles = []
    for p in params:
        if p.grad is not None:
            handles.append(
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True)
            )
    for h in handles:
        h.wait()
    for p in params:
        if p.grad is not None:
            p.grad.div_(world_size)


def apply_gc_to_decoder_layers(model, skip_last: int = 0) -> tuple[int, int]:
    """Monkey-patch gradient checkpointing onto all-but-last decoder layers."""
    from torch.utils.checkpoint import checkpoint as _ckpt

    layers = model.language_model.model.layers
    n_total = len(layers)
    skip_last = max(0, min(skip_last, n_total))
    n_gc = n_total - skip_last
    n_wrapped = 0
    for i, layer in enumerate(layers):
        if i >= n_gc:
            continue
        _orig = layer.forward

        def _make_gc_forward(orig):
            def gc_forward(hidden_states, **kw):
                def _fn(h):
                    return orig(h, **kw)
                return _ckpt(_fn, hidden_states, use_reentrant=False)
            return gc_forward

        layer.forward = _make_gc_forward(_orig)
        n_wrapped += 1
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return n_wrapped, skip_last


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Multi-GPU DDP trainer for SenseNova-U1 (7x H200)."
    )
    ap.add_argument("--config", required=True,
                    help="YAML config path (e.g. configs/by2593_spatial_t2i.yaml).")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--gc-skip-last", type=int, default=None)
    ap.add_argument("--loss-type", default=None, choices=(None, *VALID_LOSS_TYPES))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    ap.add_argument("--resume-from", default=None,
                    help="Checkpoint .safetensors to resume from.")
    ap.add_argument("--resume-step", type=int, default=None,
                    help="Global step at checkpoint (default: auto-detect from filename).")
    args = ap.parse_args()

    # ---- Distributed init ----
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)
    is_main = rank == 0

    # ---- Config + CLI overrides ----
    cfg = load_train_config(args.config)
    if is_main:
        print(f"[ddp] config: {args.config}", flush=True)

    def _ov(section, name, val):
        if val is not None:
            setattr(section, name, val)

    _ov(cfg, "run_name", args.run_name)
    _ov(cfg.data, "data_dir", args.data_dir)
    _ov(cfg.data, "n_samples", args.n_samples)
    _ov(cfg.train, "steps", args.steps)
    _ov(cfg.train, "lr", args.lr)
    _ov(cfg.train, "checkpoint_every", args.checkpoint_every)
    _ov(cfg.train, "checkpoint_dir", args.checkpoint_dir)
    _ov(cfg.runtime, "gc_skip_last", args.gc_skip_last)
    _ov(cfg.train, "loss_type", args.loss_type)
    _ov(cfg.train, "seed", args.seed)

    # Per-rank seed so data ordering differs between ranks.
    seed = cfg.train.seed + rank
    torch.manual_seed(seed)

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"artifacts/{cfg.run_name}/train_log_rank{rank}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Resolve resume step ----
    resume_step = 0
    if args.resume_from:
        import re as _re
        if args.resume_step is not None:
            resume_step = args.resume_step
        else:
            _m = _re.search(r"step_(\d+)", Path(args.resume_from).stem)
            resume_step = int(_m.group(1)) if _m else 0

    if resume_step == 0:
        log_path.write_text("")
    # else: append to existing log when resuming

    # ---- Load full model to GPU (35 GB bf16 -- fine on H200 144 GB) ----
    if is_main:
        print(f"[ddp] loading bf16 model -> {device} ...", flush=True)
    # Slight stagger so ranks don't hammer storage simultaneously.
    time.sleep(rank * 2)
    dist.barrier()
    t_load = time.time()
    model = load_neo_chat(
        cache_dir=args.cache_dir,
        device_map=device,
        dtype=torch.bfloat16,
    )
    dist.barrier()
    if is_main:
        print(
            f"[ddp] model loaded in {time.time()-t_load:.1f}s  "
            f"GPU mem={torch.cuda.memory_allocated(local_rank)/1e9:.1f} GB",
            flush=True,
        )

    # ---- Tokenizer ----
    from transformers import AutoTokenizer
    local_snap = _resolve_local_snapshot(args.cache_dir, MODEL_ID, MODEL_SHA)
    tok = AutoTokenizer.from_pretrained(
        local_snap or MODEL_ID,
        revision=None if local_snap else MODEL_SHA,
        trust_remote_code=True,
    )

    # ---- Dataset (lazy -- rows decoded on demand, no eager preload) ----
    _data_path = Path(cfg.data.data_dir)
    if cfg.data.jsonl_path:
        ds = SMMInterleavedDataset(
            cfg.data.jsonl_path,
            cap_max_pixels=cfg.data.cap_max_pixels,
            snap_bucket=cfg.data.snap_bucket,
        )
    elif _data_path.suffix == ".parquet" or (
        _data_path.is_dir() and any(_data_path.glob("*.parquet"))
    ):
        ds = ArrowT2IDataset(
            _data_path,
            cap_max_pixels=cfg.data.cap_max_pixels,
            snap_bucket=cfg.data.snap_bucket,
            use_think_labels=cfg.data.use_think_labels,
        )
    else:
        ds = PairedFolderT2IDataset(
            cfg.data.data_dir,
            cap_max_pixels=cfg.data.cap_max_pixels,
            snap_bucket=cfg.data.snap_bucket,
            use_think_labels=cfg.data.use_think_labels,
        )

    n_total = (
        len(ds) if cfg.data.n_samples is None else min(cfg.data.n_samples, len(ds))
    )
    # Interleaved sharding: rank i owns global indices {rank, rank+W, rank+2W, ...}
    rank_indices = list(range(rank, n_total, world_size))
    n_local = len(rank_indices)
    if n_local == 0:
        raise RuntimeError(
            f"rank {rank}: no samples assigned (n_total={n_total}, "
            f"world_size={world_size})"
        )
    if is_main:
        print(
            f"[ddp] dataset: {n_total} total  {n_local}/rank  "
            f"snap_bucket={cfg.data.snap_bucket}",
            flush=True,
        )

    # ---- Collator ----
    prompt_template = (
        cfg.style.prompt_template
        if cfg.style.prompt_template != "plain"
        else "raw"
    )
    collator = SenseNovaU1Collator(
        tok,
        cfg=CollatorConfig(
            image_hw=None,
            seed=seed,
            enforce_batch_one=True,
            prompt_template=prompt_template,
            style_trigger=cfg.style.trigger,
            t_dist=cfg.train.t_dist,
            t_logit_mean=cfg.train.t_logit_mean,
            t_logit_std=cfg.train.t_logit_std,
            cond_dropout_text=cfg.train.cond_dropout_text,
            cond_dropout_both=cfg.train.cond_dropout_both,
        ),
        model=model if prompt_template == "official" else None,
    )

    # ---- LoRA ----
    if cfg.lora.resolved_specs():
        report = apply_lora_specs(model, cfg.lora.resolved_specs())
        if is_main:
            print(f"[ddp] {report}", flush=True)

    # ---- Freeze policy ----
    freeze_pats, train_pats = _build_trainable_regex(list(cfg.unfreeze))
    rep = set_requires_grad_by_regex(
        model,
        freeze_patterns=freeze_pats,
        trainable_patterns=train_pats,
        default=False,
        strict=True,
    )
    trainable = _trainable_params(model)
    if is_main:
        print(
            f"[ddp] trainable: {rep.n_trainable:,}  LoRA={lora_param_count(model):,}",
            flush=True,
        )
        for k, v in sorted(rep.bucket_trainable.items(), key=lambda kv: -kv[1]):
            print(f"      {k:<26s} {v:>14,d}", flush=True)

    # ---- Gradient checkpointing ----
    n_wrapped, n_skipped = apply_gc_to_decoder_layers(
        model, skip_last=cfg.runtime.gc_skip_last
    )
    if is_main:
        print(
            f"[ddp] grad_ckpt: {n_wrapped} wrapped / {n_skipped} skipped",
            flush=True,
        )

    # ---- Resume: load checkpoint weights ----
    if args.resume_from:
        from train_u1.model.lora_io import load_lora_state
        n_loaded, _missing = load_lora_state(
            model, args.resume_from, verbose=is_main
        )
        dist.barrier()
        if is_main:
            print(
                f"[ddp] resumed from step {resume_step}: "
                f"loaded {n_loaded} tensors from {args.resume_from}",
                flush=True,
            )

    # ---- Optimizer ----
    wrapper = TrainingWrapper(model)
    try:
        import bitsandbytes as bnb

        try:
            optimizer = bnb.optim.PagedAdamW8bit(
                trainable, lr=cfg.train.lr, betas=(0.9, 0.95)
            )
            if is_main:
                print("[ddp] optimizer = bnb.PagedAdamW8bit", flush=True)
        except AttributeError:
            optimizer = bnb.optim.AdamW8bit(
                trainable, lr=cfg.train.lr, betas=(0.9, 0.95)
            )
            if is_main:
                print("[ddp] optimizer = bnb.AdamW8bit", flush=True)
    except ImportError:
        optimizer = torch.optim.AdamW(
            trainable, lr=cfg.train.lr, betas=(0.9, 0.95)
        )
        if is_main:
            print("[ddp] optimizer = torch.AdamW (bitsandbytes unavailable)", flush=True)

    # ---- Training loop ----
    steps = cfg.train.steps
    grad_accum = cfg.train.grad_accum
    rng = torch.Generator().manual_seed(seed)

    # Build step->local-index sequence (RNG only, no data touched yet).
    step_indices: list[int] = []
    for _ in range(steps):
        if cfg.train.shuffle:
            idx = int(torch.randint(0, n_local, (1,), generator=rng).item())
        else:
            idx = len(step_indices) % n_local
        step_indices.append(idx)

    if is_main:
        print(
            f"\n[ddp] training: {steps} steps  world_size={world_size}  "
            f"effective_batch={world_size * grad_accum}  lr={cfg.train.lr}"
            + (f"  resume_from={resume_step}" if resume_step > 0 else ""),
            flush=True,
        )
    dist.barrier()

    t0 = time.time()
    losses: list[float] = []
    json_buf: list[str] = []

    for step in range(resume_step, steps):
        local_idx = step_indices[step]
        global_idx = rank_indices[local_idx]
        sample = ds[global_idx]  # decode single row on demand

        batch = collator([sample])
        batch = to_device(batch, device, dtype=torch.bfloat16)

        # Full prefix + gen forward (no cached KV).
        out = wrapper.forward_t2i_step(batch, prefix_kv=None)
        v_target = compute_v_target(
            batch["x0_patch"], out.z_t, batch["t"], t_eps=wrapper.t_eps
        )
        loss = (
            fm_loss(
                loss_type=cfg.train.loss_type,
                x_pred=out.x_pred,
                x0_patch=batch["x0_patch"],
                v_pred=out.v_pred,
                v_target=v_target,
                huber_delta=cfg.train.huber_delta,
            )
            / grad_accum
        )
        loss.backward()

        if ((step + 1) % grad_accum) == 0:
            _allreduce_grads(trainable, world_size)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            x0_mse_v = fm_loss_x0(out.x_pred, batch["x0_patch"]).item()
            v_mse_v = fm_loss_v(out.v_pred, v_target).item()
        loss_v = loss.item() * grad_accum
        losses.append(loss_v)

        json_buf.append(
            json.dumps(
                {
                    "rank": rank,
                    "step": step,
                    "loss": loss_v,
                    "x0_mse": x0_mse_v,
                    "v_mse": v_mse_v,
                    "sample_id": sample.sample_id,
                }
            )
        )

        if is_main and (step < 5 or step % 10 == 0 or step == steps - 1):
            elapsed = time.time() - t0
            nh = batch["noisy_pixel_values"].shape[2]
            nw = batch["noisy_pixel_values"].shape[3]
            print(
                f"[ddp] step={step:4d}/{steps}  loss={loss_v:.4f}  "
                f"x0={x0_mse_v:.4f}  v={v_mse_v:.4f}  "
                f"hw=({nh},{nw})  sample={sample.sample_id}  "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

        if len(json_buf) >= 50 or step == steps - 1:
            with open(log_path, "a") as f:
                f.write("\n".join(json_buf) + "\n")
            json_buf.clear()

        # Periodic checkpoint (rank 0 only).
        if (
            is_main
            and cfg.train.checkpoint_every > 0
            and (step + 1) % cfg.train.checkpoint_every == 0
        ):
            ckpt_path = ckpt_dir / f"step_{step+1:06d}.safetensors"
            save_trainable_state(
                model, ckpt_path, extra_metadata={"step": str(step + 1)}
            )
            print(f"[ddp] checkpoint -> {ckpt_path}", flush=True)

    # ---- Summary ----
    elapsed = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated(local_rank) / 1e9
    if is_main:
        print(
            f"\n[ddp] done in {elapsed:.1f}s ({elapsed/steps:.2f}s/step)  "
            f"peak_vram={peak_vram:.2f} GB",
            flush=True,
        )
        if len(losses) >= 10:
            first5 = sum(losses[:5]) / 5
            last5 = sum(losses[-5:]) / 5
            print(
                f"[ddp] loss[:5]={first5:.4f}  loss[-5:]={last5:.4f}",
                flush=True,
            )

    # ---- Save final state (rank 0 only) ----
    dist.barrier()
    if is_main:
        state_path = Path(f"artifacts/{cfg.run_name}/trainable_state.safetensors")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        saved = save_trainable_state(model, state_path)
        print(f"[ddp] saved {len(saved)} tensors -> {state_path}", flush=True)

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
