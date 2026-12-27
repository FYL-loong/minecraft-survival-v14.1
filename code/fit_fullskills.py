"""GPU Visual-Auxiliary Behavioral Cloning & DAgger Refiner for SkillRouteActor."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.macros import MACRO_INDEX
from mc_rl.models import to_tensors
from mc_rl.skill_demos import SkillDemos
from mc_rl.skill_model import (
    SkillRouteActor,
    load_skill_checkpoint,
    save_skill_checkpoint,
)

HUNT_EAT_ACTIONS = [MACRO_INDEX[k] for k in ("attack", "equip_sword", "equip_meat", "eat")]
MINE_TORCH_ACTIONS = [MACRO_INDEX[k] for k in ("chop", "equip_pickaxe", "craft_torch", "place_torch", "dig_down")]
CRAFT_ACTIONS = [
    MACRO_INDEX[k] for k in (
        "craft_planks", "craft_stick", "craft_table", "place_table",
        "craft_sword", "craft_pickaxe", "seal_above",
    )
]


def compute_bc_aux_loss(model, batch_np, device, augment=False):
    obs = to_tensors({k: batch_np[k] for k in ("vec", "pov", "mask")}, device)
    if augment:
        pov_t = obs["pov"].float()
        b_scale = torch.empty((pov_t.shape[0], 1, 1, 1), device=pov_t.device).uniform_(0.88, 1.12)
        c_scale = torch.empty((pov_t.shape[0], 1, 1, 1), device=pov_t.device).uniform_(0.90, 1.10)
        mean = pov_t.mean(dim=(1, 2, 3), keepdim=True)
        obs["pov"] = ((pov_t - mean) * c_scale + mean * b_scale).clamp(0.0, 255.0).to(torch.uint8)
    labels = torch.as_tensor(batch_np["labels"], device=device, dtype=torch.long)

    h, vis = model.encode(obs)
    logits = model.logits_from_features(h, obs["mask"])
    act_loss = F.cross_entropy(logits, labels)

    mode_loss = torch.tensor(0.0, device=device)
    if model.factored:
        m_logits, _ = model.mode_logits(h, obs["mask"])
        target_modes = model.group_index[labels]
        mode_loss = F.cross_entropy(m_logits, target_modes)

    aux_loss = torch.tensor(0.0, device=device)
    has_aux = torch.as_tensor(batch_np["has_aux"], device=device, dtype=torch.bool)
    if has_aux.any():
        vis_a = vis[has_aux]
        ray_t = torch.as_tensor(batch_np["ray"], device=device, dtype=torch.long)[has_aux]
        comp_t = torch.as_tensor(batch_np["compass"], device=device, dtype=torch.float32)[has_aux]

        valid_ray = ray_t >= 0
        ray_loss = (
            F.cross_entropy(model.aux_ray(vis_a[valid_ray]), ray_t[valid_ray])
            if valid_ray.any()
            else torch.tensor(0.0, device=device)
        )

        pred_comp = model.aux_compass(vis_a)
        pres_t = (comp_t[:, :3] > 0.25).float()
        pres_loss = F.binary_cross_entropy_with_logits(pred_comp[:, :3], pres_t)
        sin_pred = torch.tanh(pred_comp[:, 3:6])
        sin_mask = (comp_t[:, :3] > 0.25).float()
        sin_loss = (F.smooth_l1_loss(sin_pred, comp_t[:, 3:6], reduction="none") * sin_mask).sum() / sin_mask.sum().clamp_min(1.0)
        aux_loss = ray_loss + pres_loss + sin_loss

    total = act_loss + 0.25 * mode_loss + 0.20 * aux_loss
    return total, {
        "loss": float(total.detach()),
        "act_loss": float(act_loss.detach()),
        "mode_loss": float(mode_loss.detach()),
        "aux_loss": float(aux_loss.detach()),
    }


@torch.no_grad()
def evaluate_val(model, dataset, val_ids, device):
    model.eval()
    total_ce = 0.0
    correct_total = 0
    per_cls_hit = np.zeros(model.num_actions, dtype=np.float64)
    per_cls_cnt = np.zeros(model.num_actions, dtype=np.float64)

    for chunk in np.array_split(val_ids, max(1, (len(val_ids) + 63) // 64)):
        b = dataset.batch(chunk)
        obs = to_tensors({k: b[k] for k in ("vec", "pov", "mask")}, device)
        labels = torch.as_tensor(b["labels"], device=device, dtype=torch.long)
        logits, _ = model(obs)
        total_ce += float(F.cross_entropy(logits, labels, reduction="sum").item())
        preds = logits.argmax(-1).cpu().numpy()
        hits = (preds == b["labels"])
        correct_total += int(hits.sum())
        np.add.at(per_cls_cnt, b["labels"], 1.0)
        np.add.at(per_cls_hit, b["labels"], hits.astype(np.float64))

    def _subset_acc(indices):
        idx = [i for i in indices if per_cls_cnt[i] >= 1]
        return float(np.mean([per_cls_hit[i] / per_cls_cnt[i] for i in idx])) if idx else 0.0

    elig = per_cls_cnt >= (1 if len(val_ids) < 128 else 5)
    macro_acc = float(np.mean(per_cls_hit[elig] / per_cls_cnt[elig])) if elig.any() else 0.0
    return {
        "val_loss": round(total_ce / max(len(val_ids), 1), 4),
        "acc": round(correct_total / max(len(val_ids), 1), 4),
        "macro_acc": round(macro_acc, 4),
        "hunt_eat_acc": round(_subset_acc(HUNT_EAT_ACTIONS), 4),
        "mine_torch_acc": round(_subset_acc(MINE_TORCH_ACTIONS), 4),
        "craft_acc": round(_subset_acc(CRAFT_ACTIONS), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--init", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--multi-head", action="store_true")
    parser.add_argument("--reroute-survive-day", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--samples-per-epoch", type=int, default=0)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)
    torch.manual_seed(20261130)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    train_ds = SkillDemos(args.data, holdout=False, reroute_survive_day=args.reroute_survive_day)
    try:
        val_ds = train_ds if args.smoke else SkillDemos(args.data, holdout=True, reroute_survive_day=args.reroute_survive_day)
    except ValueError:
        if not args.smoke: raise
        val_ds = train_ds

    if args.init is not None:
        model, _ = load_skill_checkpoint(args.init, device=args.device)
    else:
        model = SkillRouteActor(factored=True, multi_head=args.multi_head, hi_fovea=args.expanded, aux_feedback=args.expanded, expanded=args.expanded).to(args.device)

    if args.expanded:
        # Sample all schools of demonstrations but downweight back-to-back failed crafts.
        from mc_rl.macros import MACROS
        weights = train_ds.probability.copy()
        for start, end in zip(train_ds.starts, train_ds.starts[1:]):
            seq = train_ds.labels[start:end]
            same = np.flatnonzero(seq[1:] == seq[:-1]) + start + 1
            loop = [i for i in same if MACROS[train_ds.labels[i]] in ("place_torch", "craft_sword", "craft_pickaxe", "place_table", "seal_above")]
            weights[loop] *= 0.03
        weights[train_ds.ray == 2] *= 1.7
        train_ds.probability = weights / weights.sum()
        if args.device.startswith("cuda"):
            torch.backends.cudnn.allow_tf32 = True
            model.to(memory_format=torch.channels_last)
    val_ids = rng.choice(len(val_ds), size=min(3072, len(val_ds)), replace=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_score = -1e9
    t0 = time.monotonic()
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"train_samples": len(train_ds), "val_samples": len(val_ds), "params": n_params}), flush=True)

    with (args.run / "metrics.jsonl").open("w", encoding="utf-8") as log_f:
        for epoch in range(1, args.epochs + 1):
            model.train()
            sample_count = min(len(train_ds), 256) if args.smoke else args.samples_per_epoch or len(train_ds)
            ids = rng.choice(len(train_ds), size=sample_count, replace=True, p=train_ds.probability)
            n_batches = max(1, (len(ids) + args.batch_size - 1) // args.batch_size)
            sums = {"loss": 0.0, "act_loss": 0.0, "mode_loss": 0.0, "aux_loss": 0.0}

            from concurrent.futures import ThreadPoolExecutor
            chunks = iter(np.array_split(ids, n_batches))
            def prefetch():
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(train_ds.batch, next(chunks))
                    for chunk in chunks:
                        batch = future.result()
                        future = pool.submit(train_ds.batch, chunk)
                        yield batch
                    yield future.result()
            for b in prefetch():
                loss, parts = compute_bc_aux_loss(model, b, args.device, augment=args.augment)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                for k, v in parts.items():
                    sums[k] += v

            scheduler.step()
            val_metrics = evaluate_val(model, val_ds, val_ids, args.device)
            row = {
                "epoch": epoch,
                "elapsed_s": round(time.monotonic() - t0, 1),
                **{f"train_{k}": round(v / n_batches, 4) for k, v in sums.items()},
                **val_metrics,
            }
            line = json.dumps(row, ensure_ascii=False)
            print(line, flush=True)
            log_f.write(line + "\n")
            log_f.flush()

            score = (
                0.40 * val_metrics["macro_acc"]
                + 0.30 * val_metrics["hunt_eat_acc"]
                + 0.30 * val_metrics["mine_torch_acc"]
                - 0.05 * max(0.0, val_metrics["val_loss"] - 1.2)
            )
            save_skill_checkpoint(args.run / "last.pt", model, extra=row)
            if score > best_score:
                best_score = score
                save_skill_checkpoint(args.run / "best.pt", model, extra={**row, "select_score": round(score, 4)})


if __name__ == "__main__":
    main()
