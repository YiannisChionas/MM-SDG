"""Diagnostic: teacher-forced Stage-2-only sampling. Conditions Stage 2 on
the SAME ground-truth-downsampled-and-blurred low-res input it was trained
on (via data_utils_multicancer.make_blurred_lowres_condition applied to the
REAL high-res image), instead of actual Stage-1 generated output.

Stage 1 is never loaded/run here. Comparing FID from this script's output
against sample_rna_sr_mc.py's (real end-to-end cascade) output isolates
whether Stage 2 itself is the bottleneck, or whether the gap is a
train/inference distribution-shift from Stage 1's imperfect output being
fed into Stage 2 at real inference time.

Resumable: counts existing .png files and only generates the remainder.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from diffusers import DDPMScheduler
from PIL import Image

from data_utils_multicancer import (
    GeneExpressionNormalizer, BetaVAEPaper, RnaSRConditionedUnetMC,
    karras_sample_sr, build_patch_expr_index, make_blurred_lowres_condition,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hest-dir", type=str, required=True)
    parser.add_argument("--selected-wsis-csv", type=str, required=True)
    parser.add_argument("--vae-checkpoint", type=str, required=True)
    parser.add_argument("--stage2-checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True,
                         help="Will contain real/ and synthetic/ subfolders with matching filenames")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--low-res-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--blur-kernel-size", type=int, default=9)
    parser.add_argument("--blur-sigma", type=float, default=3.0)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--rho", type=float, default=7)
    parser.add_argument("--s-churn", type=float, default=80)
    parser.add_argument("--s-tmin", type=float, default=0.05)
    parser.add_argument("--s-tmax", type=float, default=50)
    parser.add_argument("--s-noise", type=float, default=1.003)
    parser.add_argument("--weights", choices=["ema", "raw"], default="ema")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, flush=True)

    vae_ckpt = torch.load(args.vae_checkpoint, map_location=device)
    vae = BetaVAEPaper(
        input_dim=vae_ckpt["input_dim"], hidden1=vae_ckpt["hidden1"], hidden2=vae_ckpt["hidden2"],
        latent_dim=vae_ckpt["latent_dim"],
    )
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.to(device).eval()
    normalizer = GeneExpressionNormalizer.from_state_dict(vae_ckpt["normalizer"])

    state_key = "ema_state_dict" if args.weights == "ema" else "model_state_dict"

    model2 = RnaSRConditionedUnetMC(vae, image_size=args.image_size).to(device)
    ckpt2 = torch.load(args.stage2_checkpoint, map_location=device)
    model2.net.load_state_dict(ckpt2[state_key])
    model2.eval()
    print(f"Loaded stage-2 checkpoint from step {ckpt2['step']} ({args.weights} weights)", flush=True)

    wsis_df = pd.read_csv(args.selected_wsis_csv)
    wsi_to_code = dict(zip(wsis_df["id"], wsis_df["oncotree_code"]))
    test_ids = vae_ckpt["test_sample_ids"]
    print(f"Held-out test WSIs: {test_ids}", flush=True)

    index = build_patch_expr_index(args.hest_dir, test_ids, wsi_to_code, vae_ckpt["genes"])
    print(f"Total held-out (image, expression) pairs: {len(index)}", flush=True)
    if len(index) > args.max_samples:
        rng = torch.Generator().manual_seed(args.seed)
        perm = torch.randperm(len(index), generator=rng)[: args.max_samples].tolist()
        index = [index[i] for i in perm]
    print(f"Using {len(index)} held-out spots for paired generation", flush=True)

    out_dir = Path(args.output_dir)
    real_dir = out_dir / "real"
    synth_dir = out_dir / "synthetic"
    real_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)

    ddpm_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
    print(f"Teacher-forced: low-res conditioning built from REAL images (no stage 1). "
          f"Karras et al. stochastic sampler: {args.num_steps} steps, rho={args.rho}, "
          f"S_churn={args.s_churn}, S_tmin={args.s_tmin}, S_tmax={args.s_tmax}, "
          f"S_noise={args.s_noise}", flush=True)

    n_done = len(list(synth_dir.glob("*.png")))
    if n_done >= len(index):
        print(f"Already generated {n_done} >= {len(index)} samples. Nothing to do.", flush=True)
        return
    print(f"Resuming from sample {n_done}", flush=True)

    _h5_cache = {}

    def read_real_image(fp, local_idx):
        f = _h5_cache.get(fp)
        if f is None:
            f = h5py.File(fp, "r")
            _h5_cache[fp] = f
        return f["img"][local_idx]

    remaining = index[n_done:]
    pos = 0
    while pos < len(remaining):
        batch = remaining[pos: pos + args.batch_size]
        bs = len(batch)

        exprs = torch.stack([
            torch.from_numpy(normalizer.transform(e).astype("float32")) for _, _, e, _code in batch
        ]).to(device)

        real_imgs_np = [read_real_image(fp, local_idx) for fp, local_idx, _expr, _code in batch]
        high_res = torch.stack([
            torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 127.5 - 1.0 for img in real_imgs_np
        ]).to(device)

        low_res_cond = make_blurred_lowres_condition(
            high_res, args.low_res_size, args.blur_kernel_size, args.blur_sigma,
        )

        gen_high_res = karras_sample_sr(
            model2, ddpm_scheduler, low_res_cond, exprs, args.image_size, device,
            num_steps=args.num_steps, rho=args.rho, s_churn=args.s_churn,
            s_tmin=args.s_tmin, s_tmax=args.s_tmax, s_noise=args.s_noise,
        )
        synth_imgs = ((gen_high_res.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

        for i, img in enumerate(real_imgs_np):
            idx = n_done + pos + i
            Image.fromarray(img).resize((args.image_size, args.image_size), Image.BILINEAR).save(
                real_dir / f"{idx:05d}.png"
            )
            Image.fromarray(synth_imgs[i]).save(synth_dir / f"{idx:05d}.png")

        pos += bs
        print(f"  {n_done + pos}/{len(index)}", flush=True)

    for f in _h5_cache.values():
        f.close()

    print("Teacher-forced sampling complete.", flush=True)


if __name__ == "__main__":
    main()
