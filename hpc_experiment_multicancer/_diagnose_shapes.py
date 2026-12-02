"""One-off diagnostic: confirm stage-2 tensors actually flow at 256x256
with correctly-shaped conditioning. Not kept long-term."""
import torch

from data_utils_multicancer import (
    build_patch_expr_index_sr, GeneExpressionNormalizer,
    HestMultiCancerPatchPairDataset, BetaVAEPaper, RnaSRConditionedUnetMC,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HEST_DIR = "/opt/storage/datasets/HEST"
VAE_CKPT = "/opt/storage/users/it219111/experiments/hest-vae-multicancer/vae_multicancer_best.pt"

vae_ckpt = torch.load(VAE_CKPT, map_location=device)
vae = BetaVAEPaper(
    input_dim=vae_ckpt["input_dim"], hidden1=vae_ckpt["hidden1"], hidden2=vae_ckpt["hidden2"],
    latent_dim=vae_ckpt["latent_dim"],
)
vae.load_state_dict(vae_ckpt["model_state_dict"])
vae.to(device).eval()
normalizer = GeneExpressionNormalizer.from_state_dict(vae_ckpt["normalizer"])

import pandas as pd
wsis_df = pd.read_csv(f"{HEST_DIR}/selected_wsis.csv")
wsi_to_code = dict(zip(wsis_df["id"], wsis_df["oncotree_code"]))
fit_ids = vae_ckpt["fit_sample_ids"][:2]  # just enough for one batch

index = build_patch_expr_index_sr(HEST_DIR, fit_ids, wsi_to_code, vae_ckpt["genes"])
print(f"index size: {len(index)}", flush=True)

ds = HestMultiCancerPatchPairDataset(index, normalizer, image_size=256, low_res_size=64)
low_res_cond, high_res, expr_z, code = ds[0]
print(f"low_res_cond.shape = {low_res_cond.shape}", flush=True)
print(f"high_res.shape = {high_res.shape}", flush=True)
print(f"expr_z.shape = {expr_z.shape}, code = {code}", flush=True)

model = RnaSRConditionedUnetMC(vae, image_size=256).to(device)
n_params = sum(p.numel() for p in model.net.parameters())
print(f"Stage-2 trainable params (model.net): {n_params:,}", flush=True)

batch_lr = low_res_cond.unsqueeze(0).to(device)
batch_hr = high_res.unsqueeze(0).to(device)
batch_expr = expr_z.unsqueeze(0).to(device)
t = torch.tensor([500], device=device).long()
with torch.no_grad():
    out = model(batch_hr, batch_lr, t, batch_expr)
print(f"model output shape: {out.shape}", flush=True)
print("Diagnostic complete.", flush=True)
