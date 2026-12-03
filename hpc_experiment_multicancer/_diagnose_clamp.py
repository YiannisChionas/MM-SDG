"""One-off diagnostic: how far outside [-1,1] does the raw stage-1 Karras
output actually go, before being fed (unclamped) into stage 2 as
conditioning? Not kept long-term."""
import torch
import pandas as pd

from data_utils_multicancer import (
    GeneExpressionNormalizer, BetaVAEPaper, RnaConditionedUnetMC,
    karras_sample, build_patch_expr_index,
)
from diffusers import DDPMScheduler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HEST_DIR = "/opt/storage/datasets/HEST"
VAE_CKPT = "/opt/storage/users/it219111/experiments/hest-vae-multicancer/vae_multicancer_best.pt"
STAGE1_CKPT = "/opt/storage/users/it219111/experiments/hest-rna-multicancer/checkpoint.pt"

vae_ckpt = torch.load(VAE_CKPT, map_location=device)
vae = BetaVAEPaper(
    input_dim=vae_ckpt["input_dim"], hidden1=vae_ckpt["hidden1"], hidden2=vae_ckpt["hidden2"],
    latent_dim=vae_ckpt["latent_dim"],
)
vae.load_state_dict(vae_ckpt["model_state_dict"])
vae.to(device).eval()
normalizer = GeneExpressionNormalizer.from_state_dict(vae_ckpt["normalizer"])

model1 = RnaConditionedUnetMC(vae, image_size=64).to(device)
ckpt1 = torch.load(STAGE1_CKPT, map_location=device)
model1.net.load_state_dict(ckpt1["ema_state_dict"])
model1.eval()
print(f"Loaded stage-1 checkpoint from step {ckpt1['step']} (EMA weights)", flush=True)

wsis_df = pd.read_csv(f"{HEST_DIR}/selected_wsis.csv")
wsi_to_code = dict(zip(wsis_df["id"], wsis_df["oncotree_code"]))
test_ids = vae_ckpt["test_sample_ids"]
index = build_patch_expr_index(HEST_DIR, test_ids, wsi_to_code, vae_ckpt["genes"])
print(f"Held-out pairs: {len(index)}", flush=True)

batch = index[:64]
exprs = torch.stack([
    torch.from_numpy(normalizer.transform(e).astype("float32")) for _fp, _idx, e, _code in batch
]).to(device)

ddpm_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
torch.manual_seed(0)
low_res = karras_sample(
    model1, ddpm_scheduler, exprs, 64, device,
    num_steps=32, rho=7, s_churn=80, s_tmin=0.05, s_tmax=50, s_noise=1.003,
)
print(f"low_res stats (raw, before clamp): min={low_res.min().item():.4f} "
      f"max={low_res.max().item():.4f} mean={low_res.mean().item():.4f} "
      f"std={low_res.std().item():.4f}", flush=True)
frac_out = ((low_res < -1) | (low_res > 1)).float().mean().item()
print(f"Fraction of pixels outside [-1,1]: {frac_out*100:.2f}%", flush=True)

clamped = low_res.clamp(-1, 1)
diff = (low_res - clamped).abs()
print(f"Mean abs difference from clamping: {diff.mean().item():.4f}, "
      f"max abs difference: {diff.max().item():.4f}", flush=True)
print("Diagnostic complete.", flush=True)
