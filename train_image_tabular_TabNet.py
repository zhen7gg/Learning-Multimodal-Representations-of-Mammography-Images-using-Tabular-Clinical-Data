# train_image_tabular.py
import os
import psutil
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision.models import EfficientNet_B5_Weights

# --- NEW: for plotting ---
import matplotlib
matplotlib.use("Agg")  # important for headless environments (SCC)
import matplotlib.pyplot as plt
# -------------------------

from data_preprocess_tabular_new import prepare_tabular_data
from model_image_tabular_TabNet import ImageTabularCLIP

print(f"[debug] CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[debug] Device name: {torch.cuda.get_device_name(0)}")
    print(f"[debug] Device count: {torch.cuda.device_count()}")
else:
    print("[warn] CUDA not available — running on CPU.")

torch.backends.cudnn.benchmark = True  # speed up fixed-size convs

# === Dataset ===
class ImageTabularDataset(Dataset):
    def __init__(self, df, tab_cols):
        self.df = df.reset_index(drop=True)
        self.tab_cols = tab_cols
        self.tf = EfficientNet_B5_Weights.IMAGENET1K_V1.transforms()  # 456 + norm

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                image = self.tf(img)
        except Exception as e:
            print(f"[WARN] Failed to load {img_path}: {e}")
            # fallback must be 456x456 to match B5 transforms
            image = torch.zeros(3, 456, 456, dtype=torch.float32)

        tab_values = pd.to_numeric(row[self.tab_cols], errors="coerce").fillna(0).values.astype(np.float32)
        tab = torch.from_numpy(tab_values)
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return image, tab, label


def main():
    csv_path = "/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3/Embed_classification_diagnostic_data_wo_dup_folds_scc_clean.csv"

    # -------- Data --------
    train_df, val_df, test_df, tab_cols = prepare_tabular_data(csv_path)
    # Exclude label from tabular inputs during contrastive pretraining
    if "cancer" in tab_cols:
        tab_cols = [c for c in tab_cols if c != "cancer"]
    print(f"[info] Using tabular cols (contrastive): {tab_cols}")

    train_ds = ImageTabularDataset(train_df, tab_cols)
    val_ds   = ImageTabularDataset(val_df,   tab_cols)

    temperature = 0.07

    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True,
        num_workers=8, pin_memory=True, persistent_workers=False
    )
    val_loader   = DataLoader(
        val_ds, batch_size=64, shuffle=False,
        num_workers=8, pin_memory=True, persistent_workers=False
    )

    # -------- Model --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Using device: {device}")

    model = ImageTabularCLIP(
        tab_input_dim=len(tab_cols),
        embed_dim=512,
        freeze_image_backbone=True,  # freeze backbone; classifier head remains trainable
    ).to(device)

    # Minimal TabNet fix: ensure internal matrix is on the batch device each forward
    def _tabnet_fix(mod, inputs):
        x = inputs[0]
        enc = getattr(mod, "encoder", None)
        if enc is not None and hasattr(enc, "group_attention_matrix"):
            gam = enc.group_attention_matrix
            if torch.is_tensor(gam) and gam.device != x.device:
                enc.group_attention_matrix = gam.to(x.device)
    model.tabular_encoder.backbone.register_forward_pre_hook(_tabnet_fix)

    # Train tabular tower + image classifier head + logit_scale
    params = (
        list(model.tabular_encoder.parameters())
        + list(model.image_encoder.classifier.parameters())
        + [model.logit_scale]
    )
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)

    num_epochs = 20
    best_val_loss = float("inf")
    save_dir = "./Baseline_TabNet"
    os.makedirs(save_dir, exist_ok=True)

    # --- NEW: to record losses ---
    train_losses = []
    val_losses = []
    # -----------------------------

    for epoch in range(num_epochs):
        # ---- Train ----
        model.train()
        total_loss = 0.0
        for img, tab, _ in tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", ncols=100
        ):
            img = img.to(device, non_blocking=True)
            tab = tab.to(device, non_blocking=True, dtype=torch.float32)

            img_f, tab_f, logit_scale = model(img, tab)   # logit_scale is already exp()!
            labels = torch.arange(img.size(0), device=device)

            logits_i2t = (img_f @ tab_f.T) / temperature * logit_scale
            logits_t2i = (tab_f @ img_f.T) / temperature * logit_scale

            loss_i2t = F.cross_entropy(logits_i2t, labels)
            loss_t2i = F.cross_entropy(logits_t2i, labels)
            loss = 0.5 * (loss_i2t + loss_t2i) + 0.02 * tab_f.norm(dim=1).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.tabular_encoder.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                model.logit_scale.clamp_(0, 2.6592)  # ln(1)..ln(100)

            total_loss += loss.item()

        avg_train_loss = total_loss / max(1, len(train_loader))
        train_losses.append(avg_train_loss)  # --- NEW ---
        print(f"[Epoch {epoch+1}/{num_epochs}] Train loss: {avg_train_loss:.4f}")

        # ---- Val ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for img, tab, _ in tqdm(
                val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", ncols=100
            ):
                img = img.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True, dtype=torch.float32)

                img_f, tab_f, logit_scale = model(img, tab)   # exp() already applied
                labels = torch.arange(img.size(0), device=device)

                logits_i2t = (img_f @ tab_f.T) / temperature * logit_scale
                logits_t2i = (tab_f @ img_f.T) / temperature * logit_scale

                loss_i2t = F.cross_entropy(logits_i2t, labels)
                loss_t2i = F.cross_entropy(logits_t2i, labels)
                loss = 0.5 * (loss_i2t + loss_t2i) + 0.02 * tab_f.norm(dim=1).mean()
                val_loss += loss.item()

        avg_val_loss = val_loss / max(1, len(val_loader))
        val_losses.append(avg_val_loss)  # --- NEW ---
        print(f"[Epoch {epoch+1}/{num_epochs}] Val loss: {avg_val_loss:.4f}")
        print(f"[mem-check] GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB / CPU: {psutil.virtual_memory().percent:.1f}%")

        # ---- Save ----
        last_path = os.path.join(save_dir, "last_epoch.pt")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "tab_cols": tab_cols,
            },
            last_path,
        )
        print(f"[info] Saved last checkpoint → {last_path}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(save_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"[info] New best model saved → {best_path} (val_loss={avg_val_loss:.4f})")

    # ---- NEW: plot and save curve ----
    epochs = np.arange(1, num_epochs + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_losses, label="train loss")
    plt.plot(epochs, val_losses, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Image+Tabular Contrastive Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    out_path = os.path.join(save_dir, "loss_curve.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"[done] Training complete. Saved loss curve → {out_path}")
    # ------------------------------


if __name__ == "__main__":
    main()
