# train_image_tabular.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
from data_preprocess_tabular import prepare_tabular_data
from model_image_tabular import ImageTabularCLIP
import numpy as np
from tqdm import tqdm
import psutil
import matplotlib.pyplot as plt

print(f"[debug] CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[debug] Device name: {torch.cuda.get_device_name(0)}")
    print(f"[debug] Device count: {torch.cuda.device_count()}")
else:
    print("[warn] CUDA not available — running on CPU.")

# === Dataset ===
class ImageTabularDataset(Dataset):
    def __init__(self, df, tab_cols, img_root):
        self.df = df.reset_index(drop=True)
        self.tab_cols = tab_cols
        self.img_root = img_root
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        # if not os.path.exists(img_path):
        #     print(f"[WARN] Missing: {img_path}")
        # 尝试打开图像
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                image = self.tf(img)
        except Exception as e:
            print(f"[WARN] Failed to load {img_path}: {e}")
            image = torch.zeros(3, 224, 224)  # 注意：这里直接返回tensor，不再传给 transform
        tab_values = pd.to_numeric(row[self.tab_cols], errors="coerce").fillna(0).values.astype(np.float32)
        tab = torch.from_numpy(tab_values)
        label = torch.tensor(row["label"], dtype=torch.long)
        return image, tab, label


# === 训练主函数 ===
def main():
    csv_path = "/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3/Embed_classification_diagnostic_data_wo_dup_folds_scc_clean.csv"
    img_root = "/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3_data/EMBED/cohort_1"

    # 数据准备
    train_df, val_df, test_df, tab_cols = prepare_tabular_data(csv_path)
    train_ds = ImageTabularDataset(train_df, tab_cols, img_root)
    val_ds = ImageTabularDataset(val_df, tab_cols, img_root)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=24, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, num_workers=24, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageTabularCLIP(tab_input_dim=len(tab_cols)).to(device)

    for param in model.image_encoder.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(
        list(model.tabular_encoder.parameters()) + [model.logit_scale],
        lr=1e-4
    )

    num_epochs = 20
    best_val_loss = float("inf")
    best_epoch = -1  # ✅ 新增
    save_dir = "./Baseline"
    os.makedirs(save_dir, exist_ok=True)

    # ✅ 新增：用于保存曲线
    train_losses, val_losses = [], []

    for epoch in range(num_epochs):
        # ======== 训练阶段 ========
        model.train()
        total_loss = 0
        for img, tab, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", ncols=100):
            img, tab = img.to(device), tab.to(device)
            img_f, tab_f, logit_scale = model(img, tab)
            labels = torch.arange(img.size(0), device=device)

            logits_i2t = logit_scale * img_f @ tab_f.T
            logits_t2i = logit_scale * tab_f @ img_f.T
            loss_i2t = F.cross_entropy(logits_i2t, labels)
            loss_t2i = F.cross_entropy(logits_t2i, labels)
            contrastive_loss = 0.75 * loss_i2t + 0.25 * loss_t2i
            reg_loss = 0.02 * tab_f.norm(dim=1).mean()
            loss = contrastive_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.logit_scale.data = torch.clamp(model.logit_scale.data, 0, 3.912)
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)  # ✅ 记录

        # ======== 验证阶段 ========
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for img, tab, _ in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", ncols=100):
                img, tab = img.to(device), tab.to(device)
                img_f, tab_f, logit_scale = model(img, tab)
                labels = torch.arange(img.size(0), device=device)

                logits_i2t = logit_scale * img_f @ tab_f.T
                logits_t2i = logit_scale * tab_f @ img_f.T
                loss_i2t = F.cross_entropy(logits_i2t, labels)
                loss_t2i = F.cross_entropy(logits_t2i, labels)
                contrastive_loss = 0.75 * loss_i2t + 0.25 * loss_t2i
                reg_loss = 0.02 * tab_f.norm(dim=1).mean()
                loss = contrastive_loss + reg_loss
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)  # ✅ 记录

        print(f"[Epoch {epoch+1}/{num_epochs}] Train loss: {avg_train_loss:.4f}, Val loss: {avg_val_loss:.4f}")
        print(f"[debug] logit_scale(exp)={model.logit_scale.exp().item():.2f}")
        print(f"[mem-check] GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB / CPU: {psutil.virtual_memory().percent:.1f}%")

        # ======== 保存模型 ========
        last_path = os.path.join(save_dir, "last_epoch.pt")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss
        }, last_path)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1  # ✅ 记录最优 epoch
            best_path = os.path.join(save_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"[info] New best model saved → {best_path} (val_loss={avg_val_loss:.4f})")

    # ======== 绘制损失曲线 ======== ✅
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train Loss", marker='o')
    plt.plot(val_losses, label="Val Loss", marker='x')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()
    print(f"[info] Saved loss curve → {os.path.join(save_dir, 'loss_curve.png')}")

    # ✅ 打印最优结果
    print(f"[done] Training complete. Best Val Loss = {best_val_loss:.4f} at epoch {best_epoch}")

if __name__ == "__main__":
    main()