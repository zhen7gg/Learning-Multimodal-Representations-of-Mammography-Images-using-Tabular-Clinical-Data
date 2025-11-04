# model_image_tabular_TabNet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from pytorch_tabnet.tab_network import TabNetNoEmbeddings
from inspect_image_encoder import smart_load_checkpoint, pick_state_dict, filter_encoder_keys

# ---- TabNet tabular encoder ----
class TabularEncoderTabNet(nn.Module):
    """TabNet encoder that outputs an L2-normalized embedding for contrastive learning."""
    def __init__(self, input_dim, embed_dim=512):
        super().__init__()
        self.backbone = TabNetNoEmbeddings(
            input_dim=input_dim,
            output_dim=embed_dim,
            n_d=embed_dim,
            n_a=embed_dim,
            n_steps=4,
            gamma=1.5,
            n_independent=2,
            n_shared=2,
            virtual_batch_size=128,
            momentum=0.02,
            mask_type="sparsemax"
        )
        self.proj = nn.Identity()

    def forward(self, x):
        out = self.backbone(x)
        # Some versions return (output, mask_loss), so pick the first tensor
        if isinstance(out, (tuple, list)):
            out = out[0]
        return F.normalize(out, dim=-1)


def build_image_encoder(embed_dim=512,
                        ckpt_path="/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3/checkpoints/b5-model-best-epoch-7.tar",
                        freeze_backbone=True):
    """
    构建 EfficientNet-B5 图像编码器并从指定 checkpoint 加载权重
    """
    # 建立 EfficientNet-B5 架构
    model = models.efficientnet_b5(weights=None)
    model.classifier = nn.Sequential(
        nn.Linear(model.classifier[1].in_features, embed_dim)
    )

    # 加载保存的 .tar checkpoint
    print(f"[info] Loading pretrained image encoder from {ckpt_path}")
    try:
        ckpt = smart_load_checkpoint(ckpt_path)
        state = pick_state_dict(ckpt)
        enc_state, used_pref = filter_encoder_keys(state)

        missing, unexpected = model.load_state_dict(enc_state, strict=False)
        print(f"[info] Loaded encoder with {len(enc_state)} params (prefix: {used_pref or '<none>'})")
        print(f"[info] Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")
    except Exception as e:
        print(f"[warn] Could not load custom checkpoint: {e}")
        print("[info] Falling back to ImageNet pretrained EfficientNet-B5")
        model = models.efficientnet_b5(weights='IMAGENET1K_V1')
        model.classifier = nn.Sequential(
            nn.Linear(model.classifier[1].in_features, embed_dim)
        )

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        # keep final linear trainable? usually no for strict freeze; set True to fine-tune projection only
        for p in model.classifier.parameters():
            p.requires_grad = True
        print("[info] Image backbone frozen; classifier head trainable")

    return model


# ---- CLIP-style dual encoder ----
class ImageTabularCLIP(nn.Module):
    """CLIP-style model where image encoder is EfficientNet-B5 and tabular encoder is TabNet (or MLP)."""
    def __init__(self,
                 tab_input_dim=9,
                 embed_dim=512,
                 use_tabnet=True,
                 img_ckpt="/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3/checkpoints/b5-model-best-epoch-7.tar",
                 freeze_image_backbone=True):
        super().__init__()
        self.image_encoder = build_image_encoder(embed_dim, img_ckpt, freeze_backbone=freeze_image_backbone)
        self.tabular_encoder = TabularEncoderTabNet(tab_input_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.6592)) # ln(1/0.07)

    def forward(self, image, tabular):
        img_feat = self.image_encoder(image)
        tab_feat = self.tabular_encoder(tabular)
        img_feat = F.normalize(img_feat, dim=-1)
        tab_feat = F.normalize(tab_feat, dim=-1)
        return img_feat, tab_feat, self.logit_scale.exp()
