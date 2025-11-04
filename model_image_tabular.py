# model_image_tabular.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from inspect_image_encoder import smart_load_checkpoint, pick_state_dict, filter_encoder_keys  

class TabularEncoderMLP(nn.Module):
    def __init__(self, input_dim, embed_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, embed_dim)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def build_image_encoder(embed_dim=512,
                        ckpt_path="/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3/checkpoints/b5-model-best-epoch-7.tar"):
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

    return model


class ImageTabularCLIP(nn.Module):
    def __init__(self, tab_input_dim=9, embed_dim=512):
        super().__init__()
        self.image_encoder = build_image_encoder(embed_dim)
        self.tabular_encoder = TabularEncoderMLP(tab_input_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * 4.6052)  # log(100)

    def forward(self, image, tabular):
        img_feat = self.image_encoder(image)
        tab_feat = self.tabular_encoder(tabular)
        img_feat = F.normalize(img_feat, dim=-1)
        tab_feat = F.normalize(tab_feat, dim=-1)
        return img_feat, tab_feat, self.logit_scale.exp()
