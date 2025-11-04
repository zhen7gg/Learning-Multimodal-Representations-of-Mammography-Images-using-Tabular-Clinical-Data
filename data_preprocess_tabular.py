# data_preprocess_tabular.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
import os

def prepare_tabular_data(csv_path):
    """
    准备用于 Image + Tabular CLIP 训练的结构化数据。
    保留 total_L_find / total_R_find，不做平均，也不再加入 laterality_code。
    """

    # -----------------------------
    # 1. 读取 CSV
    # -----------------------------
    df = pd.read_csv(csv_path)
    print(f"[info] Loaded CSV with {len(df)} rows")

    # -----------------------------
    # 2. 自动编码人种和视角
    # -----------------------------
    eth_le = LabelEncoder()
    df["ETHNICITY_code"] = eth_le.fit_transform(df["ETHNICITY_DESC"].astype(str))
    print(f"[info] ETHNICITY_DESC classes: {list(eth_le.classes_)}")

    view_le = LabelEncoder()
    df["ViewPosition_code"] = view_le.fit_transform(df["ViewPosition"].astype(str))
    print(f"[info] ViewPosition classes: {list(view_le.classes_)}")

    # -----------------------------
    # 3. 保留的 tabular 特征列
    # -----------------------------
    # tabular_cols = [
    #     "BIRADS",
    #     "mass",
    #     "asymmetry",
    #     "calc",
    #     "tissueden",
    #     "total_L_find",
    #     "total_R_find",
    #     "ETHNICITY_code",
    #     "ViewPosition_code",
    #     "cancer" 
    # ]
    tabular_cols = [
        "BIRADS",
        "mass",
        "asymmetry",
        "calc",
        "arch_distortion",
        "cancer" 
    ]
    
    # 统一将所有 tabular 特征转为数值
    for c in tabular_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 用 0 填充所有 NaN（可选）
    df[tabular_cols] = df[tabular_cols].fillna(0)

    # -----------------------------
    # 4. 路径与标签
    # -----------------------------
    df["image_path"] = df["anon_dicom_path"].astype(str)
    df["label"] = df["cancer"].astype(int)

    # -----------------------------
    # 5. fold 划分
    # -----------------------------
    train_df = df[df["fold"].isin([2, 3])].reset_index(drop=True)
    val_df = df[df["fold"] == 1].reset_index(drop=True)
    test_df = df[df["fold"] == 0].reset_index(drop=True)

    print(f"[info] Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # -----------------------------
    # 6. 可选：路径存在性检查
    # -----------------------------
    # miss_train = sum(not os.path.exists(p) for p in train_df["image_path"])
    # miss_val = sum(not os.path.exists(p) for p in val_df["image_path"])
    # miss_test = sum(not os.path.exists(p) for p in test_df["image_path"])
    # print(f"[check] Missing files - train:{miss_train}, val:{miss_val}, test:{miss_test}")

    return train_df, val_df, test_df, tabular_cols
