import pandas as pd

csv_path = "/projectnb/ec500kb/projects/Fall_2025_Projects/Project_3/Embed_classification_diagnostic_data_wo_dup_folds_scc_clean.csv"
df = pd.read_csv(csv_path)

tabular_cols = [
    "BIRADS", "mass", "asymmetry", "calc",
    "tissueden", "total_L_find", "total_R_find",
    "ETHNICITY_DESC", "ViewPosition"
]

for col in tabular_cols:
    bad_rows = df[pd.to_numeric(df[col], errors='coerce').isna()]
    if len(bad_rows) > 0:
        print(f"[!] Column {col} has {len(bad_rows)} invalid values:")
        print(bad_rows[col].unique()[:10])
