import pathlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SEED = 42
DATA_DIR = pathlib.Path("data")
OUT_DIR = pathlib.Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PHYS_BOUNDS = {
    "age": (13, 50),
    "heart_rate": (40, 180),
    "systolic_bp": (60, 200),
    "diastolic_bp": (40, 130),
    "body_temp": (35.0, 42.0),
    "blood_sugar": (3.0, 20.0),
}


def _mask_implausible(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in PHYS_BOUNDS.items():
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    df.loc[df["systolic_bp"] <= df["diastolic_bp"],
           ["systolic_bp", "diastolic_bp"]] = np.nan
    return df


def _derive_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pulse_pressure"] = df["systolic_bp"] - df["diastolic_bp"]
    df["map"] = df["diastolic_bp"] + df["pulse_pressure"] / 3.0
    df["hr_map"] = df["heart_rate"] * df["map"]
    return df


def preprocess_physio():
    path = DATA_DIR / "dataset_physio" / "risk_data.csv"
    df = pd.read_csv(path)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df = _mask_implausible(df)
    dup_mask = df.duplicated(keep=False)
    group_ids = (df.duplicated(keep="first").astype(int).cumsum()
                 .where(dup_mask, other=np.arange(len(df)) + 10000))
    df = _derive_features(df)
    target_col = "risklevel" if "risklevel" in df.columns else df.columns[-1]
    df = df.rename(columns={target_col: "risk_label"})
    df["risk_label"] = df["risk_label"].str.lower().map(
        {"low risk": 0, "mid risk": 1, "high risk": 2})
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    idx_tr, idx_tmp = next(gss.split(df, groups=group_ids))
    df_train = df.iloc[idx_tr]
    df_tmp = df.iloc[idx_tmp]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    idx_val, idx_te = next(gss2.split(df_tmp, groups=group_ids.iloc[idx_tmp]))
    df_train.to_csv(OUT_DIR / "physio_train.csv", index=False)
    df_tmp.iloc[idx_val].to_csv(OUT_DIR / "physio_val.csv", index=False)
    df_tmp.iloc[idx_te].to_csv(OUT_DIR / "physio_test.csv", index=False)
    print(f"physio  {len(df_train):>5} train  {len(idx_val):>4} val  {len(idx_te):>4} test")


def preprocess_ext_val():
    path = DATA_DIR / "dataset_ext_val" / "risk_data.csv"
    if not path.exists():
        print("ext_val  not found — place CSV in data/dataset_ext_val/")
        return
    df = pd.read_csv(path)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df = _mask_implausible(df)
    df = _derive_features(df)
    n_test = int(len(df) * 0.25)
    df_train, df_test = train_test_split(df, test_size=n_test,
                                         random_state=SEED, stratify=df.iloc[:, -1])
    df_train.to_csv(OUT_DIR / "ext_val_train.csv", index=False)
    df_test.to_csv(OUT_DIR / "ext_val_test.csv", index=False)
    print(f"ext_val  {len(df_train):>5} train  {len(df_test):>4} test")


def preprocess_psych():
    path = DATA_DIR / "dataset_psych" / "screening_data.csv"
    if not path.exists():
        print("psych  not found — place CSV in data/dataset_psych/")
        return
    df = pd.read_csv(path)
    df = df[df["timepoint"] != "post_delivery"].copy()
    keep = ["participant_id", "age", "language", "pandemic_fear",
            "depression_scale", "anxiety_scale"]
    df = df[[c for c in keep if c in df.columns]]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    idx_tr, idx_tmp = next(gss.split(df, groups=df["participant_id"]))
    df_train = df.iloc[idx_tr]
    df_tmp = df.iloc[idx_tmp]
    idx_val, idx_te = train_test_split(range(len(df_tmp)), test_size=0.50,
                                       random_state=SEED)
    df_train.to_csv(OUT_DIR / "psych_train.csv", index=False)
    df_tmp.iloc[idx_val].to_csv(OUT_DIR / "psych_val.csv", index=False)
    df_tmp.iloc[idx_te].to_csv(OUT_DIR / "psych_test.csv", index=False)
    print(f"psych  {len(df_train):>5} train  {len(idx_val):>4} val  {len(idx_te):>4} test")


def preprocess_fulfilment():
    path = DATA_DIR / "dataset_fulfilment" / "requests.json"
    if not path.exists():
        print("fulfilment  not found — place JSON in data/dataset_fulfilment/")
        return
    df = pd.read_json(path)
    keep = ["request_text_edit_aware",
            "requester_account_age_in_days_at_request",
            "requester_number_of_posts_at_request",
            "requester_upvotes_minus_downvotes_at_request",
            "unix_timestamp_of_request",
            "requester_received_pizza"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df = df.rename(columns={"requester_received_pizza": "fulfilled",
                             "request_text_edit_aware": "request_text"})
    df = df.sort_values("unix_timestamp_of_request").reset_index(drop=True)
    n = len(df)
    n_te = int(n * 0.15)
    n_va = int(n * 0.15)
    df.iloc[:n - n_te - n_va].to_csv(OUT_DIR / "fulfilment_train.csv", index=False)
    df.iloc[n - n_te - n_va: n - n_te].to_csv(OUT_DIR / "fulfilment_val.csv", index=False)
    df.iloc[n - n_te:].to_csv(OUT_DIR / "fulfilment_test.csv", index=False)
    print(f"fulfilment  {n - n_te - n_va:>5} train  {n_va:>4} val  {n_te:>4} test")


if __name__ == "__main__":
    preprocess_physio()
    preprocess_ext_val()
    preprocess_psych()
    preprocess_fulfilment()
