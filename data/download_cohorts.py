"""Download and standardize all 42 real cohorts into data/cohorts/."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.datasets import fetch_openml, load_breast_cancer, load_digits, load_wine

DATA_DIR = Path(__file__).resolve().parent
COHORTS_DIR = DATA_DIR / "cohorts"
MANIFEST_PATH = DATA_DIR / "manifest.json"

OPENML_IDS: dict[str, int] = {
    "arrhythmia": 5,
    "dermatology": 35,
    "ecoli": 39,
    "ionosphere": 59,
    "mol_promoters": 164,
    "chemo_taxane": 1085,
    "gcm_ramaswamy": 1106,
    "ap_breast_prostate": 1122,
    "ap_colon_lung": 1126,
    "ap_ovary_lung": 1140,
    "ap_ovary_kidney": 1149,
    "ap_prostate_ovary": 1152,
    "ap_prostate_lung": 1155,
    "ap_breast_kidney": 1158,
    "ap_lung_kidney": 1163,
    "lung_gse31210": 1412,
    "arcene": 1458,
    "parkinsons": 1488,
    "qsar_biodeg": 1494,
    "thyroid_ann": 40497,
    "mice_protein": 40966,
    "breast_vantveer": 45085,
    "cns_pomeroy": 45086,
    "colon_alon": 45087,
    "dlbcl_shipp": 45088,
    "gli": 45089,
    "leukemia_golub": 45090,
    "lung_bhattacharjee": 45093,
    "lymphoma3_alizadeh": 45094,
    "lymphoma9": 45095,
    "mll_armstrong": 45097,
    "ovarian": 45098,
    "prostate_singh": 45099,
    "smk": 45100,
    "srbct_khan": 45101,
}


def _save_cohort(cid: str, X: np.ndarray, y_raw: np.ndarray, source: str) -> dict[str, Any]:
    """Persist standardized features, integer labels, and metadata for one cohort."""
    _, y = np.unique(np.asarray(y_raw).astype(str), return_inverse=True)
    cdir = COHORTS_DIR / cid
    cdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])]).to_parquet(cdir / "features.parquet", index=False)
    pd.DataFrame({"sample_id": [f"{cid}_{i:04d}" for i in range(len(y))], "label_int": y.astype(np.int64)}).to_csv(
        cdir / "labels.csv", index=False
    )
    meta = {
        "dataset_id": cid,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "k_true": int(len(np.unique(y))),
        "source": source,
    }
    (cdir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _clean_frame(df_x: pd.DataFrame) -> np.ndarray:
    """Drop ID columns, one-hot encode categoricals, and median-impute numeric features."""
    # Remove sample identifier columns so they never act as spurious features
    for col in list(df_x.columns):
        if str(col).lower() in ("id", "id_ref", "sample_id", "patient_id"):
            df_x = df_x.drop(columns=[col])
    cat_cols = [c for c in df_x.columns if str(df_x[c].dtype) in ("category", "object", "string", "bool")]
    if cat_cols:
        df_x = pd.get_dummies(df_x, columns=cat_cols, drop_first=False, dtype=float)
    df_x = df_x.apply(pd.to_numeric, errors="coerce")
    df_x = df_x.fillna(df_x.median(axis=0).fillna(0.0))
    return df_x.to_numpy(dtype=np.float64)


def main() -> None:
    """Download missing sklearn/OpenML cohorts and update ``manifest.json``."""
    COHORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {}

    for cid, loader in [
        ("wine", load_wine),
        ("breast_cancer_wdbc", load_breast_cancer),
        ("digits_10c", load_digits),
    ]:
        if not (COHORTS_DIR / cid / "features.parquet").is_file():
            ds = loader()
            manifest[cid] = _save_cohort(cid, np.asarray(ds.data, dtype=np.float64), ds.target, "sklearn")

    for cid, did in OPENML_IDS.items():
        if (COHORTS_DIR / cid / "features.parquet").is_file():
            continue
        print(f"[FETCH] {cid} (OpenML {did})...", flush=True)
        with urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=30) as r:
            info = json.loads(r.read().decode("utf-8"))["data_set_description"]
        tcol = info.get("default_target_attribute", "class")
        if info.get("minio_url"):
            df = pd.read_parquet(info["minio_url"])
            tcol = tcol if tcol in df.columns else df.columns[-1]
            y_raw = df[tcol].to_numpy()
            X = _clean_frame(df.drop(columns=[tcol]))
        elif did == 1085:
            # OpenML 1085 (chemo_taxane) requires direct ARFF download when minio_url is absent
            with urllib.request.urlopen(info["url"], timeout=120) as r:
                raw_txt = r.read().decode("utf-8", errors="replace")
            data, _ = arff.loadarff(io.StringIO(raw_txt))
            df = pd.DataFrame(data)
            tcol = tcol if tcol in df.columns else df.columns[-1]
            y_raw = df[tcol].to_numpy()
            X = _clean_frame(df.drop(columns=[tcol]))
        else:
            ds = fetch_openml(data_id=did, as_frame=True, parser="auto")
            y_raw = np.asarray(ds.target)
            X = _clean_frame(ds.data.copy())
        manifest[cid] = _save_cohort(cid, X, y_raw, f"openml_{did}")

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Ready: {len(manifest)} cohorts in {COHORTS_DIR}")


if __name__ == "__main__":
    main()
