"""Build eye-level ODIR-5K labels for the external test (no model, no scoring).

Reads the ODIR-5K *training* annotation spreadsheet and the training image folder and writes
  results/odir_eye_labels.csv      one row per eye image with a fixed label rule
  results/odir_keyword_counts.csv  every diagnostic keyword with the label it receives
  results/odir_label_audit.json    counts, missing files, conflicts with the patient-level N column

LABEL RULE (fixed before any model is run on ODIR; review odir_keyword_counts.csv, edit the
two sets below only if a keyword is clearly mis-assigned, and do it BEFORE running scoring):
  abnormal = 1   eye has at least one keyword that is not 'normal fundus' and not a quality note
  abnormal = 0   eye has 'normal fundus' and no other finding keyword
  excluded       eye has only quality notes, or no keywords (cannot be labelled)
  dr_eye   = 1   an abnormal eye with a (non-hypertensive, non-chorio) 'retinopathy' keyword
Secondary DR comparison later uses dr_eye == 1 versus abnormal == 0 (other diseases dropped).

Usage (from the project root, Windows or Linux):
  python screening_anomaly/prepare_odir_labels.py --xlsx "ODIR\\ODIR-5K_Training_Annotations(Updated)_V2.xlsx" --img_dir "ODIR\\images"
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

NORMAL = {"normal fundus"}
QUALITY_PREFIXES = (
    "low image quality", "image offset", "lens dust",
    "optic disk photographically invisible", "no fundus image",
    "anterior segment image",
)
SPLIT_RE = re.compile(r"[，,;；]+")
DR_RE = re.compile(r"(?<!chorio)retinopathy")
IMG_EXT = (".jpg", ".jpeg", ".png")


def norm_col(c):
    return re.sub(r"\s+", " ", str(c).strip().lower())


def find_col(cols, *cands):
    for cand in cands:
        for c in cols:
            if norm_col(c) == cand:
                return c
    raise ValueError(f"Missing column {cands} in {list(cols)}")


def split_keywords(s):
    if pd.isna(s):
        return []
    return [t.strip().lower() for t in SPLIT_RE.split(str(s)) if t.strip()]


def is_quality(tok):
    return tok.startswith(QUALITY_PREFIXES)


def eye_label(tokens):
    findings = [t for t in tokens if t not in NORMAL and not is_quality(t)]
    if findings:
        return 1, "abnormal"
    if any(t in NORMAL for t in tokens):
        return 0, "normal"
    return None, "excluded_quality_only" if tokens else "excluded_no_keywords"


def is_dr(tokens):
    return any(
        DR_RE.search(t) and "hypertensive" not in t and "myopia" not in t and "myopic" not in t
        for t in tokens
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, help="ODIR-5K training annotation .xlsx")
    ap.add_argument("--img_dir", required=True, help="folder with the ODIR-5K TRAINING images (subfolders ok)")
    ap.add_argument("--out", default="screening_anomaly/results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(args.xlsx)
    c_id = find_col(df.columns, "id")
    c_lf = find_col(df.columns, "left-fundus")
    c_rf = find_col(df.columns, "right-fundus")
    c_lk = find_col(df.columns, "left-diagnostic keywords")
    c_rk = find_col(df.columns, "right-diagnostic keywords")
    c_n = next((c for c in df.columns if norm_col(c) == "n"), None)

    files = {p.name.lower(): p for p in Path(args.img_dir).rglob("*") if p.suffix.lower() in IMG_EXT}
    print(f"Images found under {args.img_dir}: {len(files)}")

    rows = []
    for _, r in df.iterrows():
        for side, fcol, kcol in (("left", c_lf, c_lk), ("right", c_rf, c_rk)):
            fname = str(r[fcol]).strip()
            toks = split_keywords(r[kcol])
            lab, status = eye_label(toks)
            rows.append({
                "patient_id": str(r[c_id]).strip(), "filename": fname, "side": side,
                "keywords": "; ".join(toks), "abnormal": lab, "label_status": status,
                "dr_eye": int(lab == 1 and is_dr(toks)),
                "file_found": fname.lower() in files,
                "patient_N_flag": (int(r[c_n]) if c_n is not None and pd.notna(r[c_n]) else None),
            })
    lab = pd.DataFrame(rows)

    kw = {}
    for _, e in lab.iterrows():
        for t in (e["keywords"].split("; ") if e["keywords"] else []):
            kw[t] = kw.get(t, 0) + 1
    kw_rows = [{
        "keyword": t, "n_eyes": n,
        "treated_as": "normal" if t in NORMAL else ("quality_note" if is_quality(t) else "finding"),
        "counts_as_DR": is_dr([t]),
    } for t, n in sorted(kw.items(), key=lambda x: -x[1])]
    pd.DataFrame(kw_rows).to_csv(out / "odir_keyword_counts.csv", index=False)

    usable = lab[lab["abnormal"].notna() & lab["file_found"]]
    n_flag = lab[lab["patient_N_flag"] == 1]
    audit = {
        "patients_in_xlsx": int(df[c_id].nunique()),
        "eye_rows": int(len(lab)),
        "image_files_in_folder": len(files),
        "eye_rows_with_file": int(lab["file_found"].sum()),
        "eye_rows_missing_file": int((~lab["file_found"]).sum()),
        "duplicate_filenames_in_xlsx": int(lab["filename"].duplicated().sum()),
        "label_status_counts": lab["label_status"].value_counts().to_dict(),
        "usable_eyes": int(len(usable)),
        "usable_patients": int(usable["patient_id"].nunique()),
        "abnormal_eyes": int((usable["abnormal"] == 1).sum()),
        "normal_eyes": int((usable["abnormal"] == 0).sum()),
        "abnormal_prevalence": float(usable["abnormal"].mean()) if len(usable) else None,
        "dr_eyes": int(((usable["dr_eye"] == 1)).sum()),
        "conflict_patientN1_but_eye_abnormal": int((n_flag["abnormal"] == 1).sum()),
        "note": "Review odir_keyword_counts.csv before running run_external_odir.py.",
    }
    lab.to_csv(out / "odir_eye_labels.csv", index=False)
    (out / "odir_label_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"\nWrote {out/'odir_eye_labels.csv'}, {out/'odir_keyword_counts.csv'}, {out/'odir_label_audit.json'}")


if __name__ == "__main__":
    main()
