"""Data ingestion, normalization and Parquet storage."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import pandas as pd

REQUIRED = {"doc_id", "title", "abstract"}

def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def load_documents(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif path.suffix.lower() in {".jsonl", ".ndjson"}:
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes obligatoires absentes : {sorted(missing)}")
    df = df.copy()
    df["doc_id"] = df["doc_id"].astype(str).str.strip()
    df["title"] = df["title"].map(clean_text)
    df["abstract"] = df["abstract"].map(clean_text)
    if "references" not in df.columns:
        df["references"] = ""
    df["references"] = df["references"].map(clean_text)
    df = df[df["doc_id"].ne("")].drop_duplicates("doc_id", keep="first")
    df["text"] = (df["title"] + ". " + df["abstract"]).str.strip()
    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError("Aucun document valide après nettoyage.")
    return df

def save_parquet(df: pd.DataFrame, output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = load_documents(args.input)
    save_parquet(df, args.output)
    print(f"Documents conservés : {len(df):,}")
    print(f"Parquet créé : {args.output}")
    print(f"Colonnes : {', '.join(df.columns)}")
    print("NOTE : vérifier que le corpus réel comporte au moins 100 000 documents.")

if __name__ == "__main__":
    main()
