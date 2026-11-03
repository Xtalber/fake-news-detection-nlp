"""Data loader for Fake News Detection (Public Fake/Real News Dataset)."""
from pathlib import Path
import pandas as pd
import requests

URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    csv_path = base / "fake_or_real_news.csv"
    if not csv_path.exists():
        resp = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        resp.raise_for_status()
        csv_path.write_bytes(resp.content)
    df = pd.read_csv(csv_path)
    df["text_combined"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    df["label_num"] = df["label"].astype(str).str.upper().map(lambda x: 1 if x == "FAKE" else 0)
    return df[["text_combined", "label_num"]], "label_num"
