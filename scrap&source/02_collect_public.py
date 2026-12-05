import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = ROOT_DIR / "data" / "bronze"
DICT_DIR = BRONZE_DIR / "dictionaries"
BRONZE_DIR.mkdir(parents=True, exist_ok=True)
DICT_DIR.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_to_file(url: str, dest: Path) -> Path:
    response = requests.get(url, timeout=60, allow_redirects=True)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return dest


def collect_kaggle_daily_tweets() -> dict:
    existing = BRONZE_DIR / "bronze_kaggle_chatgpt_daily_tweets.csv"
    if not existing.exists():
        zip_url = "https://www.kaggle.com/api/v1/datasets/download/edomingo/chatgpt-1000-daily-tweets"
        response = requests.get(zip_url, timeout=60, allow_redirects=True)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".csv"):
                    target = BRONZE_DIR / f"bronze_kaggle_{Path(name).name}"
                    target.write_bytes(zf.read(name))

    extracted = []
    for target in sorted(BRONZE_DIR.glob("bronze_kaggle_*.csv")):
        df = pd.read_csv(
            target,
            lineterminator="\n",
            dtype={"tweet_id": str, "user_id": str},
            low_memory=False,
        )
        extracted.append(
            {
                "file": target.name,
                "rows": len(df),
                "columns": list(df.columns),
                "file_bytes": target.stat().st_size,
                "sha256": file_sha256(target),
            }
        )
        print(f"Kaggle DailyTweets -> {target.name}: {len(df)} rows, cols={len(df.columns)}")
    return {"source": "Kaggle edomingo/chatgpt-1000-daily-tweets", "files": extracted}


def collect_mendeley_youtube_2024() -> dict:
    meta_resp = requests.get("https://data.mendeley.com/public-api/datasets/4vkdjfc4v2", timeout=30)
    meta_resp.raise_for_status()
    mdata = meta_resp.json()

    saved = []
    for f in mdata.get("files", []):
        fname = f.get("filename", "")
        dl_url = f.get("content_details", {}).get("download_url", "")
        if not dl_url or fname != "dataset_chatgpt_scrap.csv":
            continue
        target = BRONZE_DIR / "bronze_mendeley_youtube_2024.csv"
        if not target.exists():
            download_to_file(dl_url, target)
        # Single-column scraped CSV leaves internal commas unquoted while wrapping multiline cells in quotes.
        df = pd.read_csv(target, sep="\x01", quotechar='"', encoding="utf-8")
        saved.append(
            {
                "file": target.name,
                "doi": "10.17632/4vkdjfc4v2.2",
                "rows": len(df),
                "columns": list(df.columns),
                "file_bytes": target.stat().st_size,
                "sha256": file_sha256(target),
            }
        )
        print(f"Mendeley 2024 -> {target.name}: {len(df)} rows, cols={list(df.columns)}")
    return {"source": "Mendeley Data 10.17632/4vkdjfc4v2.2", "files": saved}


def collect_github_higher_ed_ai() -> dict:
    url = (
        "https://raw.githubusercontent.com/Happy-Syahrul-Ramadhan/"
        "Sentiment-Analysis-of-AI-Transformation-in-Indonesian-Higher-Education/"
        "main/data/data_ai.xlsx"
    )
    target = BRONZE_DIR / "bronze_github_indo_highered_ai.xlsx"
    download_to_file(url, target)
    df = pd.read_excel(target)
    print(f"GitHub HigherEd AI -> {target.name}: {len(df)} rows, cols={list(df.columns)}")
    return {
        "source": "GitHub Happy-Syahrul-Ramadhan (Indonesian Higher Education AI)",
        "file": target.name,
        "rows": len(df),
        "columns": list(df.columns),
        "file_bytes": target.stat().st_size,
        "sha256": file_sha256(target),
    }


def collect_indonesian_dictionaries() -> dict:
    slang_url = "https://raw.githubusercontent.com/louisowen6/NLP_bahasa_resources/master/combined_slang_words.txt"
    stop_url = "https://raw.githubusercontent.com/louisowen6/NLP_bahasa_resources/master/combined_stop_words.txt"
    slang_path = download_to_file(slang_url, DICT_DIR / "combined_slang_words.txt")
    stop_path = download_to_file(stop_url, DICT_DIR / "combined_stop_words.txt")
    print(f"Downloaded Indonesian slang & stopword dictionaries to {DICT_DIR}")
    return {
        "source": "GitHub louisowen6/NLP_bahasa_resources",
        "slang_sha256": file_sha256(slang_path),
        "stop_sha256": file_sha256(stop_path),
    }


def main() -> None:
    manifest = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [
            collect_kaggle_daily_tweets(),
            collect_mendeley_youtube_2024(),
            collect_github_higher_ed_ai(),
            collect_indonesian_dictionaries(),
        ],
    }
    (BRONZE_DIR / "bronze_public_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Completed public Bronze dataset collection.")


if __name__ == "__main__":
    main()
