import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = ROOT_DIR / "data" / "bronze"
BRONZE_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT_DIR / ".env")
API_KEY = os.environ.get("YOUTUBE_API_KEY", "").strip()
HASH_SALT = os.environ.get("PII_HASH_SALT", "telematika_default_salt").strip()

# Selected Indonesian AI discourse videos balanced across career, IT, and education angles.
TARGET_VIDEOS = [
    {"video_id": "SHCSNArPIOs", "segment": "Karier_Ekonomi", "max_comments": 450},
    {"video_id": "DdGNoBp3p8s", "segment": "Karier_Ekonomi", "max_comments": 450},
    {"video_id": "ozS2sf2H4KE", "segment": "Karier_Ekonomi", "max_comments": 450},
    {"video_id": "wKMWCcPmFV0", "segment": "Programmer_IT", "max_comments": 450},
    {"video_id": "RzNVQBfJi-A", "segment": "Programmer_IT", "max_comments": 450},
    {"video_id": "HRDm-z_J3iU", "segment": "Pendidikan", "max_comments": 450},
    {"video_id": "9H8yqvCY4vk", "segment": "Pendidikan", "max_comments": 450},
    {"video_id": "UUTaymXAtqU", "segment": "Pendidikan", "max_comments": 450},
]


def hash_pii(raw_value: str) -> str:
    """Hash account identifiers with a local salt to satisfy UU PDP cross-border privacy rules."""
    if not raw_value:
        return ""
    digest = hashlib.sha256(f"{HASH_SALT}:{raw_value}".encode("utf-8")).hexdigest()
    return digest[:16]


def fetch_video_metadata(video_ids: list[str]) -> dict[str, dict]:
    response = requests.get(
        "https://www.googleapis.com/youtube/v3/videos",
        params={"part": "snippet,statistics", "id": ",".join(video_ids), "key": API_KEY},
        timeout=20,
    )
    response.raise_for_status()
    metadata = {}
    for item in response.json().get("items", []):
        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        metadata[item["id"]] = {
            "video_title": snippet.get("title", ""),
            "channel_title": snippet.get("channelTitle", ""),
            "video_published_at": snippet.get("publishedAt", ""),
            "video_view_count": int(stats.get("viewCount", 0)),
            "video_comment_count": int(stats.get("commentCount", 0)),
        }
    return metadata


def fetch_video_comments(video_id: str, segment: str, meta: dict, max_comments: int) -> list[dict]:
    rows = []
    page_token = None
    while len(rows) < max_comments:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(100, max_comments - len(rows)),
            "order": "time",
            "textFormat": "plainText",
            "key": API_KEY,
        }
        if page_token:
            params["pageToken"] = page_token

        response = requests.get(
            "https://www.googleapis.com/youtube/v3/commentThreads",
            params=params,
            timeout=20,
        )
        if response.status_code == 403 and "commentsDisabled" in response.text:
            break
        response.raise_for_status()
        payload = response.json()

        for item in payload.get("items", []):
            top = item["snippet"]["topLevelComment"]
            top_sn = top["snippet"]
            channel_id = top_sn.get("authorChannelId", {}).get("value", "") or top_sn.get("authorDisplayName", "")
            rows.append(
                {
                    "comment_id": top["id"],
                    "video_id": video_id,
                    "segment": segment,
                    "channel_title": meta.get("channel_title", ""),
                    "video_title": meta.get("video_title", ""),
                    "video_published_at": meta.get("video_published_at", ""),
                    "author_hash": hash_pii(channel_id),
                    "text_original": top_sn.get("textOriginal", ""),
                    "published_at": top_sn.get("publishedAt", ""),
                    "updated_at": top_sn.get("updatedAt", ""),
                    "like_count": int(top_sn.get("likeCount", 0)),
                    "reply_count": int(item["snippet"].get("totalReplyCount", 0)),
                    "collected_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )

        page_token = payload.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.15)
    return rows


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY tidak ditemukan pada berkas .env.")

    video_ids = [v["video_id"] for v in TARGET_VIDEOS]
    meta_map = fetch_video_metadata(video_ids)

    all_rows = []
    per_video_summary = []
    for entry in TARGET_VIDEOS:
        vid = entry["video_id"]
        meta = meta_map.get(vid, {})
        comments = fetch_video_comments(vid, entry["segment"], meta, entry["max_comments"])
        all_rows.extend(comments)
        per_video_summary.append(
            {
                "video_id": vid,
                "segment": entry["segment"],
                "channel_title": meta.get("channel_title", ""),
                "video_title": meta.get("video_title", ""),
                "api_total_comments": meta.get("video_comment_count", 0),
                "fetched_top_level_comments": len(comments),
            }
        )
        print(f"Fetched {len(comments):>4} comments | [{entry['segment']}] {meta.get('channel_title', vid)}")

    df = pd.DataFrame(all_rows)
    out_csv = BRONZE_DIR / "bronze_youtube_indonesia.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")

    manifest = {
        "source": "YouTube Data API v3 (commentThreads)",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(df),
        "file_bytes": out_csv.stat().st_size,
        "sha256": file_sha256(out_csv),
        "videos": per_video_summary,
    }
    (BRONZE_DIR / "bronze_youtube_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved Bronze YouTube dataset: {out_csv} ({len(df)} rows, {out_csv.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
