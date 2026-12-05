import hashlib
import html
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = ROOT_DIR / "data" / "bronze"
SILVER_DIR = ROOT_DIR / "data" / "silver"
SILVER_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT_DIR / ".env")
HASH_SALT = os.environ.get("PII_HASH_SALT", "telematika_default_salt").strip()

CHATGPT_LAUNCH_UTC = pd.Timestamp("2022-11-30T00:00:00Z")

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+62|62|08)[0-9\-\s]{7,13}(?!\d)")
NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")

# Match commercial spam sellers and obfuscated gambling promos while sparing user policy criticism of "judol".
SPAM_PROMO_RE = re.compile(
    r"(?:"
    r"(?:chatgpt|perplexity|canva|netflix|spotify)\s*(?:prem|pro)\w*\s*(?:murce|murah|garansi|ready|sharing)|"
    r"premium\s*accounts?\b.*\b(?:netflix|grammarly|canva|turnitin|chatgpt)|"
    r"akun\s*prem|jual\s*akun|open\s*order|ready\s*stock|close\s*order|joki\s*(?:skripsi|tugas|makalah)|"
    r"pulauwin|p\s+u\s+l\s+a\s+u\s+w\s+i\s+n|slot\s*gacor|situs\s*(?:slot|judi|togel)|"
    r"maxwin|scatter\s*hitam|rtp\s*live|togel\s*(?:online|resmi)|"
    r"cek\s*keranjang\s*kuning|link\s*(?:di\s*)?bio|wa\.me/|bit\.ly/|"
    r"#zonajajan|#zonauang"
    r")",
    re.IGNORECASE,
)

AI_TOPIC_RE = re.compile(
    r"\b(?:ai|chatgpt|gpt|gpt4|gpt-4|gemini|claude|copilot|llm|deepseek|openai|devin|bard|midjourney|kecerdasan buatan)\b",
    re.IGNORECASE,
)

WORK_EDU_EN_RE = re.compile(
    r"\b(?:job|jobs|work|career|salary|layoff|layoffs|hire|hiring|resume|interview|"
    r"student|students|school|college|university|homework|assignment|exam|thesis|"
    r"teacher|professor|education|academic|plagiarism|study|learn|learning|coding|developer|programmer)\b",
    re.IGNORECASE,
)

EXTRA_SLANG = {
    "yg": "yang",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "dgn": "dengan",
    "utk": "untuk",
    "krn": "karena",
    "karna": "karena",
    "tp": "tapi",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "bs": "bisa",
    "jd": "jadi",
    "kl": "kalau",
    "klo": "kalau",
    "kalo": "kalau",
    "org": "orang",
    "mhs": "mahasiswa",
    "mhsw": "mahasiswa",
    "skrg": "sekarang",
    "skg": "sekarang",
    "emg": "memang",
    "bbrp": "beberapa",
    "dr": "dari",
    "dlm": "dalam",
    "sm": "sama",
    "smua": "semua",
    "kyk": "seperti",
    "kyak": "seperti",
    "pake": "pakai",
    "pke": "pakai",
    "ngoding": "coding",
    "codingan": "coding",
    "kerjaan": "pekerjaan",
    "kerjain": "kerjakan",
    "nanya": "tanya",
    "liat": "lihat",
    "tau": "tahu",
    "pny": "punya",
    "bkn": "bukan",
    "gt": "begitu",
    "gini": "begini",
    "gitu": "begitu",
    "smw": "semua",
    "jgn": "jangan",
    "bljr": "belajar",
    "sklh": "sekolah",
    "msh": "masih",
    "aja": "saja",
    "ajah": "saja",
    "doang": "saja",
    "gua": "saya",
    "gue": "saya",
    "gw": "saya",
    "lu": "kamu",
    "lo": "kamu",
    "bikin": "buat",
    "bener": "benar",
    "dapet": "dapat",
    "pakek": "pakai",
    "dateng": "datang",
    "tmn": "teman",
    "temen": "teman",
    "krj": "kerja",
}

NEGATION_KEEP = {"tidak", "bukan", "belum", "jangan", "tanpa", "kurang"}
COLLOQUIAL_PARTICLES = {"nya", "sih", "deh", "dong", "nih", "tuh", "kok", "kan", "yah", "yaa", "ya", "mah", "kek"}
# Protect domain terms from Sastrawi over-stemming (e.g. binus -> bus, genai -> gena).
PRESERVE_TERMS = {
    "ai", "genai", "openai", "chatgpt", "gpt", "gemini", "claude", "copilot",
    "deepseek", "devin", "llm", "binus", "itb", "ugm", "coding", "programmer",
    "developer", "software", "engineering", "prompting", "skripsi", "kurikulum",
    "mahasiswa", "dosen", "kampus", "pekerjaan",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_pii(raw_value: str) -> str:
    if not raw_value:
        return ""
    return hashlib.sha256(f"{HASH_SALT}:{raw_value}".encode("utf-8")).hexdigest()[:16]


def load_dictionaries() -> tuple[dict[str, str], set[str]]:
    dict_dir = BRONZE_DIR / "dictionaries"
    slang_raw = json.loads((dict_dir / "combined_slang_words.txt").read_text(encoding="utf-8"))
    # Exclude "@" -> "di" so PII placeholders and mentions never corrupt downstream tokens.
    slang_map = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in slang_raw.items()
        if str(k).strip() and str(k).strip() != "@" and not str(k).startswith("@")
    }
    slang_map.update(EXTRA_SLANG)

    stop_lines = (dict_dir / "combined_stop_words.txt").read_text(encoding="utf-8").splitlines()
    stopwords = ({w.strip().lower() for w in stop_lines if w.strip()} | COLLOQUIAL_PARTICLES) - NEGATION_KEEP
    return slang_map, stopwords


def normalize_unicode_obfuscation(text: str) -> str:
    # Fold styled Unicode letters (e.g. mathematical bold) and strip combining underlines used to evade spam filters.
    folded = unicodedata.normalize("NFKC", html.unescape(str(text)))
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")


class IndonesianTextNormalizer:
    def __init__(self, slang_map: dict[str, str], stopwords: set[str]) -> None:
        self.slang_map = slang_map
        self.stopwords = stopwords
        self.stemmer = StemmerFactory().create_stemmer()
        # PySastrawi stores its 29k root dictionary as a list (O(n) scan); convert to set for O(1) lookup.
        if hasattr(self.stemmer, "delegatedStemmer") and hasattr(self.stemmer.delegatedStemmer, "dictionary"):
            self.stemmer.delegatedStemmer.dictionary.words = set(self.stemmer.delegatedStemmer.dictionary.words)
        self._stem_cache: dict[str, str] = {}

    def mask_and_clean(self, raw_text: str) -> str:
        text = normalize_unicode_obfuscation(raw_text)
        text = EMAIL_RE.sub("[EMAIL]", text)
        text = URL_RE.sub(" ", text)
        text = MENTION_RE.sub("@USER", text)
        text = PHONE_RE.sub("[PHONE]", text)
        text = MULTI_SPACE_RE.sub(" ", text).strip()
        return text

    def normalize_id(self, clean_text: str) -> str:
        lower = clean_text.lower().replace("@user", " ")
        tokens = NON_ALNUM_SPACE_RE.sub(" ", lower).split()
        norm_tokens = [self.slang_map.get(tok, tok) for tok in tokens]
        return MULTI_SPACE_RE.sub(" ", " ".join(norm_tokens)).strip()

    def stem_id(self, normalized_text: str) -> str:
        stemmed_tokens = []
        for tok in normalized_text.split():
            if len(tok) <= 1 or len(tok) > 24 or tok in self.stopwords or tok.isdigit():
                continue
            if tok in PRESERVE_TERMS:
                stemmed_tokens.append(tok)
                continue
            if tok not in self._stem_cache:
                self._stem_cache[tok] = self.stemmer.stem(tok)
            root = self._stem_cache[tok]
            if root and len(root) > 1 and root not in self.stopwords:
                stemmed_tokens.append(root)
        return " ".join(stemmed_tokens)


def normalize_en(clean_text: str) -> str:
    lower = clean_text.lower().replace("@user", " ")
    tokens = NON_ALNUM_SPACE_RE.sub(" ", lower).split()
    return " ".join(t for t in tokens if len(t) > 1)


def is_valid_text_body(clean_text: str) -> bool:
    stripped = clean_text.replace("@USER", "").replace("[EMAIL]", "").replace("[PHONE]", "")
    alnum = re.sub(r"[^A-Za-z0-9]", "", stripped)
    return len(alnum) >= 3


def process_youtube(norm: IndonesianTextNormalizer) -> tuple[pd.DataFrame, list[dict], dict]:
    df = pd.read_csv(BRONZE_DIR / "bronze_youtube_indonesia.csv", dtype={"comment_id": str, "video_id": str})
    raw_count = len(df)
    quarantine = []

    null_mask = df["text_original"].isna() | (df["text_original"].astype(str).str.strip() == "")
    for _, r in df[null_mask].iterrows():
        quarantine.append({"source": "YouTube_ID", "reason": "empty_text", "sample": ""})
    df = df[~null_mask].copy()

    dup_id_mask = df.duplicated(subset=["comment_id"], keep="first")
    for _ in range(int(dup_id_mask.sum())):
        quarantine.append({"source": "YouTube_ID", "reason": "duplicate_comment_id", "sample": ""})
    df = df[~dup_id_mask].copy()

    df["dt"] = pd.to_datetime(df["published_at"], format="mixed", utc=True, errors="coerce")
    bad_dt_mask = df["dt"].isna()
    df = df[~bad_dt_mask].copy()

    df["like_count"] = pd.to_numeric(df["like_count"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["reply_count"] = pd.to_numeric(df["reply_count"], errors="coerce").fillna(0).clip(lower=0).astype(int)

    df["text_clean"] = df["text_original"].apply(norm.mask_and_clean)
    spam_mask = (
        df["text_original"].astype(str).str.contains(SPAM_PROMO_RE, na=False)
        | df["text_clean"].str.contains(SPAM_PROMO_RE, na=False)
    )
    for _, r in df[spam_mask].iterrows():
        quarantine.append(
            {
                "source": "YouTube_ID",
                "reason": "promo_or_gambling_spam",
                "sample": r["text_clean"][:120],
            }
        )
    df = df[~spam_mask].copy()

    short_mask = ~df["text_clean"].apply(is_valid_text_body)
    df = df[~short_mask].copy()

    df["text_normalized"] = df["text_clean"].apply(norm.normalize_id)
    dup_text_mask = df.duplicated(subset=["video_id", "text_normalized"], keep="first")
    for _, r in df[dup_text_mask].iterrows():
        quarantine.append(
            {
                "source": "YouTube_ID",
                "reason": "duplicate_normalized_text_per_video",
                "sample": r["text_clean"][:120],
            }
        )
    df = df[~dup_text_mask].copy()

    df["text_stemmed"] = df["text_normalized"].apply(norm.stem_id)
    df["word_count"] = df["text_normalized"].apply(lambda s: len(s.split()))
    df["published_at"] = df["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["lang"] = "id"

    cols = [
        "comment_id",
        "video_id",
        "segment",
        "channel_title",
        "video_title",
        "author_hash",
        "published_at",
        "like_count",
        "reply_count",
        "lang",
        "text_clean",
        "text_normalized",
        "text_stemmed",
        "word_count",
    ]
    out_df = df[cols].reset_index(drop=True)
    out_path = SILVER_DIR / "silver_youtube_indonesia.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    stats = {
        "bronze_rows": raw_count,
        "dropped_null_text": int(null_mask.sum()),
        "dropped_duplicate_id": int(dup_id_mask.sum()),
        "dropped_invalid_date": int(bad_dt_mask.sum()),
        "dropped_spam_promo": int(spam_mask.sum()),
        "dropped_short_or_symbol_only": int(short_mask.sum()),
        "dropped_duplicate_text": int(dup_text_mask.sum()),
        "silver_rows": len(out_df),
        "unique_author_hashes": int(out_df["author_hash"].nunique()),
        "output_file": out_path.name,
        "output_bytes": out_path.stat().st_size,
        "sha256": file_sha256(out_path),
    }
    return out_df, quarantine, stats


def process_github_highered(norm: IndonesianTextNormalizer) -> tuple[pd.DataFrame, list[dict], dict]:
    df = pd.read_excel(BRONZE_DIR / "bronze_github_indo_highered_ai.xlsx")
    raw_count = len(df)
    quarantine = []

    # Strip leading mangled scraper glyph (e.g. replacement character before month name) before parsing.
    raw_waktu = df["waktu"].astype(str).str.replace(r"^[^\w]+", "", regex=True).str.strip()
    df["dt"] = pd.to_datetime(raw_waktu, format="mixed", utc=True, errors="coerce")
    bad_dt_mask = df["dt"].isna()
    df = df[~bad_dt_mask].copy()

    pre_ai_mask = df["dt"] < CHATGPT_LAUNCH_UTC
    for _, r in df[pre_ai_mask].iterrows():
        quarantine.append(
            {
                "source": "X_ID_HigherEd",
                "reason": "pre_chatgpt_date_anomaly",
                "sample": norm.mask_and_clean(r["isi_tweet"])[:120],
            }
        )
    df = df[~pre_ai_mask].copy()

    off_topic_mask = ~df["isi_tweet"].astype(str).str.contains(AI_TOPIC_RE, na=False)
    for _, r in df[off_topic_mask].iterrows():
        quarantine.append(
            {
                "source": "X_ID_HigherEd",
                "reason": "missing_ai_topic_keyword",
                "sample": norm.mask_and_clean(r["isi_tweet"])[:120],
            }
        )
    df = df[~off_topic_mask].copy()

    df["label_num"] = pd.to_numeric(df["label"], errors="coerce")
    bad_label_mask = ~df["label_num"].isin([-1.0, 0.0, 1.0])
    for _, r in df[bad_label_mask].iterrows():
        quarantine.append(
            {
                "source": "X_ID_HigherEd",
                "reason": f"out_of_range_or_null_label ({r['label']})",
                "sample": norm.mask_and_clean(r["isi_tweet"])[:120],
            }
        )
    df = df[~bad_label_mask].copy()

    df["text_clean"] = df["isi_tweet"].apply(norm.mask_and_clean)
    spam_mask = (
        df["isi_tweet"].astype(str).str.contains(SPAM_PROMO_RE, na=False)
        | df["text_clean"].str.contains(SPAM_PROMO_RE, na=False)
    )
    for _, r in df[spam_mask].iterrows():
        quarantine.append(
            {
                "source": "X_ID_HigherEd",
                "reason": "promo_or_gambling_spam",
                "sample": r["text_clean"][:120],
            }
        )
    df = df[~spam_mask].copy()

    df["author_hash"] = df["id_user"].astype(str).apply(hash_pii)
    short_mask = ~df["text_clean"].apply(is_valid_text_body)
    df = df[~short_mask].copy()

    df["text_normalized"] = df["text_clean"].apply(norm.normalize_id)
    dup_text_mask = df.duplicated(subset=["text_normalized"], keep="first")
    df = df[~dup_text_mask].copy()

    df["text_stemmed"] = df["text_normalized"].apply(norm.stem_id)
    df["word_count"] = df["text_normalized"].apply(lambda s: len(s.split()))
    df["published_at"] = df["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["label_int"] = df["label_num"].astype(int)
    label_text_map = {-1: "negatif", 0: "netral", 1: "positif"}
    df["gold_label"] = df["label_int"].map(label_text_map)
    df["record_id"] = [f"x_id_edu_{i:04d}" for i in range(len(df))]

    # Drop raw personal columns (penulis, id_user) after hashing to comply with UU PDP.
    out_cols = [
        "record_id",
        "author_hash",
        "published_at",
        "gold_label",
        "label_int",
        "text_clean",
        "text_normalized",
        "text_stemmed",
        "word_count",
    ]
    out_df = df[out_cols].reset_index(drop=True)
    out_path = SILVER_DIR / "silver_x_indonesia_highered.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    stats = {
        "bronze_rows": raw_count,
        "dropped_invalid_date": int(bad_dt_mask.sum()),
        "dropped_pre_chatgpt_date": int(pre_ai_mask.sum()),
        "dropped_non_ai_offtopic": int(off_topic_mask.sum()),
        "dropped_invalid_label_range": int(bad_label_mask.sum()),
        "dropped_spam_promo": int(spam_mask.sum()),
        "dropped_short_or_symbol_only": int(short_mask.sum()),
        "dropped_duplicate_text": int(dup_text_mask.sum()),
        "silver_rows": len(out_df),
        "label_counts": out_df["gold_label"].value_counts().to_dict(),
        "output_file": out_path.name,
        "output_bytes": out_path.stat().st_size,
        "sha256": file_sha256(out_path),
    }
    return out_df, quarantine, stats


def process_kaggle_tweets(norm: IndonesianTextNormalizer) -> tuple[pd.DataFrame, list[dict], dict]:
    df = pd.read_csv(
        BRONZE_DIR / "bronze_kaggle_chatgpt_daily_tweets.csv",
        lineterminator="\n",
        dtype={"tweet_id": str, "user_id": str},
        low_memory=False,
    )
    raw_count = len(df)
    quarantine = []

    df["dt"] = pd.to_datetime(df["tweet_created"], format="mixed", utc=True, errors="coerce")
    shifted_mask = (
        df["dt"].isna()
        | (df["dt"] < CHATGPT_LAUNCH_UTC)
        | (~df["lang"].astype(str).str.match(r"^[a-z]{2,3}$", na=False))
        | df["text"].isna()
    )
    for _, r in df[shifted_mask].iterrows():
        quarantine.append(
            {
                "source": "X_Global_Kaggle",
                "reason": "shifted_csv_row_or_pre_chatgpt_date",
                "sample": str(r.get("tweet_created", ""))[:60],
            }
        )
    df = df[~shifted_mask].copy()

    dup_id_mask = df.duplicated(subset=["tweet_id"], keep="first")
    df = df[~dup_id_mask].copy()

    rt_mask = df["text"].astype(str).str.startswith("RT ", na=False)
    df = df[~rt_mask].copy()

    is_id = df["lang"].isin(["in", "id"])
    is_en_topic = (df["lang"] == "en") & df["text"].astype(str).str.contains(WORK_EDU_EN_RE, na=False)
    scope_mask = is_id | is_en_topic
    df = df[scope_mask].copy()

    df["text_clean"] = df["text"].apply(norm.mask_and_clean)
    spam_mask = (
        df["text"].astype(str).str.contains(SPAM_PROMO_RE, na=False)
        | df["text_clean"].str.contains(SPAM_PROMO_RE, na=False)
    )
    for _, r in df[spam_mask].iterrows():
        quarantine.append(
            {
                "source": "X_Global_Kaggle",
                "reason": "promo_or_gambling_spam",
                "sample": r["text_clean"][:120],
            }
        )
    df = df[~spam_mask].copy()

    df["author_hash"] = df["user_id"].astype(str).apply(hash_pii)
    short_mask = ~df["text_clean"].apply(is_valid_text_body)
    df = df[~short_mask].copy()

    def build_normalized(row: pd.Series) -> str:
        if row["lang"] in ("in", "id"):
            return norm.normalize_id(row["text_clean"])
        return normalize_en(row["text_clean"])

    df["text_normalized"] = df.apply(build_normalized, axis=1)
    dup_text_mask = df.duplicated(subset=["text_normalized"], keep="first")
    df = df[~dup_text_mask].copy()

    df["text_stemmed"] = df.apply(
        lambda r: norm.stem_id(r["text_normalized"]) if r["lang"] in ("in", "id") else r["text_normalized"],
        axis=1,
    )
    df["word_count"] = df["text_normalized"].apply(lambda s: len(s.split()))
    df["published_at"] = df["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["like_count"] = pd.to_numeric(df["like_count"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["reply_count"] = pd.to_numeric(df["reply_count"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["retweet_count"] = pd.to_numeric(df["retweet_count"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["lang_std"] = df["lang"].replace({"in": "id"})
    df["segment"] = df["lang_std"].apply(
        lambda l: "X_Indonesia_ChatGPT" if l == "id" else "X_Kerja_Edukasi_Global"
    )

    out_cols = [
        "tweet_id",
        "segment",
        "lang_std",
        "author_hash",
        "published_at",
        "like_count",
        "reply_count",
        "retweet_count",
        "text_clean",
        "text_normalized",
        "text_stemmed",
        "word_count",
    ]
    out_df = df[out_cols].rename(columns={"lang_std": "lang"}).reset_index(drop=True)
    out_path = SILVER_DIR / "silver_x_kaggle_chatgpt.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    stats = {
        "bronze_rows": raw_count,
        "dropped_shifted_or_pre_chatgpt": int(shifted_mask.sum()),
        "dropped_duplicate_tweet_id": int(dup_id_mask.sum()),
        "dropped_retweets": int(rt_mask.sum()),
        "filtered_non_scope_lang_or_topic": int((~scope_mask).sum()),
        "dropped_spam_promo": int(spam_mask.sum()),
        "dropped_short_or_symbol_only": int(short_mask.sum()),
        "dropped_duplicate_text": int(dup_text_mask.sum()),
        "silver_rows": len(out_df),
        "lang_counts": out_df["lang"].value_counts().to_dict(),
        "output_file": out_path.name,
        "output_bytes": out_path.stat().st_size,
        "sha256": file_sha256(out_path),
    }
    return out_df, quarantine, stats


def process_mendeley_2024(norm: IndonesianTextNormalizer) -> tuple[pd.DataFrame, list[dict], dict]:
    df = pd.read_csv(BRONZE_DIR / "bronze_mendeley_youtube_2024.csv", sep="\x01", quotechar='"', encoding="utf-8")
    raw_count = len(df)
    quarantine = []

    null_mask = df["Comment"].isna() | (df["Comment"].astype(str).str.strip() == "")
    df = df[~null_mask].copy()

    df["text_clean"] = df["Comment"].apply(norm.mask_and_clean)
    spam_mask = (
        df["Comment"].astype(str).str.contains(SPAM_PROMO_RE, na=False)
        | df["text_clean"].str.contains(SPAM_PROMO_RE, na=False)
    )
    for _, r in df[spam_mask].iterrows():
        quarantine.append(
            {
                "source": "Mendeley_YT_2024",
                "reason": "promo_or_gambling_spam",
                "sample": r["text_clean"][:120],
            }
        )
    df = df[~spam_mask].copy()

    short_mask = ~df["text_clean"].apply(is_valid_text_body)
    df = df[~short_mask].copy()

    df["text_normalized"] = df["text_clean"].apply(norm.normalize_id)
    dup_text_mask = df.duplicated(subset=["text_normalized"], keep="first")
    for _ in range(int(dup_text_mask.sum())):
        quarantine.append({"source": "Mendeley_YT_2024", "reason": "duplicate_normalized_text", "sample": ""})
    df = df[~dup_text_mask].copy()

    df["text_stemmed"] = df["text_normalized"].apply(norm.stem_id)
    df["word_count"] = df["text_normalized"].apply(lambda s: len(s.split()))
    df["record_id"] = [f"mendeley_2024_{i:04d}" for i in range(len(df))]
    df["period"] = "2024"
    df["platform"] = "YouTube_ID_Historical"

    out_cols = [
        "record_id",
        "platform",
        "period",
        "text_clean",
        "text_normalized",
        "text_stemmed",
        "word_count",
    ]
    out_df = df[out_cols].reset_index(drop=True)
    out_path = SILVER_DIR / "silver_mendeley_youtube_2024.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    stats = {
        "bronze_rows": raw_count,
        "dropped_null_text": int(null_mask.sum()),
        "dropped_spam_promo": int(spam_mask.sum()),
        "dropped_short_or_symbol_only": int(short_mask.sum()),
        "dropped_duplicate_text": int(dup_text_mask.sum()),
        "silver_rows": len(out_df),
        "output_file": out_path.name,
        "output_bytes": out_path.stat().st_size,
        "sha256": file_sha256(out_path),
    }
    return out_df, quarantine, stats


def build_unified_timeline(
    yt_df: pd.DataFrame, gh_df: pd.DataFrame, tw_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    yt_u = pd.DataFrame(
        {
            "record_id": yt_df["comment_id"],
            "platform": "YouTube_ID",
            "segment": yt_df["segment"],
            "lang": yt_df["lang"],
            "published_at": yt_df["published_at"],
            "like_count": yt_df["like_count"],
            "reply_count": yt_df["reply_count"],
            "author_hash": yt_df["author_hash"],
            "text_clean": yt_df["text_clean"],
            "text_normalized": yt_df["text_normalized"],
            "text_stemmed": yt_df["text_stemmed"],
            "word_count": yt_df["word_count"],
            "gold_label": "",
        }
    )
    gh_u = pd.DataFrame(
        {
            "record_id": gh_df["record_id"],
            "platform": "X_ID_HigherEd",
            "segment": "Pendidikan_Mahasiswa_X",
            "lang": "id",
            "published_at": gh_df["published_at"],
            "like_count": pd.NA,
            "reply_count": pd.NA,
            "author_hash": gh_df["author_hash"],
            "text_clean": gh_df["text_clean"],
            "text_normalized": gh_df["text_normalized"],
            "text_stemmed": gh_df["text_stemmed"],
            "word_count": gh_df["word_count"],
            "gold_label": gh_df["gold_label"],
        }
    )
    tw_u = pd.DataFrame(
        {
            "record_id": tw_df["tweet_id"],
            "platform": "X_Kaggle",
            "segment": tw_df["segment"],
            "lang": tw_df["lang"],
            "published_at": tw_df["published_at"],
            "like_count": tw_df["like_count"],
            "reply_count": tw_df["reply_count"],
            "author_hash": tw_df["author_hash"],
            "text_clean": tw_df["text_clean"],
            "text_normalized": tw_df["text_normalized"],
            "text_stemmed": tw_df["text_stemmed"],
            "word_count": tw_df["word_count"],
            "gold_label": "",
        }
    )

    unified = pd.concat([yt_u, gh_u, tw_u], ignore_index=True)
    out_path = SILVER_DIR / "silver_unified_timeline.csv"
    unified.to_csv(out_path, index=False, encoding="utf-8")

    return unified, {
        "silver_rows": len(unified),
        "rows_by_platform": unified["platform"].value_counts().to_dict(),
        "rows_by_segment": unified["segment"].value_counts().to_dict(),
        "output_file": out_path.name,
        "output_bytes": out_path.stat().st_size,
        "sha256": file_sha256(out_path),
    }


def verify_pii_safety(frames: dict[str, pd.DataFrame]) -> dict[str, dict]:
    # Ensure no raw @handles (except masked @USER) or email addresses remain in Silver CSVs.
    report = {}
    raw_handle_check = re.compile(r"(?<![A-Za-z0-9._%+-])@(?!USER\b)[A-Za-z0-9_.-]+")
    for name, df in frames.items():
        text_series = df["text_clean"].astype(str)
        leaked_handles = int(text_series.str.contains(raw_handle_check, regex=True).sum())
        leaked_emails = int(text_series.str.contains(EMAIL_RE, regex=True).sum())
        report[name] = {
            "leaked_handles": leaked_handles,
            "leaked_emails": leaked_emails,
            "pii_columns_present": [
                c
                for c in df.columns
                if c in {"authorDisplayName", "penulis", "id_user", "user_name", "user_username", "user_id"}
            ],
        }
        assert leaked_handles == 0, f"Unmasked handles found in {name}: {leaked_handles}"
        assert leaked_emails == 0, f"Unmasked emails found in {name}: {leaked_emails}"
        assert not report[name]["pii_columns_present"], f"PII columns present in {name}"
    return report


def main() -> None:
    slang_map, stopwords = load_dictionaries()
    norm = IndonesianTextNormalizer(slang_map, stopwords)

    yt_df, yt_q, yt_stats = process_youtube(norm)
    gh_df, gh_q, gh_stats = process_github_highered(norm)
    tw_df, tw_q, tw_stats = process_kaggle_tweets(norm)
    md_df, md_q, md_stats = process_mendeley_2024(norm)

    unified_df, unified_stats = build_unified_timeline(yt_df, gh_df, tw_df)

    quarantine_all = yt_q + gh_q + tw_q + md_q
    q_df = pd.DataFrame(quarantine_all)
    q_path = SILVER_DIR / "silver_quarantine_anomalies.csv"
    q_df.to_csv(q_path, index=False, encoding="utf-8")

    pii_audit = verify_pii_safety(
        {
            "silver_youtube_indonesia": yt_df,
            "silver_x_indonesia_highered": gh_df,
            "silver_x_kaggle_chatgpt": tw_df,
            "silver_mendeley_youtube_2024": md_df,
            "silver_unified_timeline": unified_df,
        }
    )

    total_silver_bytes = sum(p.stat().st_size for p in SILVER_DIR.glob("*.csv"))
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_silver_csv_mb": round(total_silver_bytes / (1024 * 1024), 3),
        "within_100mb_limit": total_silver_bytes < 100 * 1024 * 1024,
        "pii_privacy_audit": pii_audit,
        "datasets": {
            "youtube_indonesia": yt_stats,
            "x_indonesia_highered": gh_stats,
            "x_kaggle_chatgpt": tw_stats,
            "mendeley_youtube_2024": md_stats,
            "unified_timeline": unified_stats,
        },
        "quarantine_summary": q_df.groupby(["source", "reason"]).size().to_dict()
        if not q_df.empty
        else {},
    }

    # Convert tuple keys in quarantine_summary to readable strings for JSON serialization.
    audit["quarantine_summary"] = {f"{k[0]}::{k[1]}": int(v) for k, v in audit["quarantine_summary"].items()}
    audit_path = SILVER_DIR / "silver_audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Silver preprocessing complete. Total Silver CSV size: {audit['total_silver_csv_mb']} MB")
    print(f"YouTube ID Silver: {yt_stats['silver_rows']} rows (from {yt_stats['bronze_rows']})")
    print(f"X ID HigherEd Silver: {gh_stats['silver_rows']} rows (from {gh_stats['bronze_rows']})")
    print(f"X Kaggle Work/Edu/ID Silver: {tw_stats['silver_rows']} rows (from {tw_stats['bronze_rows']})")
    print(f"Mendeley YT 2024 Silver: {md_stats['silver_rows']} rows (from {md_stats['bronze_rows']})")
    print(f"Unified Timeline Silver: {unified_stats['silver_rows']} rows")


if __name__ == "__main__":
    main()
