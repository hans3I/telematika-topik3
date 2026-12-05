"""Dashboard Streamlit — Mini Proyek Telematika Topik 3.

Analisis Sentimen & Pola Diskusi Publik tentang AI pada Sektor Pekerjaan dan Pendidikan di Indonesia.
Seluruh halaman hanya membaca layer Gold (data/gold/) hasil notebook Bagian 10 — tidak ada model yang dijalankan ulang.

Tampilan mengikuti sistem desain Stisla 3 (https://stisla.dev/docs): token warna/radius/bayangan/tipografi,
komponen BEM (.card, .badge, .table, .alert, .text-eyebrow) dan app shell template Meridian.

Jalankan lokal:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent
GOLD_DIR = ROOT / "data" / "gold"

st.set_page_config(page_title="Diskusi Publik AI · Telematika Topik 3", page_icon=":material/insights:",
                   layout="wide")

# ── Token Stisla (hex sRGB dari nilai OKLCH default Stisla 3) ───────────────────
C = {
    "primary": "#2274e2", "primary_emph": "#0a64d0",
    "success": "#008826", "warning": "#f59f0a", "danger": "#e52629", "info": "#007abd",
    "fg": "#262626", "muted": "#696969", "border": "#eeeeee", "surface2": "#f8f8f8", "neutral_mid": "#aeaeae",
}
SENT_ORDER = ["negatif", "netral", "positif"]
# Polaritas → pasangan divergen intent danger ↔ primary dengan titik tengah netral abu-abu.
SENT_COLORS = {"negatif": C["danger"], "netral": C["neutral_mid"], "positif": C["primary"]}
SENT_BADGE = {"negatif": "danger", "netral": "neutral", "positif": "primary"}
# Identitas kategori → intent primary, warning, success (urutan tetap; lolos validasi CVD semua pasangan).
CAT_COLORS = [C["primary"], C["warning"], C["success"]]

PLAT_LABEL = {"YouTube_ID": "YouTube Indonesia", "X_ID_HigherEd": "X Pendidikan Tinggi", "X_Kaggle": "X #ChatGPT (Kaggle)"}
PLAT_COLOR = dict(zip(PLAT_LABEL.values(), CAT_COLORS))
SEG_LABEL = {"Karier_Ekonomi": "Karier / Ekonomi", "Programmer_IT": "Programmer / IT", "Pendidikan": "Pendidikan"}
SEG_COLOR = dict(zip(SEG_LABEL.values(), CAT_COLORS))
PERISTIWA = {"2022-11-30": "Rilis ChatGPT", "2023-03-14": "GPT-4", "2024-05-13": "GPT-4o", "2025-01-20": "DeepSeek-R1"}
GENERIC_TERMS = {"ai", "chatgpt"}
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

STISLA_CSS = """
<style>
:root {
  --color-primary: oklch(57.3% .1844 257.69);
  --color-primary-emphasis: oklch(52.1% .1844 257.69);
  --color-success: oklch(53.6% .1853 149.54);
  --color-success-emphasis: oklch(48.4% .1853 149.54);
  --color-warning: oklch(76.97% .1645 70.61);
  --color-warning-emphasis: oklch(54.3% .1645 70.61);
  --color-danger: oklch(59.4% .2229 26.82);
  --color-danger-emphasis: oklch(52.9% .2229 26.82);
  --color-info: oklch(55% .148143 238.104);
  --color-info-emphasis: oklch(50.1% .148143 238.104);
  --color-foreground: oklch(27% 0 0);
  --color-surface: oklch(100% 0 0);
  --color-surface-2: oklch(98% 0 0);
  --color-border: oklch(95% 0 0);
  --color-border-strong: oklch(93% 0 0);
  --color-muted-foreground: oklch(52% 0 0);
  --color-neutral: oklch(91% 0 0);
  --color-neutral-foreground: oklch(27% 0 0);
  --color-accent: oklch(96% 0 0);
  --color-highlight: color-mix(in oklch, var(--color-primary) 12%, transparent);
  --color-shell: oklch(0.9272 0.0116 257.69);
  --radius: 1rem;
  --radius-sm: calc(var(--radius) * .65);
  --radius-md: calc(var(--radius) * .75);
  --radius-lg: var(--radius);
  --shadow-sm: 0 1px 2px 0 oklch(0% 0 0 / .05), 0 1px 3px 0 oklch(0% 0 0 / .04);
  --shadow-md: 0 2px 6px -1px oklch(0% 0 0 / .05), 0 8px 16px -4px oklch(0% 0 0 / .06);
  --shadow-page: 0 8px 24px -4px oklch(57.3% .1844 257.69 / .04), 0 24px 56px -12px oklch(57.3% .1844 257.69 / .09);
}

/* ── App shell (template Meridian) ── */
.stApp, [data-testid="stAppViewContainer"] { background: var(--color-shell); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: var(--color-shell); border-right: 0; }
[data-testid="stMain"] {
  background: var(--color-surface);
  border-radius: 32px 0 0 32px;
  box-shadow: var(--shadow-page);
  margin-top: 3.5rem;
}
[data-testid="stMainBlockContainer"] { padding: 2rem 2rem 4rem; max-width: 1360px; }

/* ── Sidebar (.sidebar__button / .sidebar__group-title) ── */
[data-testid="stSidebarNavLink"] {
  border-radius: calc(var(--radius) * .65);
  min-height: 2.25rem; padding: 0 .75rem; margin: 1px 0;
}
[data-testid="stSidebarNavLink"]:hover { background: color-mix(in oklch, var(--color-surface) 55%, transparent); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: var(--color-surface); box-shadow: var(--shadow-sm); }
[data-testid="stSidebarNavLink"][aria-current="page"] p,
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--color-primary-emphasis) !important; }
[data-testid="stSidebarNavLink"] p { font-size: 14px; font-weight: 400; }
[data-testid="stNavSectionHeader"] {
  font-size: 12px !important; font-weight: 400 !important; color: var(--color-muted-foreground) !important;
  text-transform: none !important; letter-spacing: normal !important; padding: 0 .75rem; margin-top: .75rem;
}
[data-testid="stSidebarNavSeparator"] { display: none; }

/* ── Page header ── */
.page__header { display: flex; flex-direction: column; gap: 6px; margin-bottom: .5rem; }
.page__title { font-size: 30px; font-weight: 300; line-height: 1.25; color: var(--color-foreground); margin: 0; }
.page__description { font-size: 14px; color: var(--color-muted-foreground); max-width: 72ch; margin: 0; }

/* ── Typography helpers ── */
.text-eyebrow { font-size: 10px; font-weight: 500; letter-spacing: 1px; text-transform: uppercase;
                color: var(--color-muted-foreground); line-height: 15px; }
.text-muted { color: var(--color-muted-foreground); }

/* ── Card (.card / .card__header / .card__title) — dipasang pada st.container(key="card_*") ── */
[class*="st-key-card_"] {
  background: var(--color-surface);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-lg);
  padding: 1.25rem;
  gap: 1rem;
}
.card__header { display: flex; align-items: flex-start; justify-content: space-between; gap: .75rem; }
.card__title { font-size: 16px; font-weight: 500; line-height: 20px; color: var(--color-foreground); }
.card__subtitle { font-size: 13px; color: var(--color-muted-foreground); margin-top: 4px; line-height: 1.45; }
.card__note { font-size: 12.5px; line-height: 1.6; color: var(--color-muted-foreground);
              border-top: 1px solid var(--color-border); padding-top: .875rem; }
.card__note .text-eyebrow { display: block; margin-bottom: 4px; }

/* ── Stat (komponen komposisi Stisla) ── */
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; }
.card--stat { background: var(--color-surface); border: 1px solid var(--color-border); border-radius: var(--radius-lg);
              padding: 1.25rem; display: flex; flex-direction: column; gap: .625rem; min-height: 132px; }
.stat__top { display: flex; align-items: center; justify-content: space-between; gap: .5rem; }
.stat__value { font-size: 40px; font-weight: 300; letter-spacing: -0.02em; line-height: 1; color: var(--color-foreground); }
.stat__value--sm { font-size: 22px; font-weight: 400; letter-spacing: -0.01em; line-height: 1.2; }
.stat__description { font-size: 13px; color: var(--color-muted-foreground); line-height: 1.45; margin-top: auto; }

/* ── Badge (.badge / .badge--soft) ── */
.badge { display: inline-flex; align-items: center; gap: 4px; border-radius: 9999px; padding: 2px 8px;
         font-size: 12px; font-weight: 500; line-height: 16px; white-space: nowrap;
         background: var(--color-neutral); color: var(--color-neutral-foreground); }
.badge--soft.badge--primary { background: color-mix(in oklch, var(--color-primary) 15%, transparent); color: var(--color-primary-emphasis); }
.badge--soft.badge--success { background: color-mix(in oklch, var(--color-success) 15%, transparent); color: var(--color-success-emphasis); }
.badge--soft.badge--warning { background: color-mix(in oklch, var(--color-warning) 18%, transparent); color: var(--color-warning-emphasis); }
.badge--soft.badge--danger  { background: color-mix(in oklch, var(--color-danger) 15%, transparent);  color: var(--color-danger-emphasis); }
.badge--soft.badge--info    { background: color-mix(in oklch, var(--color-info) 15%, transparent);    color: var(--color-info-emphasis); }
.badge--soft.badge--neutral { background: var(--color-accent); color: var(--color-muted-foreground); }

/* ── Table (.table / .table--hover) ── */
.table-wrap { border: 1px solid var(--color-border); border-radius: var(--radius-md); overflow: auto; }
.table { width: 100%; border-collapse: collapse; font-size: 14px; color: var(--color-foreground); }
.table th { background: var(--color-surface-2); color: var(--color-muted-foreground); font-size: 12px; font-weight: 500;
            text-align: left; padding: 12px; white-space: nowrap; }
.table td { padding: 12px; border-top: 1px solid var(--color-border); vertical-align: middle; line-height: 1.45; }
.table th:first-child, .table td:first-child { padding-left: 20px; }
.table--hover tbody tr:hover td { background: var(--color-surface-2); }
.table .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.table .cell-sub { display: block; font-size: 12px; color: var(--color-muted-foreground); }

/* ── Alert (.alert--success / --warning / --info) ── */
.alert { display: flex; gap: .75rem; align-items: flex-start; padding: .875rem 1rem; border-radius: var(--radius-md);
         font-size: 14px; line-height: 1.5;
         background: color-mix(in oklch, var(--alert-tone) 9%, transparent);
         color: var(--alert-emphasis);
         border: 1px solid color-mix(in oklch, var(--alert-tone) 22%, transparent); }
.alert::before { content: ""; width: 18px; height: 18px; flex: none; margin-top: 1px; background: currentColor;
                 -webkit-mask: var(--alert-icon) no-repeat center / contain; mask: var(--alert-icon) no-repeat center / contain; }
.alert--success { --alert-tone: var(--color-success); --alert-emphasis: var(--color-success-emphasis); --alert-icon: url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Ccircle cx=%2212%22 cy=%2212%22 r=%2210%22/%3E%3Cpath d=%22m9 12 2 2 4-4%22/%3E%3C/svg%3E"); }
.alert--warning { --alert-tone: var(--color-warning); --alert-emphasis: var(--color-warning-emphasis); --alert-icon: url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3%22/%3E%3Cpath d=%22M12 9v4%22/%3E%3Cpath d=%22M12 17h.01%22/%3E%3C/svg%3E"); }
.alert--danger  { --alert-tone: var(--color-danger);  --alert-emphasis: var(--color-danger-emphasis);  --alert-icon: url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3%22/%3E%3Cpath d=%22M12 9v4%22/%3E%3Cpath d=%22M12 17h.01%22/%3E%3C/svg%3E"); }
.alert--info    { --alert-tone: var(--color-info);    --alert-emphasis: var(--color-info-emphasis);    --alert-icon: url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Ccircle cx=%2212%22 cy=%2212%22 r=%2210%22/%3E%3Cpath d=%22M12 16v-4%22/%3E%3Cpath d=%22M12 8h.01%22/%3E%3C/svg%3E"); }

/* ── List (daftar pertanyaan riset) ── */
.list-group { display: flex; flex-direction: column; }
.list-group__item { display: grid; grid-template-columns: 56px 1fr auto; gap: .75rem; align-items: center;
                    padding: .75rem 0; border-top: 1px solid var(--color-border); font-size: 14px; }
.list-group__item:first-child { border-top: 0; padding-top: 0; }

/* ── Widget Streamlit → bahasa visual Stisla ── */
[data-testid="stWidgetLabel"] p { font-size: 12px; font-weight: 500; color: var(--color-muted-foreground); }
[data-testid="stMultiSelectTagsContainer"] [data-tag] {
  background: var(--color-highlight) !important; color: var(--color-primary-emphasis) !important;
  border-radius: 9999px !important; font-weight: 500;
}
[data-testid="stMultiSelectTagsContainer"] [data-tag] * { color: var(--color-primary-emphasis) !important;
  fill: var(--color-primary-emphasis) !important; }
[data-testid="stExpander"] details { border-radius: var(--radius-md); border-color: var(--color-border); }
[data-testid="stExpander"] summary p { font-size: 13px; color: var(--color-muted-foreground); }
</style>
"""



# ── Pemuatan data ──────────────────────────────────────────────────────────────
@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    path = GOLD_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


@st.cache_data
def load_summary() -> dict:
    path = GOLD_DIR / "gold_summary_metrics.json"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def with_time(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "tanggal_wib" in d.columns:
        d["tanggal_wib"] = pd.to_datetime(d["tanggal_wib"], errors="coerce")
    return d


@st.cache_data
def load_all() -> dict[str, pd.DataFrame]:
    uni = with_time(load_csv("gold_unified_sentiment.csv"))
    if not uni.empty:
        uni["platform_label"] = uni["platform"].map(PLAT_LABEL).fillna(uni["platform"])
    yt = with_time(load_csv("gold_youtube_indonesia_sentiment.csv"))
    if not yt.empty:
        yt["segmen_label"] = yt["segment"].map(SEG_LABEL).fillna(yt["segment"])
    return {
        "uni": uni,
        "yt": yt,
        "xhe": with_time(load_csv("gold_x_indonesia_highered_sentiment.csv")),
        "xk": with_time(load_csv("gold_x_kaggle_chatgpt_sentiment.csv")),
        "mend": load_csv("gold_mendeley_youtube_2024_sentiment.csv"),
        "video": load_csv("gold_video_summary.csv"),
        "peak": load_csv("gold_peak_evidence.csv"),
        "prop": load_csv("gold_sentiment_proportion_final.csv"),
        "ctrl": load_csv("gold_platform_controlled_comparison.csv"),
        "chi": load_csv("gold_platform_chi_square.csv"),
        "subtema": load_csv("gold_subtema_sentimen.csv"),
        "korelasi": load_csv("gold_korelasi_rq4_final.csv"),
        "clf": load_csv("gold_classification_report.csv"),
        "spam": load_csv("gold_quarantine_spam_minggu3.csv"),
        "manual": load_csv("gold_manual_validation_sheet.csv"),
    }


DATA = load_all()
SUMMARY = load_summary()


# ── Komponen Stisla ────────────────────────────────────────────────────────────
def esc(v) -> str:
    return html.escape("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))


def page_header(eyebrow: str, title: str, description: str = "") -> None:
    desc = f'<p class="page__description">{description}</p>' if description else ""
    st.html(f'<div class="page__header"><span class="text-eyebrow">{esc(eyebrow)}</span>'
            f'<h1 class="page__title">{esc(title)}</h1>{desc}</div>')


def card(key: str):
    """Container Streamlit bergaya .card Stisla (border hairline, radius-lg, padding 20px)."""
    return st.container(key=f"card_{key}")


def card_header(title: str, subtitle: str = "", badge: str = "") -> None:
    sub = f'<div class="card__subtitle">{subtitle}</div>' if subtitle else ""
    st.html(f'<div class="card__header"><div><div class="card__title">{esc(title)}</div>{sub}</div>{badge}</div>')


def card_note(text: str, label: str = "Cara membaca") -> None:
    """Keterangan netral: apa yang diukur & pembaginya — bukan kesimpulan."""
    st.html(f'<div class="card__note"><span class="text-eyebrow">{esc(label)}</span>{text}</div>')


def badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="badge badge--soft badge--{tone}">{esc(text)}</span>'


def alert(tone: str, text: str) -> None:
    st.html(f'<div class="alert alert--{tone}"><div>{text}</div></div>')


def stat_grid(items: list[dict]) -> None:
    """items: dict(label, value, badge='', description='', small=False)."""
    parts = []
    for it in items:
        cls = "stat__value stat__value--sm" if it.get("small") else "stat__value"
        desc = f'<div class="stat__description">{it["description"]}</div>' if it.get("description") else ""
        parts.append(f'<div class="card--stat"><div class="stat__top"><span class="text-eyebrow">{esc(it["label"])}</span>'
                     f'{it.get("badge", "")}</div><div class="{cls}">{esc(it["value"])}</div>{desc}</div>')
    st.html(f'<div class="stat-grid">{"".join(parts)}</div>')


def fmt_num(v, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", ".")
    if isinstance(v, (float, np.floating)):
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.2e}"
        return f"{v:,.{digits}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return esc(v)


def html_table(df: pd.DataFrame, badges: dict[str, dict[str, str]] | None = None, digits: int = 2,
               max_height: int | None = None) -> None:
    """Tabel .table Stisla. badges = {kolom: {nilai: tone}} untuk menampilkan nilai sebagai badge soft."""
    badges = badges or {}
    num_cols = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    head = "".join(f'<th class="{"num" if c in num_cols else ""}">{esc(c)}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in badges and isinstance(v, str):
                cells.append(f"<td>{badge(v, badges[c].get(v, 'neutral'))}</td>")
            elif c in num_cols:
                cells.append(f'<td class="num">{fmt_num(v, digits)}</td>')
            else:
                cells.append(f"<td>{esc(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    st.html(f'<div class="table-wrap"{style}><table class="table table--hover"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def table_view(df: pd.DataFrame, label: str = "Lihat tabel angka") -> None:
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True)


def style_fig(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Gaya grafik Meridian: tanpa judul (judul ada di card header), grid hairline, teks sumbu muted."""
    fig.update_layout(
        height=height, title=None, font=dict(family=FONT, size=12, color=C["fg"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=4, r=4, t=36 if legend else 8, b=4), barcornerradius=4,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text="",
                    font=dict(size=12, color=C["muted"])),
        hoverlabel=dict(bgcolor="white", bordercolor=C["border"], font=dict(family=FONT, size=12, color=C["fg"]),
                        namelength=-1),
        showlegend=legend,
    )
    axis = dict(showline=False, zeroline=False, ticks="", tickfont=dict(size=11, color=C["muted"]),
                title_font=dict(size=12, color=C["muted"]))
    fig.update_xaxes(showgrid=False, **axis)
    fig.update_yaxes(gridcolor=C["border"], **axis)
    return fig


def show_fig(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def fmt_p(df: pd.DataFrame) -> pd.DataFrame:
    """Tampilkan p-value kecil dalam notasi ilmiah agar tidak terbaca 0."""
    d = df.copy()
    for c in d.columns:
        if c.lower().startswith(("p ", "p-")) or c.lower() == "p":
            d[c] = d[c].map(lambda v: "–" if pd.isna(v) else (f"{v:.2e}" if v < 1e-3 else f"{v:.4f}"))
    return d


def fill_periods(d: pd.DataFrame, group_col: str, freq: str) -> pd.DataFrame:
    """Hitung jumlah per periode; periode kosong di dalam rentang tiap kelompok diisi 0 (bukan dilompati)."""
    out = []
    for g, sub in d.groupby(group_col):
        s = sub.set_index("tanggal_wib").resample(freq).size()
        out.append(s.rename("Jumlah").rename_axis("tanggal_wib").reset_index().assign(**{group_col: g}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["tanggal_wib", "Jumlah", group_col])


def add_events(fig: go.Figure, xmin, xmax) -> None:
    for tgl, nama in PERISTIWA.items():
        t = pd.Timestamp(tgl)
        if xmin <= t <= xmax:
            fig.add_vline(x=t, line_dash="dot", line_color=C["neutral_mid"], line_width=1)
            fig.add_annotation(x=t, y=1, yref="paper", text=nama, showarrow=False, textangle=-90,
                               xanchor="left", yanchor="top", font=dict(size=10, color=C["muted"]))


def stacked_sentiment(df_pct: pd.DataFrame, cat_col: str, n_col: str | None = None) -> go.Figure:
    """Batang horizontal 100% per kategori; df_pct: kolom cat_col + negatif/netral/positif (persen)."""
    long = df_pct.melt(id_vars=[c for c in [cat_col, n_col] if c], value_vars=SENT_ORDER,
                       var_name="Sentimen", value_name="Persen")
    hover = {"Persen": ":.1f"}
    if n_col:
        hover[n_col] = True
    fig = px.bar(long, x="Persen", y=cat_col, color="Sentimen", orientation="h",
                 category_orders={"Sentimen": SENT_ORDER, cat_col: list(df_pct[cat_col])},
                 color_discrete_map=SENT_COLORS, hover_data=hover, text_auto=".0f")
    fig.update_traces(marker_line=dict(color="white", width=2), textposition="inside", insidetextanchor="middle",
                      textfont=dict(color="white", size=12))
    fig.update_traces(selector=dict(name="netral"), textfont=dict(color=C["fg"]))
    fig.update_layout(barmode="stack", xaxis_title="% dari komentar pada baris tersebut", yaxis_title="",
                      xaxis_range=[0, 100], barcornerradius=0)
    return style_fig(fig, height=90 + 52 * len(df_pct))


def pct_by(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    tab = (df.groupby(group_col)["sentiment_label"].value_counts(normalize=True).unstack(fill_value=0)
           .reindex(columns=SENT_ORDER, fill_value=0) * 100)
    tab["n"] = df.groupby(group_col).size()
    return tab.reset_index()


def missing_notice(*keys: str) -> bool:
    kosong = [k for k in keys if DATA[k].empty]
    if kosong:
        alert("warning", "File Gold belum tersedia: " + esc(", ".join(kosong))
              + ". Jalankan notebook Bagian 10 terlebih dahulu.")
        return True
    return False


def seg_control(label: str, options: list[str], key: str) -> str:
    v = st.segmented_control(label, options, default=options[0], key=key, selection_mode="single")
    return v or options[0]


# ── Halaman ────────────────────────────────────────────────────────────────────
def page_ringkasan() -> None:
    page_header("Mini Proyek Telematika · Topik 3",
                "Diskusi Publik tentang AI pada Pekerjaan & Pendidikan",
                "Analisis big data media sosial tentang tren <i>digital society</i> di Indonesia: YouTube Data API v3 "
                "dan dataset terbuka X (Twitter) serta YouTube.")

    uni, yt, xhe, xk, mend = DATA["uni"], DATA["yt"], DATA["xhe"], DATA["xk"], DATA["mend"]

    def rentang(d: pd.DataFrame) -> str:
        if d.empty or "tanggal_wib" not in d:
            return "tanpa tanggal"
        t = d["tanggal_wib"].dropna()
        return f"{t.min():%Y}–{t.max():%Y}" if t.min().year != t.max().year else f"{t.min():%Y}"

    stat_grid([
        {"label": "Komentar YouTube Indonesia", "value": fmt_num(len(yt)), "badge": badge(rentang(yt), "primary"),
         "description": "8 video · 3 segmen (YouTube Data API v3)"},
        {"label": "Tweet X Pendidikan Tinggi", "value": fmt_num(len(xhe)), "badge": badge(rentang(xhe), "primary"),
         "description": "Berlabel manual (data acuan validasi)"},
        {"label": "Tweet X #ChatGPT (Kaggle)", "value": fmt_num(len(xk)), "badge": badge(rentang(xk), "primary"),
         "description": "Topik kerja & pendidikan · id + en"},
        {"label": "Komentar YouTube 2024", "value": fmt_num(len(mend)), "badge": badge("tanpa tanggal", "neutral"),
         "description": "Mendeley Data (pembanding)"},
    ])

    val = SUMMARY.get("validasi_sentimen", {})
    terpilih = SUMMARY.get("metode_terpilih", "–")
    lolos = SUMMARY.get("audit_privasi_gold_lolos")
    audit_badge = badge("Lolos", "success") if lolos is True else (badge("Belum lolos", "warning") if lolos is False
                                                                     else badge("–", "neutral"))
    items = [{"label": "Metode sentimen terpilih", "value": terpilih.split(" (")[0], "small": True,
              "description": esc(terpilih)}]
    if terpilih in val:
        items += [
            {"label": "Macro-F1 · data acuan", "value": fmt_num(val[terpilih]["macro_f1"], 3),
             "description": "Rata-rata F1 tiga kelas, bobot sama"},
            {"label": "Akurasi · data acuan", "value": fmt_num(val[terpilih]["accuracy"], 3),
             "description": "n = 1.059 tweet berlabel manual"},
        ]
    items.append({"label": "Audit privasi Gold", "small": True,
                  "value": "Lolos" if lolos is True else ("Belum lolos" if lolos is False else "–"),
                  "badge": audit_badge, "description": "Pola @handle, email, dan nomor telepon pada seluruh file Gold"})
    stat_grid(items)

    kiri, kanan = st.columns([1.35, 1], gap="medium")
    with kiri:
        with card("rq"):
            card_header("Pertanyaan riset", "Setiap pertanyaan memiliki halaman analisis sendiri.")
            rq = [("RQ1", "Bagaimana pola waktu aktivitas diskusi tentang AI, dan isu apa yang memicu puncak lonjakan komentar?", "Tren Waktu"),
                  ("RQ2", "Apa unigram & bigram dominan pada diskusi dampak AI terhadap karier, profesi IT, dan pendidikan tinggi?", "Kata Kunci"),
                  ("RQ3", "Bagaimana proporsi sentimen (positif, netral, negatif) terhadap AI antara YouTube dan X?", "Sentimen"),
                  ("RQ4", "Apakah ada korelasi antara polaritas sentimen komentar dengan jumlah likes dan replies?", "Interaksi")]
            st.html('<div class="list-group">' + "".join(
                f'<div class="list-group__item">{badge(k, "primary")}<div>{esc(q)}</div>'
                f'<span class="text-muted" style="font-size:12px">{esc(h)}</span></div>' for k, q, h in rq) + "</div>")
    with kanan:
        with card("cakupan"):
            card_header("Cakupan waktu per platform", "Data bertanggal pada layer Gold (WIB).")
            if not uni.empty:
                cak = (uni.groupby("platform_label").agg(Baris=("record_id", "size"), Awal=("tanggal_wib", "min"),
                                                          Akhir=("tanggal_wib", "max")).reset_index()
                       .rename(columns={"platform_label": "Platform"}))
                cak["Awal"] = cak["Awal"].dt.strftime("%d %b %Y")
                cak["Akhir"] = cak["Akhir"].dt.strftime("%d %b %Y")
                html_table(cak)
            card_note("Rentang waktu tiap platform berbeda. YouTube 2024 (Mendeley) tidak memiliki tanggal sehingga "
                      "tidak muncul di tabel ini.", label="Catatan")


def page_tren() -> None:
    page_header("RQ1", "Tren Waktu Aktivitas Diskusi",
                "Jumlah komentar/tweet per periode (WIB) lintas platform dan per segmen video YouTube.")
    if missing_notice("uni", "yt"):
        return
    uni = DATA["uni"].dropna(subset=["tanggal_wib"])

    f1, f2, f3 = st.columns([2.2, 1, 1.4])
    plats = f1.multiselect("Platform", list(PLAT_LABEL.values()), default=list(PLAT_LABEL.values()))
    with f2:
        gran = seg_control("Granularitas", ["Bulan", "Minggu"], "gran")
    with f3:
        skala = seg_control("Skala", ["Jumlah", "% dari total platform"], "skala")
    freq = {"Bulan": "MS", "Minggu": "W-MON"}[gran]

    with card("tren"):
        card_header(f"Aktivitas per {gran.lower()}", "Garis putus-putus = tanggal rilis model AI (rujukan).")
        d = uni[uni["platform_label"].isin(plats)]
        if d.empty:
            alert("info", "Pilih minimal satu platform.")
            return
        seri = fill_periods(d, "platform_label", freq)
        seri["% dari total platform"] = seri["Jumlah"] / seri.groupby("platform_label")["Jumlah"].transform("sum") * 100
        fig = px.line(seri, x="tanggal_wib", y=skala, color="platform_label", markers=True,
                      color_discrete_map=PLAT_COLOR, labels={"tanggal_wib": gran, "platform_label": "Platform"})
        fig.update_traces(line_width=2, marker_size=6)
        add_events(fig, seri["tanggal_wib"].min(), seri["tanggal_wib"].max())
        fig.update_layout(hovermode="x unified")
        show_fig(style_fig(fig, 420))
        card_note("Setiap titik = banyaknya komentar/tweet yang terbit pada periode itu. Periode tanpa komentar di "
                  "dalam rentang data tiap platform bernilai 0; di luar rentang itu garis tidak digambar. Mode "
                  "<b>% dari total platform</b> membagi tiap titik dengan total platform itu sendiri, sehingga platform "
                  "berukuran berbeda bisa dibandingkan bentuk sebarannya. Garis rilis model adalah rujukan waktu, "
                  "bukan bukti sebab.")
        table_view(seri.round({"% dari total platform": 2}).rename(columns={"tanggal_wib": gran,
                                                                             "platform_label": "Platform"}))

    with card("segmen"):
        card_header(f"Komentar YouTube per {gran.lower()} dan segmen")
        yt = DATA["yt"].dropna(subset=["tanggal_wib"])
        segs = st.multiselect("Segmen", list(SEG_LABEL.values()), default=list(SEG_LABEL.values()), key="seg_tren")
        ys = yt[yt["segmen_label"].isin(segs)]
        if not ys.empty:
            s2 = fill_periods(ys, "segmen_label", freq)
            fig2 = px.bar(s2, x="tanggal_wib", y="Jumlah", color="segmen_label", color_discrete_map=SEG_COLOR,
                          labels={"tanggal_wib": gran, "segmen_label": "Segmen"})
            fig2.update_traces(marker_line=dict(color="white", width=1))
            show_fig(style_fig(fig2, 380))
            card_note("Batang bertumpuk: tinggi total = jumlah komentar semua segmen terpilih pada periode itu.")

    with card("video"):
        card_header("Profil tiap video", "Satu baris per video sumber komentar YouTube.")
        v = DATA["video"]
        if not v.empty:
            vt = pd.DataFrame({
                "Video": v["channel_title"],
                "Segmen": v["segment"].map(SEG_LABEL).fillna(v["segment"]),
                "Komentar": v["jumlah_komentar"],
                "Penulis unik": v["penulis_unik"],
                "Tanggal puncak": pd.to_datetime(v["tanggal_puncak"]).dt.strftime("%d %b %Y"),
                "Komentar di puncak": v["komentar_di_puncak"],
                "% 7 hari pertama": v["pct_7_hari_pertama"],
                "% negatif": v["pct_negatif"], "% netral": v["pct_netral"], "% positif": v["pct_positif"],
                "Rata-rata likes": v["rata_likes"], "Median likes": v["median_likes"],
            })
            html_table(vt, digits=1)
            with st.expander("Judul lengkap video"):
                html_table(v[["channel_title", "video_title"]].rename(columns={"channel_title": "Kanal",
                                                                               "video_title": "Judul"}))
        card_note("<b>% 7 hari pertama</b> dihitung dari komentar pertama yang terekam, bukan tanggal tayang video. "
                  "Komentar yang diambil per video dibatasi maksimal 450 komentar teratas.")

    with card("puncak"):
        card_header("Komentar terpopuler pada hari puncak", "Tiga komentar dengan likes terbanyak per video.")
        p = DATA["peak"]
        if not p.empty:
            seg_pilih = st.selectbox("Segmen", ["Semua"] + sorted(p["Segmen"].unique()), key="seg_peak")
            pv = p if seg_pilih == "Semua" else p[p["Segmen"] == seg_pilih]
            html_table(pv, badges={"Sentimen": SENT_BADGE}, max_height=520)


@st.cache_data
def top_ngrams(texts: tuple[str, ...], ngram: int, n: int, drop_generic: bool) -> pd.DataFrame:
    teks = [t for t in texts if isinstance(t, str) and t.strip()]
    if not teks:
        return pd.DataFrame(columns=["Istilah", "Frekuensi"])
    try:
        cv = CountVectorizer(ngram_range=(ngram, ngram), min_df=2)
        X = cv.fit_transform(teks)
    except ValueError:
        cv = CountVectorizer(ngram_range=(ngram, ngram), min_df=1)
        X = cv.fit_transform(teks)
    freq = pd.Series(np.asarray(X.sum(axis=0)).ravel(), index=cv.get_feature_names_out())
    if drop_generic:
        freq = freq[[not all(t in GENERIC_TERMS for t in term.split()) for term in freq.index]]
    freq = freq.sort_values(ascending=False).head(n)
    return freq.rename_axis("Istilah").reset_index(name="Frekuensi")


def page_kata() -> None:
    page_header("RQ2", "Kata Kunci & Subtema",
                "Unigram dan bigram dominan per korpus (teks hasil stemming) serta kategorisasi subtema berbasis kamus.")
    if missing_notice("yt", "xhe", "mend"):
        return
    yt = DATA["yt"]
    korpus = {f"YouTube · {lbl}": yt.loc[yt["segment"] == key, "text_stemmed"] for key, lbl in SEG_LABEL.items()}
    korpus["X Pendidikan Tinggi"] = DATA["xhe"]["text_stemmed"]
    korpus["YouTube 2024 (Mendeley)"] = DATA["mend"]["text_stemmed"]

    f1, f2, f3, f4 = st.columns([2.4, 1, 1, 1])
    pilih = f1.multiselect("Korpus", list(korpus), default=[k for k in korpus if k.startswith("YouTube ·")])
    with f2:
        jenis = seg_control("Jenis", ["Unigram", "Bigram"], "jenis")
    top_n = f3.slider("Top-N", 5, 30, 15)
    with f4:
        st.write("")
        drop = st.toggle("Sembunyikan 'ai'/'chatgpt'", value=True)
    ng = 1 if jenis == "Unigram" else 2

    if pilih:
        cols = st.columns(min(len(pilih), 3), gap="medium")
        for i, nama in enumerate(pilih):
            tbl = top_ngrams(tuple(korpus[nama].fillna("")), ng, top_n, drop)
            fig = px.bar(tbl, x="Frekuensi", y="Istilah", orientation="h", text="Frekuensi")
            fig.update_traces(marker_color=C["primary"], textposition="outside",
                              textfont=dict(size=11, color=C["muted"]), cliponaxis=False)
            fig.update_layout(yaxis=dict(autorange="reversed", title=""), xaxis_title="Frekuensi kemunculan")
            with cols[i % len(cols)]:
                with card(f"ng_{i}"):
                    card_header(nama, badge=badge(f"n = {fmt_num(len(korpus[nama]))}", "neutral"))
                    fig = style_fig(fig, 100 + 24 * len(tbl), legend=False)
                    fig.update_layout(margin=dict(r=36))
                    show_fig(fig)
        alert("info", "<b>Cara membaca:</b> frekuensi = total kemunculan istilah pada teks hasil stemming (satu komentar "
                      "dapat menyumbang lebih dari sekali). Istilah yang muncul di &lt; 2 dokumen dibuang. Panjang korpus "
                      "berbeda-beda, jadi bandingkan peringkat antar-korpus, bukan angka mentahnya.")

    with card("subtema"):
        card_header("% komentar yang menyebut tiap subtema", "Multi-label: satu komentar dapat memuat beberapa subtema.")
        sumber = {"YouTube Indonesia": yt, "X Pendidikan Tinggi": DATA["xhe"], "YouTube 2024 (Mendeley)": DATA["mend"]}
        baris = []
        for nama, d in sumber.items():
            tema = d["subtema"].fillna("Tidak terkategori").str.split(r" \| ")
            for t, cnt in tema.explode().value_counts().items():
                baris.append({"Sumber": nama, "Subtema": t, "% komentar": cnt / len(d) * 100, "Komentar": cnt,
                              "n sumber": len(d)})
        st_df = pd.DataFrame(baris)
        urut = ["Karier & Kekhawatiran PHK", "Pemrograman & Profesi IT", "Pendidikan & Integritas Akademik",
                "Tidak terkategori"]
        fig = px.bar(st_df, x="Subtema", y="% komentar", color="Sumber", barmode="group",
                     color_discrete_sequence=CAT_COLORS, category_orders={"Subtema": urut},
                     hover_data={"Komentar": True, "n sumber": True, "% komentar": ":.1f"})
        fig.update_traces(marker_line=dict(color="white", width=2))
        fig.update_layout(xaxis_title="")
        show_fig(style_fig(fig, 400))
        card_note("Pembagi = jumlah komentar pada sumber tersebut, sehingga jumlah persen per sumber bisa melebihi 100%. "
                  "Subtema ditentukan dengan kamus kata kunci sederhana.")
        table_view(st_df.round(2))

    with card("subtema_sent"):
        card_header("Subtema × sentimen × interaksi", "Satu baris per sumber × subtema. Likes hanya tersedia untuk YouTube Indonesia.")
        s = DATA["subtema"]
        if not s.empty:
            html_table(s.rename(columns={"tema": "Subtema", "rata_skor": "Rata-rata skor",
                                         "rata_likes": "Rata-rata likes", "median_likes": "Median likes",
                                         "pct_negatif": "% negatif", "pct_netral": "% netral",
                                         "pct_positif": "% positif"}))


def page_sentimen() -> None:
    page_header("RQ3", "Proporsi Sentimen Lintas Platform",
                "Distribusi kelas sentimen per sumber, per segmen YouTube, perbandingan terkendali, dan tren bulanan.")
    if missing_notice("prop", "yt", "uni"):
        return

    with card("prop"):
        card_header("Distribusi sentimen per sumber", "Data Gold final.")
        prop = DATA["prop"].copy()
        show_fig(stacked_sentiment(prop, "Sumber"))
        card_note("Setiap batang berjumlah 100% = seluruh komentar pada sumber itu. <b>X Pendidikan Tinggi (label acuan)</b> "
                  "memakai label manual, sedangkan baris lain memakai prediksi model. Baris Kaggle tidak disertakan "
                  "karena mayoritas berbahasa Inggris dan dilabeli VADER.")
        table_view(prop.round(2))

    with card("prop_seg"):
        card_header("Distribusi sentimen per segmen YouTube")
        seg = pct_by(DATA["yt"], "segmen_label")
        show_fig(stacked_sentiment(seg, "segmen_label", n_col="n"))
        card_note("Pembagi = jumlah komentar pada segmen tersebut (arahkan kursor untuk melihat n).")

    with card("ctrl"):
        card_header("Perbandingan terkendali", "Periode dan bahasa disamakan sebelum membandingkan platform.")
        ctrl, chi = DATA["ctrl"], DATA["chi"]
        if not ctrl.empty:
            html_table(ctrl, digits=1)
        if not chi.empty:
            st.html('<span class="text-eyebrow">Uji chi-square</span>')
            html_table(fmt_p(chi), digits=4)
        card_note("Uji chi-square memeriksa apakah distribusi tiga kelas sentimen berbeda antar-platform pada jendela "
                  "waktu yang sama. Cramér's V (0–1) mengukur besar perbedaan; p-value hanya menunjukkan apakah "
                  "perbedaan itu dapat dibedakan dari variasi acak. Perhatikan kolom n dan Metode label.")

    with card("tren_sent"):
        card_header("Sentimen per bulan")
        uni = DATA["uni"].dropna(subset=["tanggal_wib"])
        f1, f2, f3 = st.columns([2.2, 1.2, 1.2])
        plats = f1.multiselect("Platform", list(PLAT_LABEL.values()), default=list(PLAT_LABEL.values()),
                               key="plat_sent")
        min_n = f2.slider("Minimal komentar per bulan", 1, 50, 10)
        with f3:
            metrik = seg_control("Ukuran", ["Rata-rata skor", "% negatif"], "ukuran")
        ut = uni[uni["platform_label"].isin(plats)]
        tren = (ut.groupby([pd.Grouper(key="tanggal_wib", freq="MS"), "platform_label"])
                .agg(n=("sentiment_score", "size"), skor=("sentiment_score", "mean"),
                     pct_negatif=("sentiment_label", lambda s: (s == "negatif").mean() * 100)).reset_index())
        # Bulan kosong / di bawah ambang → NaN agar garis terputus, bukan menyambung lintas celah
        tren.loc[tren["n"] < min_n, ["skor", "pct_negatif"]] = np.nan
        lengkap = []
        for plat, g in tren.groupby("platform_label"):
            rng = pd.date_range(g["tanggal_wib"].min(), g["tanggal_wib"].max(), freq="MS")
            lengkap.append(g.set_index("tanggal_wib").reindex(rng).rename_axis("tanggal_wib").reset_index()
                           .assign(platform_label=plat))
        tren = pd.concat(lengkap, ignore_index=True) if lengkap else tren
        tren["n"] = tren["n"].fillna(0).astype(int)
        if tren["skor"].notna().any():
            ycol = "skor" if metrik == "Rata-rata skor" else "pct_negatif"
            fig = px.line(tren, x="tanggal_wib", y=ycol, color="platform_label", markers=True,
                          color_discrete_map=PLAT_COLOR, hover_data={"n": True},
                          labels={"tanggal_wib": "Bulan (WIB)", "platform_label": "Platform",
                                  "skor": "Rata-rata skor", "pct_negatif": "% negatif"})
            fig.update_traces(line_width=2, marker_size=6)
            if ycol == "skor":
                fig.add_hline(y=0, line_dash="dot", line_color=C["neutral_mid"], line_width=1)
            fig.update_layout(hovermode="x unified")
            show_fig(style_fig(fig, 400))
            card_note("Skor: −1 (negatif) … +1 (positif); untuk model transformer = P(positif) − P(negatif), untuk "
                      "VADER = skor compound. Kedua skala tidak identik. Bulan dengan jumlah komentar di bawah ambang "
                      "(atau tanpa komentar) dibiarkan kosong sehingga garis terputus.")
            table_view(tren.round({"skor": 3, "pct_negatif": 2}))
        else:
            alert("info", "Tidak ada bulan yang memenuhi ambang minimal komentar.")


def page_interaksi() -> None:
    page_header("RQ4", "Sentimen dan Interaksi Pengguna",
                "Sebaran likes, replies, dan retweet per kelas sentimen beserta uji korelasi.")
    if missing_notice("yt", "xk", "korelasi"):
        return
    opsi = {"YouTube Indonesia": (DATA["yt"], ["like_count", "reply_count"]),
            "X #ChatGPT (Kaggle)": (DATA["xk"], ["like_count", "reply_count", "retweet_count"])}
    f1, f2 = st.columns(2)
    nama = f1.selectbox("Dataset", list(opsi))
    d, metrik_list = opsi[nama]
    metrik = f2.selectbox("Metrik interaksi", metrik_list)
    d = d.dropna(subset=[metrik, "sentiment_label"]).copy()
    d["log1p"] = np.log1p(d[metrik])

    kiri, kanan = st.columns([1.5, 1], gap="medium")
    with kiri:
        with card("box"):
            card_header(f"Sebaran {metrik} per kelas sentimen", nama)
            fig = px.box(d, x="sentiment_label", y="log1p", color="sentiment_label", points="outliers",
                         category_orders={"sentiment_label": SENT_ORDER}, color_discrete_map=SENT_COLORS,
                         labels={"sentiment_label": "Sentimen", "log1p": f"log(1 + {metrik})"},
                         hover_data={metrik: True, "log1p": False})
            show_fig(style_fig(fig, 400, legend=False))
            card_note(f"Sumbu Y memakai log(1 + {metrik}) karena banyak komentar bernilai 0 dan sedikit yang sangat "
                      "tinggi. Kotak = rentang antarkuartil (25%–75%), garis di dalam kotak = median, titik = nilai di "
                      "luar 1,5×IQR.")
    with kanan:
        with card("desk"):
            card_header("Statistik deskriptif", f"{metrik} per kelas sentimen")
            desk = (d.groupby("sentiment_label")[metrik].agg(n="size", rata_rata="mean", median="median", maks="max")
                    .reindex(SENT_ORDER).reset_index().rename(columns={"sentiment_label": "Sentimen",
                                                                       "rata_rata": "Rata-rata", "median": "Median",
                                                                       "maks": "Maks"}))
            html_table(desk, badges={"Sentimen": SENT_BADGE}, digits=3)

    with card("kor"):
        card_header("Uji korelasi", nama)
        kor = DATA["korelasi"]
        html_table(fmt_p(kor[kor["Dataset"] == nama].drop(columns=["Dataset"])), digits=4)
        card_note("Spearman ρ (berbasis peringkat) dan Pearson r berkisar −1…+1; tanda = arah, besar = kekuatan hubungan "
                  "monotonik/linier. <b>Signifikan</b> hanya berarti p &lt; 0,05 — bukan ukuran besar efek dan bukan "
                  "bukti sebab-akibat.")


def page_validasi() -> None:
    page_header("Validasi & Etika", "Validasi Model & Etika Data",
                "Kinerja metode sentimen pada data acuan berlabel, status validasi manual, dan audit privasi.")
    clf = DATA["clf"]
    if not clf.empty:
        with card("clf"):
            card_header("Metrik per kelas pada data acuan", "X Pendidikan Tinggi · n = 1.059 tweet berlabel manual")
            metrik = seg_control("Metrik", ["f1-score", "precision", "recall"], "metrik_clf")
            kelas = clf[clf["Kelas"].isin(SENT_ORDER)]
            fig = px.bar(kelas, x="Kelas", y=metrik, color="Metode", barmode="group", text_auto=".2f",
                         color_discrete_sequence=CAT_COLORS, category_orders={"Kelas": SENT_ORDER},
                         hover_data={"support": True})
            fig.update_traces(marker_line=dict(color="white", width=2), textfont=dict(size=11),
                              textposition="outside", cliponaxis=False)
            fig.update_layout(yaxis_range=[0, 1.05])
            show_fig(style_fig(fig, 380))
            card_note("Precision = dari yang diprediksi kelas X, berapa yang benar. Recall = dari yang sebenarnya kelas X, "
                      "berapa yang tertangkap. F1 = rata-rata harmonik keduanya. Support = jumlah data acuan per kelas.")
            table_view(clf.round(4))

    m = DATA["manual"]
    terisi = GOLD_DIR / "gold_manual_validation_sheet_terisi.csv"
    if terisi.exists():
        m = pd.read_csv(terisi)

    def isi(col: str) -> int:
        return int(m[col].astype(str).str.strip().str.lower().isin(SENT_ORDER).sum()) if col in m else 0

    tl = SUMMARY.get("audit_privasi_tindak_lanjut", {})
    lolos = SUMMARY.get("audit_privasi_gold_lolos")
    n_m = len(m)
    stat_grid([
        {"label": "Sampel validasi manual", "value": fmt_num(n_m), "description": "Komentar YouTube, 10 per kelas prediksi"},
        {"label": "Terisi anotator 1", "value": f"{isi('label_anotator_1')}/{n_m}",
         "badge": badge("Selesai", "success") if n_m and isi("label_anotator_1") == n_m else badge("Belum", "warning")},
        {"label": "Terisi anotator 2", "value": f"{isi('label_anotator_2')}/{n_m}",
         "badge": badge("Selesai", "success") if n_m and isi("label_anotator_2") == n_m else badge("Belum", "warning")},
        {"label": "Spam judi dikarantina", "value": fmt_num(tl.get("spam_judi_dikarantina", {}).get("YouTube Indonesia", 0)),
         "description": "YouTube Indonesia · tahap Minggu ke-3"},
    ])
    alert("info", "Isi <code>gold_manual_validation_sheet.csv</code> secara terpisah oleh dua anggota, simpan sebagai "
                  "<code>gold_manual_validation_sheet_terisi.csv</code>, lalu jalankan ulang notebook 9.5 &amp; 10.1.")

    with card("privasi"):
        card_header("Audit privasi & penyaringan",
                    badge=badge("Lolos", "success") if lolos else badge("Belum lolos", "warning"))
        if lolos is True:
            alert("success", "Audit privasi Gold lolos: tidak ditemukan pola @handle, email, atau nomor telepon.")
        elif lolos is False:
            alert("warning", "Audit privasi Gold belum lolos.")
        st.html('<div class="list-group">'
                + "".join(f'<div class="list-group__item" style="grid-template-columns:28px 1fr">'
                          f'<span class="text-muted">{i}</span><div>{t}</div></div>' for i, t in enumerate([
                              "ID penulis diganti <i>hash</i> SHA-256 bersalt (<code>author_hash</code>); salt tidak "
                              "disimpan di repositori.",
                              "Pola <code>@handle</code>, email, dan nomor telepon di-<i>mask</i> menjadi "
                              "<code>@USER</code> / <code>[EMAIL]</code> / <code>[PHONE]</code>.",
                              f"Baris yang di-<i>mask</i> ulang pada tahap Gold: {esc(tl.get('baris_dimask_ulang', '–'))}.",
                              "Kolom <code>author_hash</code> tidak ikut dipublikasikan pada layer Gold (mencegah re-identifikasi).",
                              "Rujukan: UU PDP No. 27/2022 dan SE Menkominfo No. 9/2023."], start=1))
                + "</div>")
        if not DATA["spam"].empty:
            table_view(DATA["spam"], "Lihat contoh komentar spam yang dikarantina")


def page_jelajah() -> None:
    page_header("Data", "Jelajah Data", "Telusuri teks dan label sentimen pada layer Gold gabungan.")
    uni = DATA["uni"]
    if missing_notice("uni"):
        return
    with card("filter"):
        f1, f2, f3 = st.columns(3)
        plats = f1.multiselect("Platform", list(PLAT_LABEL.values()), default=list(PLAT_LABEL.values()), key="plat_j")
        sents = f2.multiselect("Sentimen", SENT_ORDER, default=SENT_ORDER)
        temas = f3.multiselect("Subtema utama", sorted(uni["subtema_utama"].dropna().unique()))
        kata = st.text_input("Cari kata dalam teks", placeholder="mis. skripsi, phk, coding …")
    d = uni[uni["platform_label"].isin(plats) & uni["sentiment_label"].isin(sents)]
    if temas:
        d = d[d["subtema_utama"].isin(temas)]
    if kata.strip():
        d = d[d["text_clean"].str.contains(kata.strip(), case=False, na=False, regex=False)]
    kol = {"platform_label": "Platform", "segment": "Segmen", "tanggal_wib": "Tanggal (WIB)", "text_clean": "Teks",
           "sentiment_label": "Sentimen", "sentiment_score": "Skor", "like_count": "Likes", "reply_count": "Replies",
           "subtema": "Subtema", "metode_sentimen": "Metode"}
    tampil = d[list(kol)].rename(columns=kol).sort_values("Tanggal (WIB)", ascending=False)
    with card("hasil"):
        card_header("Hasil", badge=badge(f"{fmt_num(len(tampil))} baris", "primary"))
        st.dataframe(tampil, width="stretch", hide_index=True, height=520,
                     column_config={"Teks": st.column_config.TextColumn(width="large"),
                                    "Skor": st.column_config.NumberColumn(format="%.3f")})
        st.download_button("Unduh hasil filter (CSV)", tampil.to_csv(index=False).encode("utf-8"),
                           file_name="jelajah_filter.csv", mime="text/csv", icon=":material/download:")


# ── Navigasi (sidebar app shell) ───────────────────────────────────────────────
st.html(STISLA_CSS)
logo = ROOT / "assets" / "logo.svg"
if logo.exists():
    st.logo(str(logo), size="large")

pg = st.navigation({
    "Ikhtisar": [
        st.Page(page_ringkasan, title="Ringkasan", icon=":material/space_dashboard:", default=True),
    ],
    "Analisis": [
        st.Page(page_tren, title="Tren Waktu", icon=":material/show_chart:", url_path="tren"),
        st.Page(page_kata, title="Kata Kunci & Subtema", icon=":material/text_fields:", url_path="kata"),
        st.Page(page_sentimen, title="Sentimen", icon=":material/donut_large:", url_path="sentimen"),
        st.Page(page_interaksi, title="Interaksi", icon=":material/thumb_up:", url_path="interaksi"),
    ],
    "Data & Etika": [
        st.Page(page_validasi, title="Validasi & Etika", icon=":material/verified_user:", url_path="validasi"),
        st.Page(page_jelajah, title="Jelajah Data", icon=":material/table_view:", url_path="jelajah"),
    ],
})
pg.run()
