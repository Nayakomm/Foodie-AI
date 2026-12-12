# ============================================================
# FOODIE AI - INDIAN FOOD DISCOVERY & RECOMMENDATION PLATFORM
# Streamlit | TF-IDF | Cosine Similarity
# Requires a recent Streamlit (keyed containers): pip install -U streamlit
# ============================================================

import re
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Foodie AI | Indian Food Discovery",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "indian_food.csv"

PAGES = ["Home", "Explore", "Recommendations", "About"]


# ============================================================
# 2. DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0B0A09;
        --surface: #141210;
        --surface-2: #1B1815;
        --border: rgba(255,255,255,.08);
        --border-strong: rgba(255,255,255,.15);
        --text: #F4F1EC;
        --muted: #A39B91;
        --accent: #F97316;
        --accent-soft: #FDBA74;
    }

    html, body, [class*="css"], button, input, textarea {
        font-family: 'Manrope', -apple-system, 'Segoe UI', sans-serif;
    }

    .stApp {background: var(--bg); color: var(--text);}

    /* Hide Streamlit chrome */
    #MainMenu, footer {visibility: hidden;}
    [data-testid="stToolbar"], [data-testid="stDecoration"],
    [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {display: none;}
    header[data-testid="stHeader"] {display: none !important;}

    .block-container {
        max-width: 1240px;
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3, h4 {color: var(--text); letter-spacing: -0.02em;}

    /* ---------- Top navigation bar ---------- */
    .st-key-navbar {
        border-bottom: 1px solid var(--border);
        padding-bottom: 14px;
    }

    .st-key-navbar [data-testid="stHorizontalBlock"] {align-items: center;}

    .brand-wrap {display: flex; align-items: center; gap: 14px;}

    .brand-logo {
        width: 44px; height: 44px;
        border-radius: 50%;
        background: var(--surface-2);
        border: 1px solid var(--border-strong);
        display: flex; align-items: center; justify-content: center;
        font-size: 20px;
    }

    .brand-name {
        font-size: 16px; font-weight: 800;
        letter-spacing: .02em; line-height: 1.2;
    }

    .brand-sub {font-size: 11.5px; color: var(--muted); margin-top: 2px;}

    .nav-right {
        display: flex; align-items: center;
        justify-content: flex-end; gap: 14px;
    }

    .nav-meta {font-size: 13px; color: var(--muted);}

    .nav-pill {
        font-size: 14px; font-weight: 700;
        border: 1px solid var(--border-strong);
        border-radius: 999px;
        padding: 10px 20px;
        background: rgba(255,255,255,.03);
    }

    div[role="radiogroup"] {
        display: flex;
        justify-content: center;
        gap: 6px;
        background: transparent;
        border: 0;
        padding: 0;
    }

    div[role="radiogroup"] label {
        padding: 9px 16px;
        margin: 0;
        border-radius: 999px;
        color: var(--muted);
        cursor: pointer;
        transition: all .2s ease;
    }

    /* hide the radio dot (works across Streamlit versions) */
    div[role="radiogroup"] label > div:first-child:not(:has(p)) {display: none;}
    div[role="radiogroup"] label > div > div:first-child:not([data-testid="stMarkdownContainer"]) {display: none;}

    div[role="radiogroup"] label p {
        white-space: nowrap;
        color: inherit; font-size: 14px; font-weight: 600;
    }

    div[role="radiogroup"] label:hover {
        color: var(--text); background: rgba(255,255,255,.04);
    }

    div[role="radiogroup"] label:has(input:checked) {
        background: rgba(255,255,255,.09);
        color: #fff;
        box-shadow: inset 0 0 0 1px var(--border-strong);
    }

    /* ---------- Hero ---------- */
    .st-key-hero {
        background:
            radial-gradient(900px 520px at 0% 0%, rgba(190, 105, 12, .40), transparent 62%),
            radial-gradient(760px 520px at 100% 100%, rgba(75, 65, 150, .34), transparent 62%),
            #100E0C;
        border: 1px solid var(--border);
        border-radius: 30px;
        padding: 56px 52px;
        margin-top: 28px;
    }

    .eyebrow {
        color: var(--accent-soft);
        font-size: 12px; font-weight: 700;
        letter-spacing: .2em; text-transform: uppercase;
        margin-bottom: 18px;
    }

    .hero-title {
        font-size: clamp(36px, 4.6vw, 60px);
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.035em;
        margin: 0 0 22px;
        color: #fff;
    }

    .hero-title span {color: var(--accent);}

    .hero-text {
        color: #CFC8BE;
        font-size: 16px; line-height: 1.7;
        max-width: 540px; margin: 0 0 26px;
    }

    .hero-text b {color: #fff;}

    .stat-row {display: flex; gap: 14px; margin-top: 34px; flex-wrap: wrap;}

    .stat {
        flex: 1; min-width: 120px;
        background: rgba(255,255,255,.05);
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 18px 20px;
        backdrop-filter: blur(8px);
    }

    .stat b {display: block; font-size: 28px; font-weight: 800; color: #fff;}
    .stat span {font-size: 12.5px; color: var(--muted);}

    .glass {
        background: rgba(255,255,255,.05);
        border: 1px solid var(--border);
        border-radius: 28px;
        padding: 18px;
        backdrop-filter: blur(14px);
    }

    .hero-photo {
        aspect-ratio: 5 / 4;
        border-radius: 20px;
        background-color: #231D18;
        background-size: cover;
        background-position: center;
    }

    .hero-photo.noimg {
        display: flex; align-items: center; justify-content: center;
        font-size: 64px;
        background-image: linear-gradient(135deg, #2D241C, #17130F);
    }

    .mini-row {
        display: grid; grid-template-columns: repeat(3, 1fr);
        gap: 12px; margin-top: 14px;
    }

    .mini {
        background: rgba(255,255,255,.06);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 14px 16px;
    }

    .mini b {display: block; font-size: 14px; color: #fff;}
    .mini span {font-size: 11.5px; color: var(--muted);}

    .note {
        display: flex; align-items: center; gap: 12px;
        margin-top: 12px;
        background: rgba(255,255,255,.06);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 12px 16px;
    }

    .note-ico {
        width: 36px; height: 36px; border-radius: 50%;
        background: rgba(255,255,255,.08);
        display: flex; align-items: center; justify-content: center;
    }

    .note b {display: block; font-size: 13.5px;}
    .note span {font-size: 12px; color: var(--muted);}

    /* ---------- Sections ---------- */
    .sec {margin-top: 76px;}

    .eyebrow-s {
        color: var(--accent);
        font-size: 12px; font-weight: 700;
        letter-spacing: .18em; text-transform: uppercase;
    }

    .sec-title {
        font-size: clamp(26px, 3vw, 38px);
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.15;
        margin: 8px 0 26px;
        color: #fff;
    }

    .page-title {
        font-size: clamp(30px, 4vw, 46px);
        font-weight: 800;
        letter-spacing: -0.035em;
        margin: 34px 0 6px;
        color: #fff;
    }

    .page-title span {color: var(--accent);}

    .page-description {color: var(--muted); font-size: 15px; margin-bottom: 26px;}

    /* ---------- Dish cards ---------- */
    .dish-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 24px;
    }

    .dish-grid .dish {transition: transform .25s ease;}
    .dish-grid .dish:hover {transform: translateY(-6px);}

    .dish-img {
        position: relative;
        aspect-ratio: 5 / 6;
        border-radius: 20px;
        overflow: hidden;
        background: #1F1B17;
    }

    .dish-photo {
        position: absolute; inset: 0;
        background-size: cover;
        background-position: center;
        transition: transform .6s ease;
    }

    .dish-photo.noimg {
        display: flex; align-items: center; justify-content: center;
        font-size: 48px;
        background-image: linear-gradient(135deg, #2D241C, #17130F);
    }

    .dish:hover .dish-photo {transform: scale(1.07);}

    .dish-shade {
        position: absolute; inset: 0;
        background: linear-gradient(180deg, rgba(0,0,0,.18) 0%, transparent 35%, rgba(0,0,0,.78) 100%);
    }

    .dish-badge, .dish-diet {
        position: absolute; top: 14px; left: 14px;
        display: inline-flex; align-items: center; gap: 6px;
        font-size: 11.5px; font-weight: 700;
        color: #fff;
        background: rgba(10,9,8,.62);
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 999px;
        padding: 5px 11px;
        backdrop-filter: blur(8px);
    }

    .dish-badge {
        background: var(--accent); color: #1A0C03; border: 0;
        text-transform: uppercase; letter-spacing: .06em; font-size: 11px;
    }

    .dish-diet::before {
        content: ""; width: 7px; height: 7px; border-radius: 50%;
        background: #9AA0A6;
    }

    .dish-diet.veg::before {background: #4CC764;}
    .dish-diet.nonveg::before {background: #EF5B48;}

    .dish-time {
        position: absolute; left: 16px; bottom: 14px;
        font-size: 14px; font-weight: 700; color: #fff;
    }

    .dish-name {font-size: 17px; font-weight: 700; margin-top: 16px; color: #fff; line-height: 1.3;}
    .dish-meta {font-size: 13px; color: var(--muted); margin-top: 4px;}
    .dish-desc {font-size: 12.5px; color: #8B8379; margin-top: 8px; line-height: 1.55;}

    .score-row {display: flex; align-items: baseline; gap: 8px; margin-top: 14px;}
    .score-val {font-size: 28px; font-weight: 800; color: var(--accent); letter-spacing: -0.02em;}
    .score-lbl {font-size: 12px; color: var(--muted);}

    .bar {
        height: 6px; background: rgba(255,255,255,.08);
        border-radius: 99px; margin-top: 8px; overflow: hidden;
    }

    .bar i {
        display: block; height: 100%;
        background: linear-gradient(90deg, #F97316, #FDBA74);
        border-radius: 99px;
    }

    a.source-link, a.source-link:visited {
        display: inline-block; margin-top: 10px;
        color: #6F675E !important; font-size: 10.5px; text-decoration: none !important;
    }

    a.source-link:hover {color: var(--accent) !important;}

    div[class*="st-key-card_"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 26px;
        padding: 14px;
        transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
    }

    div[class*="st-key-card_"]:hover {
        transform: translateY(-4px);
        border-color: rgba(249,115,22,.5);
        box-shadow: 0 18px 44px rgba(0,0,0,.45);
    }

    /* ---------- Features, quote, CTA ---------- */
    .feat-grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px;}

    .feat {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 28px;
    }

    .feat-ico {
        width: 46px; height: 46px; border-radius: 14px;
        background: rgba(249,115,22,.14);
        display: flex; align-items: center; justify-content: center;
        font-size: 21px; margin-bottom: 18px;
    }

    .feat b {font-size: 17px; color: #fff;}
    .feat p {color: var(--muted); font-size: 14px; line-height: 1.65; margin: 8px 0 0;}

    .quote {text-align: center; max-width: 840px; margin: 84px auto 0;}

    .quote-text {
        font-size: clamp(24px, 3.2vw, 38px);
        font-weight: 700; line-height: 1.25;
        letter-spacing: -0.025em; color: #fff;
        margin: 14px 0 18px;
    }

    .quote-by {font-size: 12px; letter-spacing: .16em; text-transform: uppercase; color: var(--muted);}

    .st-key-cta {
        background:
            radial-gradient(620px 280px at 12% 110%, rgba(249,115,22,.26), transparent 70%),
            linear-gradient(180deg, #1D1917, #141210);
        border: 1px solid var(--border);
        border-radius: 30px;
        padding: 60px 24px 56px;
        text-align: center;
        margin-top: 76px;
    }

    .cta-text {
        color: var(--muted); font-size: 15px; line-height: 1.7;
        max-width: 520px; margin: -10px auto 26px;
    }

    /* ---------- Controls ---------- */
    .stButton > button, .stDownloadButton > button {
        border-radius: 999px;
        min-height: 46px;
        font-weight: 700;
        font-size: 14px;
        width: 100%;
        transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
    }

    .stButton > button p, .stDownloadButton > button p {color: inherit;}

    button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: var(--accent);
        color: #1A0C03;
        border: 0;
        box-shadow: 0 8px 26px rgba(249,115,22,.35);
    }

    button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
        background: #FB8A3C; color: #1A0C03; border: 0;
        transform: translateY(-2px);
        box-shadow: 0 12px 32px rgba(249,115,22,.5);
    }

    button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {
        background: rgba(255,255,255,.04);
        color: var(--text);
        border: 1px solid var(--border-strong);
    }

    button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {
        background: rgba(255,255,255,.1);
        border-color: rgba(255,255,255,.3);
        color: #fff;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"] {
        background: var(--surface) !important;
        color: var(--text) !important;
        border-color: var(--border-strong) !important;
        border-radius: 14px !important;
    }

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input {
        color: var(--text) !important;
        -webkit-text-fill-color: var(--text);
    }

    div[data-baseweb="select"] svg {fill: var(--muted);}

    div[data-baseweb="popover"] ul,
    div[data-baseweb="popover"] li {
        background: var(--surface-2) !important;
        color: var(--text) !important;
    }

    div[data-baseweb="popover"] li:hover {background: rgba(255,255,255,.08) !important;}

    div[data-testid="stSlider"] [role="slider"] {background-color: var(--accent) !important;}
    div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {color: var(--accent) !important;}

    .stTextInput input:focus {border-color: var(--accent);}

    label[data-testid="stWidgetLabel"] p {
        color: var(--muted); font-size: 13px; font-weight: 600;
    }

    div[data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 14px;
        background: transparent;
        margin-top: 12px;
    }

    /* ---------- Footer ---------- */
    .footer {
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 14px;
        border-top: 1px solid var(--border);
        margin-top: 80px; padding: 26px 4px 8px;
        color: var(--muted); font-size: 12.5px;
    }

    .foot-brand {font-weight: 800; color: #fff; font-size: 14px; letter-spacing: .02em;}
    .foot-links {display: flex; gap: 22px;}

    @media (max-width: 900px) {
        .dish-grid {grid-template-columns: repeat(2, 1fr); gap: 16px;}
        .feat-grid {grid-template-columns: 1fr;}
    }

    @media (max-width: 700px) {
        .block-container {padding-left: 1rem; padding-right: 1rem;}
        .st-key-hero {padding: 30px 20px;}
        .nav-right {display: none;}
        div[role="radiogroup"] {flex-wrap: wrap;}
        .footer {flex-direction: column; align-items: flex-start;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. LOAD AND CLEAN DATASET
# ============================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}\n"
            "Make sure indian_food.csv is inside the dataset folder."
        )

    data = pd.read_csv(DATA_PATH)

    required = [
        "name", "ingredients", "diet", "prep_time", "cook_time",
        "flavor_profile", "course", "state", "region",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")

    data = data.drop_duplicates()
    data = data.dropna(subset=["name"])
    data["name"] = data["name"].astype(str).str.strip()
    data = data[data["name"] != ""]
    data = data.drop_duplicates(subset=["name"], keep="first")

    text_columns = [
        "name", "ingredients", "diet", "course",
        "region", "state", "flavor_profile",
    ]

    for column in text_columns:
        data[column] = data[column].fillna("Unknown").astype(str).str.strip()
        data[column] = data[column].replace("", "Unknown")

    for column in ["region", "flavor_profile", "state"]:
        data[column] = data[column].replace("-1", "Unknown")

    for column in ["prep_time", "cook_time"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data.loc[data[column] < 0, column] = np.nan

    return data.reset_index(drop=True)


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset error: {error}")
    st.info("Expected structure: dataset/indian_food.csv")
    st.stop()


# ============================================================
# 4. INGREDIENT PROCESSING AND ML MODEL
# ============================================================

def clean_ingredients(value):
    value = str(value).lower()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def format_minutes(value):
    if pd.isna(value):
        return "Not available"
    return f"{int(value)} min"


def total_time(prep, cook):
    values = [v for v in (prep, cook) if pd.notna(v)]
    if not values:
        return ""
    return f"⏱ {int(sum(values))} min"


df["cleaned_ingredients"] = df["ingredients"].apply(clean_ingredients)


@st.cache_resource
def create_similarity(ingredient_texts):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(list(ingredient_texts))
    return cosine_similarity(matrix)


similarity_matrix = create_similarity(tuple(df["cleaned_ingredients"]))


# ============================================================
# 5. FOOD IMAGE LOOKUP
# ============================================================

KNOWN_IMAGES = {
    "biryani": {
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/a/a4/Biryani_with_raita.jpg/960px-Biryani_with_raita.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Biryani_with_raita.jpg",
    },
    "masala dosa": {
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/3/35/Benne_Masala_Dosa.jpg/960px-Benne_Masala_Dosa.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Benne_Masala_Dosa.jpg",
    },
    "butter chicken": {
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b8/2020-02-22_20_57_16_Butter_chicken_in_tomato_sauce_with_fenugreek_at_Karma_Modern_Indian_in_Washington%2C_D.C.jpg/960px-2020-02-22_20_57_16_Butter_chicken_in_tomato_sauce_with_fenugreek_at_Karma_Modern_Indian_in_Washington%2C_D.C.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:2020-02-22_20_57_16_Butter_chicken_in_tomato_sauce_with_fenugreek_at_Karma_Modern_Indian_in_Washington,_D.C.jpg",
    },
    "chole bhature": {
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/4/42/Chole_Bhature-01.jpg/960px-Chole_Bhature-01.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Chole_Bhature-01.jpg",
    },
}


@st.cache_data(ttl=21600, show_spinner=False)
def get_food_image(food_name):
    key = str(food_name).strip().lower()

    if key in KNOWN_IMAGES:
        return KNOWN_IMAGES[key]

    api_url = "https://commons.wikimedia.org/w/api.php"
    headers = {
        "User-Agent": "FoodieAIRecommendationApp/1.0 (educational project)"
    }

    query_variants = [
        f'"{food_name}" Indian food',
        f"{food_name} Indian dish",
    ]

    food_words = set(re.findall(r"[a-z0-9]+", key))
    if not food_words:
        return None

    for query in query_variants:
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": 20,
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": 700,
            "format": "json",
        }

        try:
            response = requests.get(
                api_url,
                params=params,
                headers=headers,
                timeout=8,
            )
            response.raise_for_status()
            pages = response.json().get("query", {}).get("pages", {})

            candidates = []

            for page in pages.values():
                title = page.get("title", "").lower()
                title_words = set(re.findall(r"[a-z0-9]+", title))
                overlap = len(food_words & title_words) / len(food_words)

                if overlap < 0.5:
                    continue

                image_info_list = page.get("imageinfo", [])
                if not image_info_list:
                    continue

                image_info = image_info_list[0]
                image_url = (
                    image_info.get("thumburl")
                    or image_info.get("url")
                )

                if image_url:
                    candidates.append({
                        "score": overlap,
                        "url": image_url,
                        "page": image_info.get("descriptionurl"),
                    })

            if candidates:
                candidates.sort(
                    key=lambda item: item["score"],
                    reverse=True,
                )
                best = candidates[0]
                return {
                    "url": best["url"],
                    "page": best["page"],
                }

        except (requests.RequestException, ValueError, TypeError, KeyError):
            continue

    return None


# ============================================================
# 6. HTML COMPONENT HELPERS
# ============================================================

def css_url(url):
    """Make an image URL safe to place inside style="background-image:url('...')"."""
    cleaned = (
        str(url)
        .replace("'", "%27")
        .replace("(", "%28")
        .replace(")", "%29")
    )
    return escape(cleaned, quote=True)


def diet_class(diet):
    text = str(diet).lower()
    if "non" in text:
        return "nonveg"
    if "veg" in text:
        return "veg"
    return ""


def dish_card_html(
    name,
    course,
    region,
    diet=None,
    minutes_text="",
    badge=None,
    score=None,
    description=None,
):
    image = get_food_image(name)
    has_image = bool(image and image.get("url"))

    if has_image:
        photo = (
            f'<div class="dish-photo" '
            f'style="background-image:url(\'{css_url(image["url"])}\')"></div>'
        )
    else:
        photo = '<div class="dish-photo noimg">🍛</div>'

    if badge:
        top_chip = f'<span class="dish-badge">{escape(str(badge))}</span>'
    elif diet:
        top_chip = (
            f'<span class="dish-diet {diet_class(diet)}">'
            f'{escape(str(diet).title())}</span>'
        )
    else:
        top_chip = ""

    parts = [
        '<div class="dish">',
        '<div class="dish-img">',
        photo,
        '<div class="dish-shade"></div>',
        top_chip,
        f'<span class="dish-time">{escape(minutes_text)}</span>' if minutes_text else "",
        "</div>",
        f'<div class="dish-name">{escape(str(name))}</div>',
        f'<div class="dish-meta">{escape(str(course))} · {escape(str(region))}</div>',
    ]

    if description:
        short = str(description)
        if len(short) > 72:
            short = short[:72].rsplit(",", 1)[0] + "…"
        parts.append(f'<div class="dish-desc">{escape(short)}</div>')

    if score is not None:
        width = max(0.0, min(float(score), 100.0))
        parts.append(
            f'<div class="score-row"><span class="score-val">{width:.1f}%</span>'
            '<span class="score-lbl">ingredient match</span></div>'
            f'<div class="bar"><i style="width:{width:.1f}%"></i></div>'
        )

    if has_image and image.get("page"):
        parts.append(
            f'<a class="source-link" href="{escape(image["page"], quote=True)}" '
            'target="_blank" rel="noopener noreferrer">'
            "Photo: Wikimedia Commons ↗</a>"
        )

    parts.append("</div>")
    return "".join(parts)


def go(target):
    st.session_state["page"] = target


# ============================================================
# 7. RECOMMENDATION FUNCTION
# ============================================================

def recommend_food(
    food_name,
    top_n=5,
    selected_diet="All",
    selected_course="All",
    selected_region="All",
):
    matches = df.index[df["name"] == food_name]

    if len(matches) == 0:
        return pd.DataFrame()

    food_index = int(matches[0])
    scores = list(enumerate(similarity_matrix[food_index]))
    scores.sort(key=lambda item: item[1], reverse=True)

    recommendations = []

    for index, score in scores:
        if index == food_index:
            continue

        food = df.iloc[index]

        if selected_diet != "All" and food["diet"] != selected_diet:
            continue
        if selected_course != "All" and food["course"] != selected_course:
            continue
        if selected_region != "All" and food["region"] != selected_region:
            continue

        recommendations.append({
            "Food Name": food["name"],
            "Diet": food["diet"],
            "Course": food["course"],
            "Region": food["region"],
            "Ingredients": food["ingredients"],
            "Preparation Time": food["prep_time"],
            "Cooking Time": food["cook_time"],
            "Similarity Score": round(float(score) * 100, 2),
        })

        if len(recommendations) >= top_n:
            break

    return pd.DataFrame(recommendations)


# ============================================================
# 8. TOP NAVIGATION BAR
# ============================================================

if "page" not in st.session_state:
    st.session_state["page"] = "Home"

with st.container(key="navbar"):
    nav_left, nav_mid, nav_right = st.columns([2, 4.4, 2])

    with nav_left:
        st.markdown(
            '<div class="brand-wrap">'
            '<div class="brand-logo">🍛</div>'
            '<div><div class="brand-name">FOODIE AI</div>'
            '<div class="brand-sub">Discover · Explore · Match</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    with nav_mid:
        page = st.radio(
            "Main navigation",
            PAGES,
            horizontal=True,
            label_visibility="collapsed",
            key="page",
        )

    with nav_right:
        st.markdown(
            '<div class="nav-right">'
            '<span class="nav-meta">Indian cuisine</span>'
            f'<span class="nav-pill">{len(df):,} dishes</span>'
            "</div>",
            unsafe_allow_html=True,
        )


# ============================================================
# 9. HOME PAGE
# ============================================================

if page == "Home":
    region_count = df.loc[df["region"] != "Unknown", "region"].nunique()
    course_count = df.loc[df["course"] != "Unknown", "course"].nunique()

    hero_image = KNOWN_IMAGES["biryani"]
    hero_photo_html = (
        f'<div class="hero-photo" '
        f'style="background-image:url(\'{css_url(hero_image["url"])}\')"></div>'
    )

    with st.container(key="hero"):
        hero_left, hero_right = st.columns([1.1, 1], gap="large")

        with hero_left:
            st.markdown(
                '<div class="eyebrow">Indian food discovery</div>'
                '<h1 class="hero-title">Find your next favourite '
                "<span>Indian dish.</span></h1>"
                f'<p class="hero-text">Browse <b>{len(df):,} regional dishes</b> '
                "from across India, then let ingredient-based matching suggest "
                "what to cook or order next.</p>",
                unsafe_allow_html=True,
            )

            btn1, btn2, _ = st.columns([1.15, 1.4, 0.8])
            with btn1:
                st.button(
                    "Start exploring",
                    type="primary",
                    key="hero_explore",
                    on_click=go,
                    args=("Explore",),
                )
            with btn2:
                st.button(
                    "Get recommendations",
                    key="hero_recs",
                    on_click=go,
                    args=("Recommendations",),
                )

            st.markdown(
                '<div class="stat-row">'
                f'<div class="stat"><b>{len(df):,}</b><span>Dishes</span></div>'
                f'<div class="stat"><b>{region_count}</b><span>Regions</span></div>'
                f'<div class="stat"><b>{course_count}</b><span>Course types</span></div>'
                "</div>",
                unsafe_allow_html=True,
            )

        with hero_right:
            st.markdown(
                '<div class="glass">'
                f"{hero_photo_html}"
                '<div class="mini-row">'
                '<div class="mini"><b>Explore</b><span>Search &amp; filter</span></div>'
                '<div class="mini"><b>Match</b><span>By ingredients</span></div>'
                '<div class="mini"><b>Download</b><span>Results as CSV</span></div>'
                "</div>"
                '<div class="note"><div class="note-ico">✨</div>'
                "<div><b>Recommendations in seconds</b>"
                "<span>Pick a dish and get similar ones instantly</span></div></div>"
                f'<a class="source-link" href="{escape(hero_image["page"], quote=True)}" '
                'target="_blank" rel="noopener noreferrer">'
                "Photo: Wikimedia Commons ↗</a>"
                "</div>",
                unsafe_allow_html=True,
            )

    # ---------- Curated dishes ----------
    popular_names = ["Biryani", "Masala Dosa", "Butter Chicken", "Chole Bhature"]
    popular_foods = []

    for requested_name in popular_names:
        exact = df[df["name"].str.casefold() == requested_name.casefold()]

        if not exact.empty:
            popular_foods.append(exact.iloc[0]["name"])
            continue

        partial = df[
            df["name"].str.contains(
                requested_name,
                case=False,
                regex=False,
                na=False,
            )
        ]

        if not partial.empty:
            popular_foods.append(partial.iloc[0]["name"])

    if popular_foods:
        cards_html = []

        for food_name in popular_foods:
            info = df[df["name"] == food_name].iloc[0]
            cards_html.append(
                dish_card_html(
                    info["name"],
                    info["course"],
                    info["region"],
                    diet=info["diet"],
                    minutes_text=total_time(info["prep_time"], info["cook_time"]),
                    description=info["ingredients"],
                )
            )

        st.markdown(
            '<div class="sec"><div class="eyebrow-s">The selection</div>'
            '<div class="sec-title">Popular dishes</div>'
            f'<div class="dish-grid">{"".join(cards_html)}</div></div>',
            unsafe_allow_html=True,
        )

    # ---------- Features ----------
    st.markdown(
        '<div class="sec"><div class="eyebrow-s">Why Foodie AI</div>'
        '<div class="sec-title">Built around what is on the plate</div>'
        '<div class="feat-grid">'
        '<div class="feat"><div class="feat-ico">🧪</div><b>Ingredient matching</b>'
        "<p>Every dish is turned into a vector of its ingredients, so similar "
        "recipes surface even when their names look nothing alike.</p></div>"
        '<div class="feat"><div class="feat-ico">🎛️</div><b>Filters that fit</b>'
        "<p>Narrow results by diet, course and region to get suggestions that "
        "match how you actually want to eat.</p></div>"
        '<div class="feat"><div class="feat-ico">🗺️</div><b>Regional range</b>'
        "<p>Explore dishes from every corner of the country, with preparation "
        "and cooking times shown wherever they are known.</p></div>"
        "</div></div>",
        unsafe_allow_html=True,
    )

    # ---------- Quote band ----------
    st.markdown(
        '<div class="quote"><div class="eyebrow-s">Our approach</div>'
        '<div class="quote-text">Similar ingredients tell you more about a dish '
        "than its name ever will.</div>"
        '<div class="quote-by">TF-IDF · Cosine similarity</div></div>',
        unsafe_allow_html=True,
    )

    # ---------- Call to action ----------
    with st.container(key="cta"):
        st.markdown(
            '<div class="eyebrow-s">Get started</div>'
            '<div class="sec-title">Ready to find your next dish?</div>'
            '<p class="cta-text">Choose a dish you already love and see which '
            "others share its ingredients.</p>",
            unsafe_allow_html=True,
        )
        _, cta_mid, _ = st.columns([2, 1.3, 2])
        with cta_mid:
            st.button(
                "Try recommendations",
                type="primary",
                key="cta_btn",
                on_click=go,
                args=("Recommendations",),
            )


# ============================================================
# 10. EXPLORE PAGE
# ============================================================

elif page == "Explore":
    st.markdown(
        '<div class="page-title">Explore <span>dishes</span></div>'
        '<div class="page-description">'
        "Search and filter traditional dishes from across India."
        "</div>",
        unsafe_allow_html=True,
    )

    search = st.text_input(
        "Search",
        placeholder="Search by dish name, e.g. Biryani, Dosa, Paneer",
    )

    filter1, filter2, filter3 = st.columns(3)

    with filter1:
        diet_filter = st.selectbox("Diet", ["All"] + sorted(df["diet"].unique()))

    with filter2:
        course_filter = st.selectbox("Course", ["All"] + sorted(df["course"].unique()))

    with filter3:
        region_filter = st.selectbox("Region", ["All"] + sorted(df["region"].unique()))

    filtered = df.copy()

    if search.strip():
        filtered = filtered[
            filtered["name"].str.contains(
                search.strip(),
                case=False,
                regex=False,
                na=False,
            )
        ]

    if diet_filter != "All":
        filtered = filtered[filtered["diet"] == diet_filter]

    if course_filter != "All":
        filtered = filtered[filtered["course"] == course_filter]

    if region_filter != "All":
        filtered = filtered[filtered["region"] == region_filter]

    st.caption(f"{len(filtered)} dishes found")

    if filtered.empty:
        st.warning("No dishes found. Try another search or change the filters.")
    else:
        pager1, pager2, _ = st.columns([1, 1, 3])

        with pager1:
            count = st.selectbox("Dishes per page", [8, 12, 16, 20], index=1)

        total_pages = max((len(filtered) + count - 1) // count, 1)

        with pager2:
            page_number = st.number_input(
                f"Page (of {total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
            )

        start = (int(page_number) - 1) * count
        current_foods = filtered.iloc[start:start + count]

        for row_start in range(0, len(current_foods), 4):
            columns = st.columns(4)

            for position, column in enumerate(columns):
                row_index = row_start + position

                if row_index >= len(current_foods):
                    break

                food = current_foods.iloc[row_index]

                with column:
                    with st.container(key=f"card_explore_{start + row_index}"):
                        st.markdown(
                            dish_card_html(
                                food["name"],
                                food["course"],
                                food["region"],
                                diet=food["diet"],
                                minutes_text=total_time(
                                    food["prep_time"], food["cook_time"]
                                ),
                            ),
                            unsafe_allow_html=True,
                        )

                        with st.expander("Details"):
                            st.write("**Ingredients:**", food["ingredients"])
                            st.write("**Preparation:**", format_minutes(food["prep_time"]))
                            st.write("**Cooking:**", format_minutes(food["cook_time"]))
                            st.write("**State:**", food["state"])


# ============================================================
# 11. RECOMMENDATIONS PAGE
# ============================================================

elif page == "Recommendations":
    st.markdown(
        '<div class="page-title">Dish <span>recommendations</span></div>'
        '<div class="page-description">'
        "Choose a dish to find others with similar ingredients."
        "</div>",
        unsafe_allow_html=True,
    )

    food_names = sorted(df["name"].unique())
    selected_food = st.selectbox("Dish", food_names)

    filter1, filter2, filter3 = st.columns(3)

    with filter1:
        diet = st.selectbox("Diet", ["All"] + sorted(df["diet"].unique()))

    with filter2:
        course = st.selectbox("Course", ["All"] + sorted(df["course"].unique()))

    with filter3:
        region = st.selectbox("Region", ["All"] + sorted(df["region"].unique()))

    top_n = st.slider("Number of recommendations", 1, 10, 5)

    if st.button("Generate recommendations", type="primary", key="generate"):
        with st.spinner("Finding dishes with similar ingredients..."):
            results = recommend_food(selected_food, top_n, diet, course, region)

        st.session_state["food_results"] = results
        st.session_state["food_query"] = selected_food

    if "food_results" in st.session_state:
        results = st.session_state["food_results"]

        if not results.empty:
            query_name = st.session_state.get("food_query", selected_food)

            st.markdown(
                '<div class="sec" style="margin-top:44px">'
                '<div class="eyebrow-s">Your matches</div>'
                f'<div class="sec-title">Similar to {escape(str(query_name))}</div></div>',
                unsafe_allow_html=True,
            )

            for row_start in range(0, len(results), 3):
                columns = st.columns(3)

                for position, column in enumerate(columns):
                    index = row_start + position

                    if index >= len(results):
                        break

                    food = results.iloc[index]

                    with column:
                        with st.container(key=f"card_rec_{index}"):
                            st.markdown(
                                dish_card_html(
                                    food["Food Name"],
                                    food["Course"],
                                    f'{food["Region"]} · {food["Diet"]}',
                                    minutes_text=total_time(
                                        food["Preparation Time"],
                                        food["Cooking Time"],
                                    ),
                                    badge=f"#{index + 1} match",
                                    score=float(food["Similarity Score"]),
                                ),
                                unsafe_allow_html=True,
                            )

                            with st.expander("Ingredients"):
                                st.write(food["Ingredients"])

            csv_data = results.to_csv(index=False).encode("utf-8")

            st.write("")
            dl_col, _ = st.columns([1, 3])
            with dl_col:
                st.download_button(
                    "Download results (CSV)",
                    data=csv_data,
                    file_name="foodie_ai_recommendations.csv",
                    mime="text/csv",
                )

            st.caption(
                "Similarity is calculated from ingredient text using "
                "TF-IDF and cosine similarity. It does not measure taste, "
                "nutrition, or recommendation certainty."
            )

        else:
            st.warning("No matching dishes found. Try changing the filters.")


# ============================================================
# 12. ABOUT PAGE
# ============================================================

elif page == "About":
    st.markdown(
        '<div class="page-title">About <span>Foodie AI</span></div>'
        '<div class="page-description">'
        "A content-based recommendation system for Indian cuisine."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="card_about_overview"):
        st.markdown("**Project overview**")
        st.write(
            "Foodie AI helps users explore Indian cuisine and discover "
            "dishes based on ingredient similarity. It uses content-based "
            "filtering to compare ingredient descriptions and suggest "
            "related dishes."
        )

    st.markdown(
        '<div class="sec" style="margin-top:44px">'
        '<div class="eyebrow-s">How it works</div>'
        '<div class="sec-title">Methodology</div></div>',
        unsafe_allow_html=True,
    )

    steps = st.columns(4)
    methodology = [
        ("01 · Preprocessing", "Clean food names and ingredient text."),
        ("02 · TF-IDF", "Convert ingredient text into numerical vectors."),
        ("03 · Cosine similarity", "Measure similarity between ingredient vectors."),
        ("04 · Ranking", "Return the dishes with the highest scores."),
    ]

    for number, (column, (heading, description)) in enumerate(zip(steps, methodology)):
        with column:
            with st.container(key=f"card_about_step_{number}"):
                st.markdown(f"**{heading}**")
                st.caption(description)

    st.markdown(
        '<div class="sec" style="margin-top:44px">'
        '<div class="eyebrow-s">Under the hood</div>'
        '<div class="sec-title">Technology stack</div></div>',
        unsafe_allow_html=True,
    )

    stack = st.columns(5)
    stack_items = [
        ("Python", "Application logic"),
        ("Streamlit", "Web interface"),
        ("Pandas", "Data processing"),
        ("Scikit-learn", "TF-IDF, cosine similarity"),
        ("Wikimedia API", "Dish photographs"),
    ]

    for number, (column, (title, detail)) in enumerate(zip(stack, stack_items)):
        with column:
            with st.container(key=f"card_about_tech_{number}"):
                st.markdown(f"**{title}**")
                st.caption(detail)


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    '<div class="foot-brand">🍛 FOODIE AI</div>'
    '<div class="foot-links"><span>Home</span><span>Explore</span>'
    "<span>Recommendations</span><span>About</span></div>"
    "<div>© 2026 Foodie AI · Built with Python, Streamlit and Scikit-learn</div>"
    "</div>",
    unsafe_allow_html=True,
)
