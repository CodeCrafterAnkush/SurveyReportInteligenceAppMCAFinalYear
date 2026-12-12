import io
import os
import re
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Survey Report Generator", page_icon="📊", layout="wide")

st.title("📊 Survey Report Generator")
st.write(
    "Upload a CSV file containing survey responses. "
    "The app classifies feedback as Positive, Negative, or Neutral "
    "and builds visual reports."
)

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "love", "loved",
    "like", "liked", "happy", "satisfied", "helpful", "useful", "best",
    "fantastic", "wonderful", "perfect", "recommend", "easy", "fast",
    "friendly", "smooth", "reliable", "impressed", "enjoyed", "positive",
    "nice", "pleased", "superb", "outstanding", "convenient", "quick"
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "awful", "worst", "hate", "hated",
    "dislike", "disliked", "unhappy", "dissatisfied", "unhelpful",
    "useless", "slow", "difficult", "confusing", "broken", "problem",
    "issue", "error", "delay", "delayed", "expensive", "rude",
    "disappointed", "disappointing", "negative", "frustrating",
    "horrible", "annoying", "waste", "buggy", "crash", "complicated"
}

NEGATION_WORDS = {
    "not", "no", "never", "cannot", "can't", "didn't",
    "don't", "doesn't", "wasn't", "isn't", "aren't", "won't", "hardly"
}

LABEL_MAP = {
    "positive": "Positive", "pos": "Positive", "p": "Positive",
    "1": "Positive", "1.0": "Positive", "2": "Positive", "2.0": "Positive",
    "negative": "Negative", "neg": "Negative", "n": "Negative",
    "-1": "Negative", "-1.0": "Negative", "0": "Negative", "0.0": "Negative",
    "neutral": "Neutral", "neu": "Neutral",
}

COLOR_MAP = {"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"}


def classify_keyword_text(text) -> str:
    if pd.isna(text) or str(text).strip() == "":
        return "Neutral"

    words = re.findall(r"[a-z']+", str(text).lower())
    pos_score = 0
    neg_score = 0

    for i, word in enumerate(words):
        if word in POSITIVE_WORDS or word in NEGATIVE_WORDS:
            negated = any(w in NEGATION_WORDS for w in words[max(0, i - 3):i])
            is_pos = word in POSITIVE_WORDS
            if is_pos != negated:
                pos_score += 1
            else:
                neg_score += 1

    if pos_score > neg_score:
        return "Positive"
    if neg_score > pos_score:
        return "Negative"
    return "Neutral"


@st.cache_resource
def load_ml_bundle(model_path: str = "sentiment_model.joblib"):
    if os.path.exists(model_path):
        try:
            bundle = joblib.load(model_path)
            return bundle.get("vectorizer"), bundle.get("model"), True
        except Exception:
            return None, None, False
    return None, None, False


def normalize_labels(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(LABEL_MAP).fillna("Neutral")


def predict_sentiments(series: pd.Series, mode: str) -> pd.Series:
    cleaned = series.fillna("").astype(str)
    if mode == "ML Model (TF-IDF + LogReg)":
        vec, clf, loaded = load_ml_bundle()
        if loaded and vec is not None and clf is not None:
            preds = pd.Series(clf.predict(vec.transform(cleaned)), index=series.index)
            return normalize_labels(preds)
    return cleaned.apply(classify_keyword_text)


def is_text_dtype(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


SUPPORTED_TYPES = ["csv", "xlsx", "xls", "json", "txt", "tsv"]


def read_uploaded_file(file, sheet_name=None) -> pd.DataFrame:
    name = file.name.lower()
    file.seek(0)
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin-1")
    if name.endswith((".tsv", ".txt")):
        return pd.read_csv(file, sep=None, engine="python")
    if name.endswith(".xlsx"):
        return pd.read_excel(file, sheet_name=sheet_name or 0, engine="openpyxl")
    if name.endswith(".xls"):
        return pd.read_excel(file, sheet_name=sheet_name or 0, engine="xlrd")
    if name.endswith(".json"):
        return pd.read_json(file)
    raise ValueError("Unsupported file type")


st.sidebar.header("Settings & Upload")

vectorizer, clf, ml_ready = load_ml_bundle()
mode_options = ["ML Model (TF-IDF + LogReg)", "Keyword Rules"] if ml_ready else ["Keyword Rules"]
classifier_mode = st.sidebar.radio("Classification method", options=mode_options, index=0)

if not ml_ready:
    st.sidebar.warning("`sentiment_model.joblib` not found; using Keyword Rules.")

uploaded_file = st.sidebar.file_uploader(
    "Upload survey file (CSV, Excel, JSON, TSV)", type=SUPPORTED_TYPES
)

if uploaded_file is None:
    st.info("Upload a file from the sidebar to generate the report.")
    st.stop()

sheet_name = None
if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
    try:
        engine = "openpyxl" if uploaded_file.name.lower().endswith(".xlsx") else "xlrd"
        sheets = pd.ExcelFile(uploaded_file, engine=engine).sheet_names
        if len(sheets) > 1:
            sheet_name = st.sidebar.selectbox("Excel sheet", sheets)
    except Exception as exc:
        st.error(f"Error reading Excel file: {exc}")
        st.stop()

try:
    df = read_uploaded_file(uploaded_file, sheet_name)
except Exception as exc:
    st.error(f"Error reading file: {exc}")
    st.stop()

if df.empty:
    st.error("Uploaded file is empty.")
    st.stop()

df.columns = [str(c).strip() for c in df.columns]

KEYS = ["feedback", "response", "comment", "review", "survey", "opinion", "text"]
text_cols = [c for c in df.columns if is_text_dtype(df[c]) and any(k in c.lower() for k in KEYS)]

if not text_cols:
    str_cols = [c for c in df.columns if is_text_dtype(df[c])]
    if str_cols:
        text_cols = [max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())]

with st.sidebar:
    feedback_col = st.selectbox(
        "Feedback column",
        options=df.columns.tolist(),
        index=df.columns.get_loc(text_cols[0]) if text_cols else 0,
    )

df["Sentiment"] = predict_sentiments(df[feedback_col], classifier_mode)
counts = df["Sentiment"].value_counts()
total = len(df)

pos_cnt = int(counts.get("Positive", 0))
neg_cnt = int(counts.get("Negative", 0))
neu_cnt = int(counts.get("Neutral", 0))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Responses", total)
c2.metric("Positive", pos_cnt, f"{pos_cnt / total:.1%}")
c3.metric("Negative", neg_cnt, f"{neg_cnt / total:.1%}")
c4.metric("Neutral", neu_cnt, f"{neu_cnt / total:.1%}")

summary_df = pd.DataFrame({
    "Sentiment": ["Positive", "Negative", "Neutral"],
    "Count": [pos_cnt, neg_cnt, neu_cnt],
})
summary_df = summary_df[summary_df["Count"] > 0]

if not summary_df.empty:
    col_left, col_right = st.columns(2)
    with col_left:
        fig_pie = px.pie(
            summary_df, names="Sentiment", values="Count", hole=0.45,
            title="Sentiment Distribution", color="Sentiment",
            color_discrete_map=COLOR_MAP,
        )
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        fig_bar = px.bar(
            summary_df, x="Sentiment", y="Count", color="Sentiment",
            text="Count", title="Sentiment Counts", color_discrete_map=COLOR_MAP,
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)
else:
    st.warning("No sentiment results to chart.")

cat_cols = [
    c for c in df.columns
    if c not in {feedback_col, "Sentiment"}
    and is_text_dtype(df[c])
    and 1 < df[c].nunique() <= 20
]

if cat_cols:
    selected_cat = st.selectbox("Category breakdown", options=["None"] + cat_cols)
    if selected_cat != "None":
        cat_df = df.groupby([selected_cat, "Sentiment"]).size().reset_index(name="Count")
        fig_cat = px.bar(
            cat_df, x=selected_cat, y="Count", color="Sentiment",
            barmode="group", title=f"Sentiment by {selected_cat}",
            color_discrete_map=COLOR_MAP,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

selected_sentiments = st.multiselect(
    "Filter rows by sentiment",
    options=["Positive", "Negative", "Neutral"],
    default=["Positive", "Negative", "Neutral"],
)
filtered = df[df["Sentiment"].isin(selected_sentiments)]
st.dataframe(filtered, use_container_width=True)

d1, d2 = st.columns(2)
d1.download_button(
    "⬇️ Download CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="classified_survey_report.csv",
    mime="text/csv",
)

buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as writer:
    filtered.to_excel(writer, index=False, sheet_name="Report")
d2.download_button(
    "⬇️ Download Excel",
    data=buf.getvalue(),
    file_name="classified_survey_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)