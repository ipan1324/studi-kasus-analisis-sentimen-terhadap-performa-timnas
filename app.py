import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# =============================
# CONFIG
# =============================
st.set_page_config(page_title="Analisis Sentimen Timnas", page_icon="⚽")

# =============================
# LOAD DATA
# =============================
df = pd.read_csv("dataset_timnas.csv")

# =============================
# LABEL
# =============================
label_map = {"kontra":0, "netral":1, "pro":2}
inv_label = {0:"KONTRA",1:"NETRAL",2:"PRO"}

if df["label"].dtype == object:
    df["label"] = df["label"].map(label_map)

# =============================
# NORMALISASI
# =============================
def normalize(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # perbaikan kata umum
    replacements = {
        "jelekk":"jelek",
        "jelek banget":"jelek",
        "bagus banget":"bagus",
        "keren banget":"keren"
    }

    for k,v in replacements.items():
        text = text.replace(k,v)

    return text

df["komentar"] = df["komentar"].astype(str).apply(normalize)

# =============================
# TRAIN MODEL
# =============================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["komentar"])
y = df["label"]

model = MultinomialNB()
model.fit(X, y)

# =============================
# RULE BASED (LEBIH KUAT)
# =============================
def rule_based(text):
    text = normalize(text)
    words = text.split()

    negatif = [
        "jelek","buruk","parah","kalah","lemah",
        "hancur","payah","gagal","memalukan","bobrok"
    ]

    positif = [
        "bagus","keren","mantap","hebat","bangga",
        "luar biasa","top","solid"
    ]

    for w in words:
        if w in negatif:
            return 0

    for w in words:
        if w in positif:
            return 2

    return None

# =============================
# UI
# =============================
st.title("⚽ Analisis Sentimen Timnas Indonesia")

user_input = st.text_area("Masukkan komentar:")

# =============================
# PREDIKSI
# =============================
if st.button("Analisis"):
    if user_input.strip():

        hasil_rule = rule_based(user_input)

        if hasil_rule is not None:
            pred = hasil_rule
        else:
            text_clean = normalize(user_input)
            vec = vectorizer.transform([text_clean])
            pred = int(model.predict(vec)[0])

        if pred == 2:
            st.success("✅ PRO")
        elif pred == 0:
            st.error("❌ KONTRA")
        else:
            st.warning("⚖️ NETRAL")

    else:
        st.warning("Masukkan teks dulu!")

# =============================
# DATA
# =============================
st.subheader("📄 Preview Dataset")
st.dataframe(df.head())

# =============================
# GRAFIK
# =============================
st.subheader("📊 Distribusi Sentimen")
counts = df["label"].value_counts().sort_index()
counts.index = counts.index.map(inv_label)
st.bar_chart(counts)

# =============================
# WORDCLOUD FUNCTION
# =============================
def show_wc(text, bg, cmap=None):
    if not text.strip():
        st.info("Data kosong")
        return

    wc = WordCloud(width=800, height=400,
                   background_color=bg,
                   colormap=cmap).generate(text)

    fig, ax = plt.subplots()
    ax.imshow(wc)
    ax.axis("off")
    st.pyplot(fig)

# =============================
# WORDCLOUD ALL
# =============================
st.subheader("☁️ WordCloud Semua")
show_wc(" ".join(df["komentar"]), "white")

# =============================
# WORDCLOUD PRO
# =============================
st.subheader("🔥 WordCloud PRO")
show_wc(" ".join(df[df["label"]==2]["komentar"]), "black", "Greens")

# =============================
# WORDCLOUD KONTRA
# =============================
st.subheader("❌ WordCloud KONTRA")
show_wc(" ".join(df[df["label"]==0]["komentar"]), "black", "Reds")