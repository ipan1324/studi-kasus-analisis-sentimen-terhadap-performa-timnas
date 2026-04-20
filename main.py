from googleapiclient.discovery import build
import pandas as pd
import re
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# =============================
# 🔑 API KEY
# =============================
api_key = "AIzaSyD2Qn9p-2yBInvY0mTPbjRnPoWSPdnhL8s"

youtube = build('youtube', 'v3', developerKey=api_key)

# =============================
# 🎥 VIDEO ID (BISA TAMBAH)
# =============================
video_ids = [
    "mPq91BJcslA"
]

comments = []

# =============================
# 📥 SCRAPING
# =============================
for video_id in video_ids:
    print(f"Ambil komentar dari video: {video_id}")
    
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100
    )

    response = request.execute()

    while request:
        for item in response['items']:
            comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(comment)

        request = youtube.commentThreads().list_next(request, response)
        if request:
            response = request.execute()

print("Total komentar:", len(comments))

# =============================
# 🧹 CLEANING
# =============================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df = pd.DataFrame(comments, columns=["komentar"])
df['komentar'] = df['komentar'].apply(clean_text)

# =============================
# 🏷️ LABEL PRO / KONTRA
# =============================
def klasifikasi(text):
    positif = ["bagus", "keren", "mantap", "hebat", "bangga", "menang"]
    negatif = ["jelek", "buruk", "parah", "malu", "kalah", "lemah"]

    for kata in positif:
        if kata in text:
            return "pro"

    for kata in negatif:
        if kata in text:
            return "kontra"

    return "netral"

df['label'] = df['komentar'].apply(klasifikasi)

# =============================
# 💾 SIMPAN DATASET
# =============================
df.to_csv("dataset_timnas.csv", index=False)
print("Dataset disimpan!")

# =============================
# 📊 VISUALISASI
# =============================
sns.countplot(x='label', data=df)
plt.title("Distribusi Pro vs Kontra Timnas")
plt.savefig("grafik_sentimen.png")
plt.show()

# =============================
# ☁️ WORDCLOUD
# =============================
text = " ".join(df['komentar'])

wc = WordCloud(width=800, height=400).generate(text)

plt.imshow(wc)
plt.axis("off")
plt.title("Wordcloud Komentar Timnas")
plt.savefig("wordcloud.png")
plt.show()

# =============================
# 📈 RINGKASAN
# =============================
print("\nDistribusi Sentimen:")
print(df['label'].value_counts())