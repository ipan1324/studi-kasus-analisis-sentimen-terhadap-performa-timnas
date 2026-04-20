import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# =============================
# 📥 LOAD DATA
# =============================
df = pd.read_csv("dataset_timnas.csv")

# =============================
# 🔤 LABEL ENCODING
# =============================
label_map = {"kontra":0, "netral":1, "pro":2}
df['label'] = df['label'].map(label_map)

# =============================
# ✂️ SPLIT DATA
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    df['komentar'], df['label'], test_size=0.2, random_state=42
)

# =============================
# 🔢 TF-IDF
# =============================
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =============================
# 🤖 MODEL
# =============================
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# =============================
# 📊 EVALUASI
# =============================
y_pred = model.predict(X_test_vec)

print("HASIL EVALUASI:\n")
print(classification_report(y_test, y_pred))