import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =============================
# 📥 LOAD DATA
# =============================
df = pd.read_csv("dataset_timnas.csv")

# =============================
# 🔤 MAP LABEL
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
# 🔢 TOKENIZER
# =============================
max_words = 10000
max_len = 100

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len)
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len)

# =============================
# 🧠 MODEL LSTM
# =============================
model = Sequential()
model.add(Embedding(input_dim=max_words, output_dim=128, input_length=max_len))
model.add(LSTM(64))
model.add(Dropout(0.5))
model.add(Dense(32, activation='relu'))
model.add(Dense(3, activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# =============================
# 🚀 TRAINING
# =============================
model.fit(
    X_train_pad,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test_pad, y_test)
)

# =============================
# 📊 EVALUASI
# =============================
y_pred = model.predict(X_test_pad)
y_pred = np.argmax(y_pred, axis=1)

print(classification_report(y_test, y_pred))

# =============================
# 💾 SIMPAN MODEL
# =============================
model.save("model_timnas.h5")
print("Model disimpan!")