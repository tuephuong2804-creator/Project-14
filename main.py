import pandas as pd
import matplotlib.pyplot as plt

# ================== LOAD DATA ==================
df = pd.read_csv("youtube_comments_cleaned.csv", encoding="latin-1", engine='python', on_bad_lines='skip')

# ================== CHECK COLUMNS ==================
print("Columns:", df.columns)

# ================== AUTO FIX COLUMN ==================
text_col = None
sent_col = None

for col in df.columns:
    if "comment" in col.lower() or "text" in col.lower():
        text_col = col
    if "sentiment" in col.lower() or "label" in col.lower():
        sent_col = col

if text_col is None or sent_col is None:
    raise ValueError("Cannot find text or sentiment column.")

df = df[[text_col, sent_col]]
df.columns = ["text", "sentiment"]

# ================== HANDLE SMALL DATASET ==================
sample_size = min(3000, len(df))   
df = df.sample(sample_size, random_state=42)

# ================== CLEAN ==================
df["text"] = df["text"].astype(str)   

df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()

df["sentiment"] = df["sentiment"].map({
    "negative": 0,
    "neutral": 1,
    "positive": 2
})

df = df.dropna()

print("\nLabel distribution:\n", df["sentiment"].value_counts())

# ================== VECTORIZE ==================
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(df["text"])
y = df["sentiment"]

# ================== TRAIN ==================
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

# ================== PREDICT ==================
from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ================== BAR CHART ==================
counts = pd.Series(y_pred).value_counts().sort_index()

labels = ["Negative", "Neutral", "Positive"]
values = counts.reindex([0, 1, 2], fill_value=0).values

colors = ["#ff99aa", "#66b3ff", "#99ff99"]

plt.figure()
bars = plt.bar(labels, values, color=colors)

plt.title("YouTube Comment Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval, int(yval),
             ha='center', va='bottom')

plt.show()

# ================== TEST ==================
test_text = ["This video is okay"]
test_vector = vectorizer.transform(test_text)

prediction = model.predict(test_vector)

mapping = {0: "Negative", 1: "Neutral", 2: "Positive"}

print("\nTest:", test_text[0])
print("Prediction:", mapping[prediction[0]])