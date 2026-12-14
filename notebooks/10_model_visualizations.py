import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Create graphs folder if it doesn't exist
os.makedirs("graphs", exist_ok=True)

# Load dataset
data = pd.read_csv("data/cleaned_sms.csv")
data["cleaned_message"] = data["cleaned_message"].fillna("")

# --------------------------------
# GRAPH 1: CLASS DISTRIBUTION
# --------------------------------
counts = data["label"].value_counts().reindex(["ham", "spam"])

plt.figure(figsize=(7, 5))
plt.bar(["HAM", "SPAM"], counts.values)
plt.title("SMS Dataset Class Distribution")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.savefig("graphs/class_distribution.png")
plt.close()

# --------------------------------
# GRAPH 2: MODEL COMPARISON
# --------------------------------
models = ["Naive Bayes", "Logistic Regression"]

accuracy = [98.48, 97.31]
spam_f1 = [94, 89]
spam_recall = [89, 80]

x = range(len(models))
width = 0.25

plt.figure(figsize=(9, 5))
plt.bar([i - width for i in x], accuracy, width, label="Accuracy")
plt.bar(x, spam_f1, width, label="Spam F1-score")
plt.bar([i + width for i in x], spam_recall, width, label="Spam Recall")

plt.xticks(list(x), models)
plt.ylabel("Score (%)")
plt.title("Model Performance Comparison")
plt.ylim(0, 105)
plt.legend()
plt.tight_layout()
plt.savefig("graphs/model_comparison.png")
plt.close()

# --------------------------------
# TRAIN BEST MODEL FOR CONFUSION MATRIX
# --------------------------------
X = data["cleaned_message"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB(alpha=0.1))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

# --------------------------------
# GRAPH 3: CONFUSION MATRIX
# --------------------------------
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["ham", "spam"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["HAM", "SPAM"]
)

display.plot(values_format="d")
plt.title("SMS Spam Classifier Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/confusion_matrix.png")
plt.close()

# --------------------------------
# GRAPH 4: CLASSIFICATION METRICS
# --------------------------------
metrics = ["Precision", "Recall", "F1-score"]
values = [100, 89, 94]

plt.figure(figsize=(7, 5))
plt.bar(metrics, values)
plt.title("Spam Detection Performance")
plt.ylabel("Score (%)")
plt.ylim(0, 105)
plt.tight_layout()
plt.savefig("graphs/spam_performance.png")
plt.close()

print("\nALL VISUALIZATIONS CREATED SUCCESSFULLY!")

print("\nSaved files:")
print("1. graphs/class_distribution.png")
print("2. graphs/model_comparison.png")
print("3. graphs/confusion_matrix.png")
print("4. graphs/spam_performance.png")
