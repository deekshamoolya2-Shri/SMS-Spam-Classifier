import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load dataset
data = pd.read_csv("data/cleaned_sms.csv")
data["cleaned_message"] = data["cleaned_message"].fillna("")

X = data["cleaned_message"]
y = data["label"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Experiment with different alpha values
alpha_values = [1.0, 0.5, 0.1]

print("NAIVE BAYES MODEL COMPARISON")
print("--------------------------------")

for alpha in alpha_values:

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB(alpha=alpha))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="spam"
    )
    recall = recall_score(
        y_test, predictions, pos_label="spam"
    )
    f1 = f1_score(
        y_test, predictions, pos_label="spam"
    )

    print(f"\nAlpha: {alpha}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Spam Precision: {precision:.2f}")
    print(f"Spam Recall: {recall:.2f}")
    print(f"Spam F1-score: {f1:.2f}")