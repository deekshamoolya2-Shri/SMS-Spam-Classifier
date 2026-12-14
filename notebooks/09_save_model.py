import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score

# 1. Load dataset
data = pd.read_csv("data/cleaned_sms.csv")
data["cleaned_message"] = data["cleaned_message"].fillna("")

X = data["cleaned_message"]
y = data["label"]

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Create pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# 4. Parameter grid
parameters = [
    {
        "classifier": [MultinomialNB()],
        "classifier__alpha": [0.1, 0.5, 1.0]
    },
    {
        "classifier": [LogisticRegression(max_iter=1000)],
        "classifier__alpha": [10, 1, 0.1]
    }
]

# 5. Cross-validation
spam_f1 = make_scorer(f1_score, pos_label="spam")

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

search = GridSearchCV(
    pipeline,
    parameters,
    scoring=spam_f1,
    cv=cv,
    n_jobs=-1
)

search.fit(X_train, y_train)

# 6. Save best model
joblib.dump(search.best_estimator_, "models/sms_spam_model.joblib")

print("Best model:", search.best_estimator_)
print("\nModel saved successfully!")
print("Location: models/sms_spam_model.joblib")