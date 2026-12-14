import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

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

# 2. Keep a development holdout set
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create a pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# 4. Define parameter combinations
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

# 5. Use spam F1-score
spam_f1 = make_scorer(f1_score, pos_label="spam")

# 6. Configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 7. Run GridSearchCV
search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring=spam_f1,
    cv=cv,
    n_jobs=-1
)

search.fit(X_train, y_train)

# 8. Display results
print("\nCROSS-VALIDATION RESULTS")
print("------------------------")

print("Best parameters:")
print(search.best_params_)

print("\nBest average spam F1-score:")
print(round(search.best_score_, 4))

print("\nBest model:")
print(search.best_estimator_.named_steps["classifier"])

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

best_model = search.best_estimator_

predictions = best_model.predict(X_test)

print("\nFINAL MODEL EVALUATION")
print("----------------------")

print("Accuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))