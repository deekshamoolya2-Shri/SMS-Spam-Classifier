import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load the cleaned dataset
data = pd.read_csv("data/cleaned_sms.csv")

# Handle any missing values
data["cleaned_message"] = data["cleaned_message"].fillna("")

# 2. Separate input and output
X = data["cleaned_message"]
y = data["label"]

# 3. Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("TRAINING DATA:", len(X_train))
print("TESTING DATA:", len(X_test))

# 4. Create the Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# 5. Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:")
print(accuracy * 100, "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))