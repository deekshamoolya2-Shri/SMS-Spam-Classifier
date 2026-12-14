import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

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

# 3. Create and train model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

# 4. Test with new messages
new_messages = [
    "Congratulations! You have won a free iPhone. Claim your prize now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! You have won a cash prize. Call now!",
    "Please send me the assignment notes."
]

# 5. Predict
predictions = model.predict(new_messages)

# 6. Display results
print("SMS SPAM CLASSIFIER RESULTS")
print("---------------------------")

for message, prediction in zip(new_messages, predictions):
    print("\nMessage:", message)
    print("Prediction:", prediction.upper())