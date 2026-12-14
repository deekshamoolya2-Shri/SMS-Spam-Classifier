import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
data = pd.read_csv("data/cleaned_sms.csv")

# Separate messages
messages = data["cleaned_message"].fillna("")
print("Missing values:", messages.isnull().sum())

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert text into numerical features
tfidf_matrix = vectorizer.fit_transform(messages)

# Display results
print("TF-IDF FEATURE EXTRACTION")
print("--------------------------------")

print("Original message:")
print(messages[0])

print("\nNumerical representation:")
print(tfidf_matrix[0])

print("\nShape of TF-IDF matrix:")
print(tfidf_matrix.shape)

print("\nTotal unique words:")
print(len(vectorizer.get_feature_names_out()))