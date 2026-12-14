import pandas as pd
import re

#Load Dataset
data = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1"
)

# Function to clean SMS messages
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Apply cleaning to all messages
data["cleaned_message"] = data["message"].apply(clean_text)

# Display original and cleaned messages
print("ORIGINAL AND CLEANED MESSAGES")

print(data[["message", "cleaned_message"]].head(10))

# Save cleaned dataset
data.to_csv("data/cleaned_sms.csv", index=False)

print("\nCleaned dataset saved successfully!")