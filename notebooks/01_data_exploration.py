import pandas as pd

# Load the SMS dataset
data = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1"
)

# Display first five messages
print("FIRST FIVE MESSAGES")
print(data.head())

# Display dataset information
print("\nDATASET INFORMATION")
print(data.info())

# Count spam and ham messages
print("\nMESSAGE DISTRIBUTION")
print(data["label"].value_counts())

# Check for missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Check dataset shape
print("\nDATASET SHAPE")
print(data.shape)
