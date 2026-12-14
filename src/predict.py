import joblib

# Load the trained model
model = joblib.load("models/sms_spam_model.joblib")

print("=" * 40)
print("       SMS SPAM CLASSIFIER")
print("=" * 40)

# Get a message from the user
message = input("\nEnter an SMS message: ")

# Predict the message
prediction = model.predict([message])

# Display result
print("\nPrediction:", prediction[0].upper())

if prediction[0] == "spam":
    print("Warning! This message may be spam.")
else:
    print("This message appears to be normal.")

print("=" * 40)
