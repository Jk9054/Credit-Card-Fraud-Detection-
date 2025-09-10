import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

print("Loading dataset...")
# Load dataset
df = pd.read_csv("creditcard.csv")

# Select features (X) and target (y)
X = df.drop(columns=["Class"])
y = df["Class"]

print("Splitting dataset...")
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training model...")
# Train the model with some tuned parameters for better performance
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)
model.fit(X_train, y_train)

# Evaluate model
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"Train accuracy: {train_score:.4f}")
print(f"Test accuracy: {test_score:.4f}")

print("Saving model...")
# Save model
with open("model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

print("Model saved successfully!") 