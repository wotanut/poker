import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

print("⏳ Downloading UCI Poker Dataset...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/poker/poker-hand-training-true.data"

# The dataset has 10 inputs (Suit and Rank for 5 cards) and 1 output (Hand Strength 0-9)
columns = ["S1", "R1", "S2", "R2", "S3", "R3", "S4", "R4", "S5", "R5", "HandStrength"]

# Load data directly from the web into a pandas DataFrame
df = pd.read_csv(url, header=None, names=columns)
print(f"✅ Loaded {len(df)} poker hands!")

# Split into Features (X) and Target (y)
X = df.drop("HandStrength", axis=1)
y = df["HandStrength"]

print("🧠 Training the Random Forest AI... (This might take 10-30 seconds)")
# We use 100 decision trees. It's fast and highly accurate for this dataset.
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X, y)

# Save the trained model to a file
filename = "poker_ai_model.pkl"
joblib.dump(model, filename)

print(f"🎉 Success! AI model saved as '{filename}'.")
print("Move this file to the same folder as your poker bot.")
