import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier

# Generate synthetic training data with DIFFERENT FEATURES for each context
np.random.seed(42)

X = []
y = []

# Context B (Brushing) - gentle, consistent frequencies
print("Generating B (Brushing) samples...")
for i in range(15):
    features = np.random.randn(40) * 0.3 + np.sin(np.arange(40) * 0.1)  # Smooth sine wave pattern
    X.append(features)
    y.append('B')

# Context F (Food) - excited, higher frequencies
print("Generating F (Food) samples...")
for i in range(15):
    features = np.random.randn(40) * 0.5 + np.sin(np.arange(40) * 0.5) * 1.5  # Higher frequency oscillations
    X.append(features)
    y.append('F')

# Context I (Isolation) - distressed, sharp variations
print("Generating I (Isolation) samples...")
for i in range(15):
    features = np.random.randn(40) * 1.0 + np.cos(np.arange(40) * 0.3) * 2.0  # Sharp variations
    X.append(features)
    y.append('I')

X = np.array(X)
y = np.array(y)

print(f"\nDataset created: {len(X)} samples")
print(f"  B (Brushing): 15 samples")
print(f"  F (Food): 15 samples")
print(f"  I (Isolation): 15 samples")

# Train model
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y_encoded)

# Test the model
print("\nTesting model on training data...")
predictions = model.predict(X)
accuracy = np.sum(predictions == y_encoded) / len(y_encoded) * 100
print(f"Accuracy: {accuracy:.1f}%")

# Save model
joblib.dump(model, "cat_meow_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\n✓ cat_meow_model.pkl created")
print("✓ label_encoder.pkl created")

# Test predictions on new data
print("\nTesting predictions on new random data:")
results = {}
for i in range(30):
    test_data = np.random.randn(40).reshape(1, -1)
    pred = model.predict(test_data)[0]
    label = label_encoder.inverse_transform([pred])[0]
    results[label] = results.get(label, 0) + 1

print("Prediction distribution:")
for label in ['B', 'F', 'I']:
    count = results.get(label, 0)
    print(f"  {label}: {count} times")
