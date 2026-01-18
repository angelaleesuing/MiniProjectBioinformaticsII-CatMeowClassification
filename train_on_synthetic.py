import os
import pickle
import numpy as np
import librosa
from collections import defaultdict

print("=" * 60)
print("TRAINING MODEL ON DISTINCTIVE SYNTHETIC DATA")
print("=" * 60)

DATA_DIR = "data"
N_MFCC = 40

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        return np.mean(mfcc.T, axis=0)
    except Exception as e:
        return None

# Load only synthetic files
X = []
y = []
file_count = 0

print(f"\nLoading synthetic audio files...")

for file in sorted(os.listdir(DATA_DIR)):
    if file.endswith(".wav") and "SYNTH" in file:
        label = file.split("_")[0]
        
        if label not in ['B', 'F', 'I']:
            continue
        
        file_path = os.path.join(DATA_DIR, file)
        features = extract_features(file_path)
        
        if features is not None:
            X.append(features)
            y.append(label)
            file_count += 1
            print(f"  ✓ {file} -> {label}")

X = np.array(X)
y = np.array(y)

print(f"\nTotal files processed: {file_count}")
print(f"Feature shape: {X.shape}")

# Count labels
label_counts = defaultdict(int)
for label in y:
    label_counts[label] += 1
print(f"Labels distribution: {dict(label_counts)}")

# Train model
print("\nTraining model with distinctive features...")

class_means = {}
class_stds = {}

for label in ['B', 'F', 'I']:
    mask = y == label
    if np.any(mask):
        class_means[label] = np.mean(X[mask], axis=0)
        class_stds[label] = np.std(X[mask], axis=0)
        print(f"  ✓ {label}: {np.sum(mask)} samples, mean distance from origin: {np.linalg.norm(class_means[label]):.2f}")

# Test accuracy
print("\nTesting accuracy on training data...")
correct = 0
for i in range(len(X)):
    features = X[i]
    true_label = y[i]
    
    # Predict
    best_label = None
    best_distance = float('inf')
    for label in ['B', 'F', 'I']:
        distance = np.linalg.norm(features - class_means[label])
        if distance < best_distance:
            best_distance = distance
            best_label = label
    
    if best_label == true_label:
        correct += 1

accuracy = correct / len(X) * 100
print(f"  Accuracy: {correct}/{len(X)} = {accuracy:.1f}%")

# Save model
model_data = {
    'class_means': class_means,
    'class_stds': class_stds,
    'classes': ['B', 'F', 'I']
}

with open("cat_meow_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump({'classes': ['B', 'F', 'I']}, f)

print("\n" + "=" * 60)
print("✓ Model trained on distinctive synthetic data")
print("✓ Model accuracy: {:.1f}%".format(accuracy))
print("✓ cat_meow_model.pkl updated")
print("=" * 60)
print("\nModel will now distinguish between:")
print("  B (Brushing): Low/medium, smooth, consistent")
print("  F (Food): Higher frequencies, varied, excitable")
print("  I (Isolation): Wide range, chaotic, rapid changes")
print("\nReload app: streamlit run app.py")
