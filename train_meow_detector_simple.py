import os
import pickle
import numpy as np
import librosa

print("=" * 70)
print("TRAINING MEOW DETECTOR (Simple Pickle Version)")
print("=" * 70)

DATA_DIR = "data_binary"
N_MFCC = 40

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        return np.mean(mfcc.T, axis=0)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Load meow and non-meow samples
X = []
y = []

print("\nLoading MEOW samples...")
meow_dir = os.path.join(DATA_DIR, "meow")
if os.path.exists(meow_dir):
    for file in os.listdir(meow_dir):
        if file.endswith(".wav"):
            file_path = os.path.join(meow_dir, file)
            features = extract_features(file_path)
            if features is not None:
                X.append(features)
                y.append('meow')
                print(f"  ✓ {file}")

print("\nLoading NON-MEOW samples...")
non_meow_dir = os.path.join(DATA_DIR, "non_meow")
if os.path.exists(non_meow_dir):
    for file in os.listdir(non_meow_dir):
        if file.endswith(".wav"):
            file_path = os.path.join(non_meow_dir, file)
            features = extract_features(file_path)
            if features is not None:
                X.append(features)
                y.append('non_meow')
                print(f"  ✓ {file}")

X = np.array(X)
y = np.array(y)

print(f"\nTotal samples: {len(X)}")
print(f"Meow samples: {np.sum(y == 'meow')}")
print(f"Non-meow samples: {np.sum(y == 'non_meow')}")

# Train simple classifier using class means
print("\nTraining simple classifier...")

class_means = {}
class_stds = {}

for label in ['meow', 'non_meow']:
    mask = y == label
    if np.any(mask):
        class_means[label] = np.mean(X[mask], axis=0)
        class_stds[label] = np.std(X[mask], axis=0)
        print(f"  ✓ {label}: {np.sum(mask)} samples")

# Test accuracy
print("\nTesting accuracy...")
correct = 0
for i in range(len(X)):
    features = X[i]
    true_label = y[i]
    
    # Predict
    best_label = None
    best_distance = float('inf')
    for label in ['meow', 'non_meow']:
        distance = np.linalg.norm(features - class_means[label])
        if distance < best_distance:
            best_distance = distance
            best_label = label
    
    if best_label == true_label:
        correct += 1

accuracy = correct / len(X) * 100
print(f"  Accuracy: {correct}/{len(X)} = {accuracy:.1f}%")

# Save model and encoder
model_data = {
    'class_means': class_means,
    'class_stds': class_stds,
    'classes': ['meow', 'non_meow']
}

# Save using pickle (no sklearn dependency)
with open("meow_detector.pkl", "wb") as f:
    pickle.dump(model_data, f)

encoder_data = {
    'classes': np.array(['meow', 'non_meow'])
}

with open("meow_label_encoder.pkl", "wb") as f:
    pickle.dump(encoder_data, f)

print("\n" + "=" * 70)
print("✓ Meow detector trained successfully!")
print("✓ meow_detector.pkl saved")
print("✓ meow_label_encoder.pkl saved")
print("=" * 70)
