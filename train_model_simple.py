import os
import pickle
import numpy as np
import librosa
from collections import defaultdict

# Configuration
DATA_DIR = "data"
N_MFCC = 40

print("=" * 50)
print("CAT MEOW MODEL TRAINING (Simple Version)")
print("=" * 50)

# ===============================
# FEATURE EXTRACTION FUNCTION
# ===============================
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        return np.mean(mfcc.T, axis=0)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# ===============================
# LOAD DATA FROM DATA DIRECTORY
# ===============================
X = []
y = []
file_count = 0

print(f"\nLoading audio files from '{DATA_DIR}' directory...")

if not os.path.exists(DATA_DIR):
    print(f"ERROR: '{DATA_DIR}' directory not found!")
    exit(1)

files = os.listdir(DATA_DIR)
print(f"Found {len(files)} files")

for file in files:
    if file.endswith(".wav"):
        label = file.split("_")[0]
        
        if label not in ['B', 'F', 'I']:
            print(f"⚠️  Skipping {file} - invalid label '{label}'")
            continue
        
        file_path = os.path.join(DATA_DIR, file)
        features = extract_features(file_path)
        
        if features is not None:
            X.append(features)
            y.append(label)
            file_count += 1
            print(f"  ✓ {file} -> Label: {label}")

X = np.array(X)
y = np.array(y)

print(f"\nTotal files processed: {file_count}")
print(f"Feature shape: {X.shape}")

# Count labels
label_counts = defaultdict(int)
for label in y:
    label_counts[label] += 1
print(f"Labels distribution: {dict(label_counts)}")

if len(X) < 3:
    print("\nERROR: Not enough training data!")
    exit(1)

# ===============================
# SIMPLE CLASSIFIER: Store class means
# ===============================
print("\nTraining simple classifier (storing class means)...")

class_means = {}
class_stds = {}

for label in ['B', 'F', 'I']:
    mask = y == label
    if np.any(mask):
        class_means[label] = np.mean(X[mask], axis=0)
        class_stds[label] = np.std(X[mask], axis=0)
        print(f"  {label}: mean features stored")

# ===============================
# SAVE MODEL
# ===============================
model_data = {
    'class_means': class_means,
    'class_stds': class_stds,
    'classes': list(class_means.keys())
}

with open("cat_meow_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump({'classes': ['B', 'F', 'I']}, f)

print("\n" + "=" * 50)
print("✓ cat_meow_model.pkl saved")
print("✓ label_encoder.pkl saved")
print("=" * 50)
print("\nYour model is ready! Run: streamlit run app.py")
