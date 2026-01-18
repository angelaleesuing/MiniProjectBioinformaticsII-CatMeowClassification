import os
import librosa
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# ===============================
# CONFIGURATION
# ===============================
DATA_DIR = "data"   # folder containing all .wav files
N_MFCC = 40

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
# LOAD DATA
# ===============================
X = []
y = []

for file in os.listdir(DATA_DIR):
    if file.endswith(".wav"):
        label = file.split("_")[0]   # B, F, or I
        file_path = os.path.join(DATA_DIR, file)

        features = extract_features(file_path)
        if features is not None:
            X.append(features)
            y.append(label)

X = np.array(X)
y = np.array(y)

# ===============================
# ENCODE LABELS
# ===============================
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ===============================
# TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# ===============================
# MODEL TRAINING
# ===============================
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# ===============================
# EVALUATION
# ===============================
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# ===============================
# SAVE MODEL
# ===============================
joblib.dump(model, "cat_meow_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel and label encoder saved successfully.")
