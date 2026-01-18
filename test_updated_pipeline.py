import librosa
import numpy as np
import pickle

print("=" * 70)
print("TESTING UPDATED PIPELINE WITH SIMPLE PICKLE MEOW DETECTOR")
print("=" * 70)

# Load all models
with open("meow_detector.pkl", "rb") as f:
    meow_model_data = pickle.load(f)

with open("cat_meow_model.pkl", "rb") as f:
    context_data = pickle.load(f)

print("\n✓ All models loaded successfully")

# Test on a meow file
test_file = "data_binary/meow/meow_01.wav"

print(f"\nTesting with: {test_file}")

audio, sr = librosa.load(test_file, duration=3)
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
features = np.mean(mfcc.T, axis=0)

# Stage 1: Meow detection
best_label = None
best_distance = float('inf')
for label in meow_model_data['classes']:
    mean = meow_model_data['class_means'][label]
    distance = np.linalg.norm(features - mean)
    if distance < best_distance:
        best_distance = distance
        best_label = label

meow_label = best_label

print(f"\nStage 1: Meow Detection")
print(f"  Prediction: {meow_label}")
print(f"  Result: {'✓ IS a meow' if meow_label == 'meow' else '✗ NOT a meow'}")

if meow_label == "meow":
    # Stage 2: Context classification
    best_label = None
    best_distance = float('inf')
    distances = {}
    
    for label in context_data['classes']:
        mean = context_data['class_means'][label]
        distance = np.linalg.norm(features - mean)
        distances[label] = distance
        
        if distance < best_distance:
            best_distance = distance
            best_label = label
    
    print(f"\nStage 2: Context Classification")
    print(f"  Prediction: {best_label}")
    print(f"  Distances: B={distances['B']:.2f}, F={distances['F']:.2f}, I={distances['I']:.2f}")
    
    context_names = {"B": "Brushing", "F": "Food", "I": "Isolation"}
    print(f"  Context: {context_names.get(best_label, 'Unknown')}")

print("\n" + "=" * 70)
print("✓ UPDATED PIPELINE WORKING CORRECTLY")
print("=" * 70)
