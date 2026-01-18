import pickle
import numpy as np
import librosa
import os

print("=" * 60)
print("TESTING PREDICTION PIPELINE")
print("=" * 60)

# Load model
print("\n1. Loading model files...")
try:
    with open("cat_meow_model.pkl", "rb") as f:
        model_data = pickle.load(f)
    print("   ✓ cat_meow_model.pkl loaded")
    print(f"   Classes: {model_data['classes']}")
    print(f"   B mean shape: {model_data['class_means']['B'].shape}")
    print(f"   F mean shape: {model_data['class_means']['F'].shape}")
    print(f"   I mean shape: {model_data['class_means']['I'].shape}")
except Exception as e:
    print(f"   ✗ Error loading model: {e}")
    exit(1)

# Test feature extraction
print("\n2. Testing feature extraction...")
DATA_DIR = "data"
N_MFCC = 40

test_files = []
for file in os.listdir(DATA_DIR):
    if file.endswith(".wav"):
        test_files.append(file)
        if len(test_files) >= 3:
            break

if not test_files:
    print("   ✗ No .wav files found in data directory")
    exit(1)

for test_file in test_files:
    try:
        file_path = os.path.join(DATA_DIR, test_file)
        audio, sr = librosa.load(file_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        features = np.mean(mfcc.T, axis=0)
        print(f"   ✓ {test_file}")
        print(f"     - Sample rate: {sr}")
        print(f"     - Audio length: {len(audio)}")
        print(f"     - Features shape: {features.shape}")
        print(f"     - Feature range: [{features.min():.3f}, {features.max():.3f}]")
    except Exception as e:
        print(f"   ✗ Error processing {test_file}: {e}")

# Test prediction function
print("\n3. Testing prediction function...")

def predict(features):
    """Simple distance-based classifier using class means"""
    best_label = None
    best_distance = float('inf')
    distances = {}
    
    for label in model_data['classes']:
        mean = model_data['class_means'][label]
        distance = np.linalg.norm(features - mean)
        distances[label] = distance
        
        if distance < best_distance:
            best_distance = distance
            best_label = label
    
    return best_label, distances

# Test on sample files
print("\n4. Testing predictions on sample files...")
for i, test_file in enumerate(test_files):
    file_path = os.path.join(DATA_DIR, test_file)
    audio, sr = librosa.load(file_path, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    features = np.mean(mfcc.T, axis=0)
    
    prediction, distances = predict(features)
    true_label = test_file.split("_")[0]
    
    print(f"\n   File {i+1}: {test_file}")
    print(f"   True label: {true_label}")
    print(f"   Predicted: {prediction}")
    print(f"   Distances: B={distances['B']:.3f}, F={distances['F']:.3f}, I={distances['I']:.3f}")
    
    if prediction == true_label:
        print("   ✓ CORRECT")
    else:
        print("   ✗ WRONG")

# Test on all files
print("\n5. Overall accuracy on all training files...")
correct = 0
total = 0

for file in os.listdir(DATA_DIR):
    if file.endswith(".wav"):
        true_label = file.split("_")[0]
        if true_label not in ['B', 'F', 'I']:
            continue
        
        file_path = os.path.join(DATA_DIR, file)
        try:
            audio, sr = librosa.load(file_path, duration=3)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
            features = np.mean(mfcc.T, axis=0)
            prediction, _ = predict(features)
            
            if prediction == true_label:
                correct += 1
            total += 1
        except:
            pass

accuracy = (correct / total * 100) if total > 0 else 0
print(f"   Accuracy: {correct}/{total} = {accuracy:.1f}%")

print("\n" + "=" * 60)
if accuracy > 50:
    print("✓ Model is WORKING - can detect audio categories!")
else:
    print("✗ Model has LOW accuracy - may need more/better training data")
print("=" * 60)
