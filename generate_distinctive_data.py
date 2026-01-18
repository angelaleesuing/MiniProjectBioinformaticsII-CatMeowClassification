import numpy as np
import librosa
from scipy.io import wavfile
import pickle
import os

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

print("=" * 60)
print("GENERATING DISTINCTIVE SYNTHETIC AUDIO DATA")
print("=" * 60)

SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40

# ===============================
# GENERATE DISTINCTIVE AUDIO
# ===============================

def create_brushing_sound(duration, sr):
    """
    Brushing context: Soft, consistent, low-medium frequencies
    Characteristics: Smooth sinusoid with gentle variations
    """
    t = np.linspace(0, duration, int(sr * duration))
    
    # Base frequency around 200-400 Hz (gentle)
    frequency = 300
    wave = np.sin(2 * np.pi * frequency * t)
    
    # Add slight harmonics for richness
    wave += 0.3 * np.sin(2 * np.pi * frequency * 1.5 * t)
    wave += 0.2 * np.sin(2 * np.pi * frequency * 2 * t)
    
    # Smooth amplitude envelope (fade in and out)
    envelope = np.sin(np.pi * t / duration) ** 0.5
    wave = wave * envelope
    
    # Add very little noise (clean sound)
    wave += np.random.randn(len(wave)) * 0.05
    
    return np.clip(wave / np.max(np.abs(wave)), -1, 1).astype(np.float32)

def create_food_sound(duration, sr):
    """
    Food context: Excited, varied, higher frequencies
    Characteristics: Multiple frequency components, dynamic changes
    """
    t = np.linspace(0, duration, int(sr * duration))
    
    # Multiple excitable frequencies
    frequency1 = 400
    frequency2 = 600
    frequency3 = 800
    
    # Mix of frequencies with changing amplitudes
    envelope = np.sin(np.pi * t / duration) ** 0.3  # Less smooth, more excited
    
    wave = envelope * (
        0.4 * np.sin(2 * np.pi * frequency1 * t) +
        0.35 * np.sin(2 * np.pi * frequency2 * t) +
        0.25 * np.sin(2 * np.pi * frequency3 * t)
    )
    
    # Add more noise (excited, chaotic)
    wave += np.random.randn(len(wave)) * 0.15
    
    # Quick frequency sweeps (mimicking excited meows)
    sweep = np.linspace(0, 2*np.pi, len(t))
    sweep_freq = 500 + 200 * np.sin(sweep)
    sweep_phase = np.cumsum(2 * np.pi * sweep_freq / sr)
    wave += 0.1 * envelope * np.sin(sweep_phase)
    
    return np.clip(wave / np.max(np.abs(wave)), -1, 1).astype(np.float32)

def create_isolation_sound(duration, sr):
    """
    Isolation context: Distressed, chaotic, rapid changes
    Characteristics: Wide frequency range, high energy, sharp changes
    """
    t = np.linspace(0, duration, int(sr * duration))
    
    # Broad frequency range with rapid changes
    frequencies = np.linspace(200, 1200, int(sr * duration))
    phase = np.cumsum(2 * np.pi * frequencies / sr)
    wave = np.sin(phase)
    
    # Add chaotic envelope (distressed)
    envelope = np.abs(np.sin(5 * np.pi * t / duration))  # Rapid changes
    wave = wave * envelope
    
    # Add significant noise (distressed, agitated)
    wave += np.random.randn(len(wave)) * 0.35
    
    # Add frequency modulation (rapid pitch changes)
    mod = 0.15 * np.sin(2 * np.pi * 3 * t)  # 3 Hz modulation
    modulated = np.sin(2 * np.pi * (800 + 300 * mod) * t)
    wave += modulated * envelope * 0.2
    
    return np.clip(wave / np.max(np.abs(wave)), -1, 1).astype(np.float32)

# ===============================
# EXTRACT FEATURES FUNCTION
# ===============================
def extract_features(audio, sr):
    """Extract MFCC features from audio"""
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    return np.mean(mfcc.T, axis=0)

# ===============================
# GENERATE AND SAVE TRAINING DATA
# ===============================
X = []
y = []

print("\nGenerating Brushing (B) samples...")
for i in range(15):
    audio = create_brushing_sound(DURATION, SAMPLE_RATE)
    features = extract_features(audio, SAMPLE_RATE)
    X.append(features)
    y.append('B')
    
    # Save audio file
    filename = f"data/B_SYNTH_{i+1:02d}_brushing.wav"
    wavfile.write(filename, SAMPLE_RATE, audio)
    print(f"  ✓ Generated: {filename}")

print("\nGenerating Food (F) samples...")
for i in range(15):
    audio = create_food_sound(DURATION, SAMPLE_RATE)
    features = extract_features(audio, SAMPLE_RATE)
    X.append(features)
    y.append('F')
    
    # Save audio file
    filename = f"data/F_SYNTH_{i+1:02d}_food.wav"
    wavfile.write(filename, SAMPLE_RATE, audio)
    print(f"  ✓ Generated: {filename}")

print("\nGenerating Isolation (I) samples...")
for i in range(15):
    audio = create_isolation_sound(DURATION, SAMPLE_RATE)
    features = extract_features(audio, SAMPLE_RATE)
    X.append(features)
    y.append('I')
    
    # Save audio file
    filename = f"data/I_SYNTH_{i+1:02d}_isolation.wav"
    wavfile.write(filename, SAMPLE_RATE, audio)
    print(f"  ✓ Generated: {filename}")

X = np.array(X)
y = np.array(y)

# ===============================
# TRAIN AND SAVE MODEL
# ===============================
print("\nTraining model with distinctive features...")

class_means = {}
class_stds = {}

for label in ['B', 'F', 'I']:
    mask = y == label
    if np.any(mask):
        class_means[label] = np.mean(X[mask], axis=0)
        class_stds[label] = np.std(X[mask], axis=0)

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
print("✓ Generated 45 distinctive synthetic audio files")
print("✓ Trained model with DISTINCTIVE acoustic features")
print("✓ cat_meow_model.pkl saved")
print("✓ label_encoder.pkl saved")
print("=" * 60)
print("\nFeature Characteristics:")
print(f"  B (Brushing): Low/medium, smooth, consistent")
print(f"  F (Food): Higher frequencies, varied, excitable")
print(f"  I (Isolation): Wide range, chaotic, rapid changes")
print("\nRun: streamlit run app.py")
