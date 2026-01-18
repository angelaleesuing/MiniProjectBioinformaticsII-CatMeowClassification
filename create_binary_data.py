import os
import librosa
import numpy as np
import pickle
from scipy.io import wavfile

print("=" * 70)
print("CREATING MEOW DETECTOR TRAINING DATA")
print("=" * 70)

# Create directory structure
os.makedirs("data_binary/meow", exist_ok=True)
os.makedirs("data_binary/non_meow", exist_ok=True)

SAMPLE_RATE = 22050
DURATION = 3

print("\nGenerating MEOW samples...")

# Generate meow samples (using our distinctive patterns)
def create_meow_sound():
    """Create sounds that resemble cat meows"""
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))
    
    # Mix of different meow patterns
    frequencies = np.linspace(200, 800, len(t))
    phase = np.cumsum(2 * np.pi * frequencies / SAMPLE_RATE)
    wave = np.sin(phase)
    
    envelope = np.sin(np.pi * t / DURATION) ** 0.4
    wave = wave * envelope
    wave += np.random.randn(len(wave)) * 0.1
    
    return np.clip(wave / np.max(np.abs(wave)), -1, 1).astype(np.float32)

def create_non_meow_sound():
    """Create sounds that are NOT cat meows"""
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))
    
    # Random noise and unstructured sounds
    wave = np.random.randn(len(t)) * 0.3
    
    # Add some low frequency rumble
    freq = 50
    wave += 0.2 * np.sin(2 * np.pi * freq * t)
    
    return np.clip(wave / np.max(np.abs(wave)), -1, 1).astype(np.float32)

# Generate meow samples
for i in range(20):
    audio = create_meow_sound()
    filename = f"data_binary/meow/meow_{i+1:02d}.wav"
    wavfile.write(filename, SAMPLE_RATE, audio)
    print(f"  ✓ {filename}")

print("\nGenerating NON-MEOW samples...")

# Generate non-meow samples
for i in range(20):
    audio = create_non_meow_sound()
    filename = f"data_binary/non_meow/non_meow_{i+1:02d}.wav"
    wavfile.write(filename, SAMPLE_RATE, audio)
    print(f"  ✓ {filename}")

print("\n" + "=" * 70)
print("✓ Training data created in data_binary/ directory")
print("✓ 20 meow samples")
print("✓ 20 non-meow samples")
print("=" * 70)
