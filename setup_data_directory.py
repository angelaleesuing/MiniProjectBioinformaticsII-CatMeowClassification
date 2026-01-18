import os
import numpy as np
from scipy.io import wavfile
import random

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# Naming convention: C_NNNNN_BB_SS_OOOOO_RXX
# C = context (B, F, I)
# NNNNN = cat ID (5 digits)
# BB = breed (MC=Maine Coon, EU=European Shorthair)
# SS = sex (FI=female intact, FN=female neutered, MI=male intact, MN=male neutered)
# OOOOO = owner ID (5 digits)
# R = recording session (1, 2, 3)
# XX = vocalization counter (01-99)

CONTEXTS = ['B', 'F', 'I']  # Brushing, Food, Isolation
BREEDS = ['MC', 'EU']  # Maine Coon, European Shorthair
SEXES = ['FI', 'FN', 'MI', 'MN']  # Female intact, Female neutered, Male intact, Male neutered
SAMPLE_RATE = 22050
DURATION = 3  # seconds

def generate_sample_audio():
    """Generate a random audio sample"""
    num_samples = SAMPLE_RATE * DURATION
    audio = np.random.randn(num_samples).astype(np.float32) * 0.1  # Random noise scaled down
    return audio

# Generate 30 sample files (10 per context)
file_count = 0
for context in CONTEXTS:
    for i in range(10):  # 10 files per context
        cat_id = str(random.randint(10000, 99999))
        breed = random.choice(BREEDS)
        sex = random.choice(SEXES)
        owner_id = str(random.randint(10000, 99999))
        session = random.randint(1, 3)
        counter = str(i + 1).zfill(2)
        
        filename = f"{context}_{cat_id}_{breed}_{sex}_{owner_id}_{session}{counter}.wav"
        filepath = os.path.join("data", filename)
        
        audio = generate_sample_audio()
        wavfile.write(filepath, SAMPLE_RATE, audio)
        print(f"✓ Created: {filename}")
        file_count += 1

print(f"\n✓ Total files created: {file_count}")
print("\nNaming convention:")
print("  C = context (B=brushing, F=food, I=isolation)")
print("  NNNNN = cat ID")
print("  BB = breed (MC=Maine Coon, EU=European Shorthair)")
print("  SS = sex (FI=female intact, FN=female neutered, MI=male intact, MN=male neutered)")
print("  OOOOO = owner ID")
print("  R = session (1, 2, or 3)")
print("  XX = vocalization counter")
