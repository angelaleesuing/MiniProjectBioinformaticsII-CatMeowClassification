import os
import numpy as np
import librosa
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Configuration
DATA_DIR = "data"
N_MFCC = 40


def extract_features(file_path, n_mfcc=N_MFCC):
    """Extract MFCC features from an audio file."""
    try:
        audio, sr = librosa.load(file_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        return np.mean(mfcc.T, axis=0)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def load_data(data_dir=DATA_DIR):
    """Load audio files and extract features with labels."""
    X = []
    y = []
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"'{data_dir}' directory not found!")
    
    files = os.listdir(data_dir)
    print(f"Found {len(files)} files in '{data_dir}'")
    
    for file in files:
        if file.endswith(".wav"):
            label = file.split("_")[0]
            
            if label not in ['B', 'F', 'I']:
                print(f"⚠️  Skipping {file} - invalid label '{label}'")
                continue
            
            file_path = os.path.join(data_dir, file)
            features = extract_features(file_path)
            
            if features is not None:
                X.append(features)
                y.append(label)
                print(f"  ✓ {file} -> Label: {label}")
    
    return np.array(X), np.array(y)


def train_model(X, y, n_neighbors=3):
    """Train KNN classifier and return model with label encoder."""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X, y_encoded)
    
    return model, label_encoder, y_encoded


def evaluate_model(model, X, y_encoded, label_encoder):
    """Evaluate model performance."""
    y_pred = model.predict(X)
    accuracy = accuracy_score(y_encoded, y_pred)
    
    print(f"\nModel Accuracy: {accuracy * 100:.1f}%")
    print("\nClassification Report:")
    print(classification_report(y_encoded, y_pred, target_names=label_encoder.classes_))
    
    return accuracy


def save_model(model, label_encoder, model_path="cat_meow_model.pkl", encoder_path="label_encoder.pkl"):
    """Save model and label encoder using pickle with binary mode."""
    with open(model_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    with open(encoder_path, "wb") as f:
        pickle.dump(label_encoder, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"✓ {model_path} saved")
    print(f"✓ {encoder_path} saved")


def main():
    """Main training pipeline."""
    print("=" * 50)
    print("CAT MEOW MODEL TRAINING")
    print("=" * 50)
    
    # Load data
    print(f"\nLoading audio files from '{DATA_DIR}' directory...")
    
    try:
        X, y = load_data(DATA_DIR)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Please create a 'data' folder with .wav files first.")
        return
    
    print(f"\nTotal files processed: {len(X)}")
    print(f"Feature shape: {X.shape}")
    print(f"Labels distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    if len(X) < 3:
        print("\nERROR: Not enough training data! Need at least 3 files.")
        return
    
    # Train
    print("\nTraining KNN classifier...")
    model, label_encoder, y_encoded = train_model(X, y)
    
    # Evaluate
    evaluate_model(model, X, y_encoded, label_encoder)
    
    # Save
    print("\n" + "=" * 50)
    save_model(model, label_encoder)
    print("=" * 50)
    print("\nYour model is ready! Run: streamlit run app.py")


if __name__ == "__main__":
    main()
