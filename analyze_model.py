import numpy as np
import librosa
import pickle
import os

# Configuration
DATA_DIR = "data"
N_MFCC = 40


def load_model(model_path="cat_meow_model.pkl", encoder_path="label_encoder.pkl"):
    """Load the trained model and label encoder using pickle."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    with open(encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    
    return model, label_encoder


def extract_features(file_path, n_mfcc=N_MFCC):
    """Extract MFCC features from an audio file."""
    audio, sr = librosa.load(file_path, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)


def predict_with_confidence(model, label_encoder, file_path):
    """Predict with confidence scores based on neighbor voting."""
    features = extract_features(file_path)
    features_reshaped = features.reshape(1, -1)
    
    # Get prediction
    prediction_encoded = model.predict(features_reshaped)[0]
    prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]
    
    # Get neighbor information for confidence
    distances, indices = model.kneighbors(features_reshaped)
    
    # Calculate vote distribution
    neighbor_labels = label_encoder.inverse_transform(model._y[indices[0]])
    
    vote_counts = {}
    for label in label_encoder.classes_:
        vote_counts[label] = int(np.sum(neighbor_labels == label))
    
    confidence = vote_counts[prediction_label] / len(neighbor_labels)
    
    return prediction_label, confidence, vote_counts


def test_files(model, label_encoder, file_list, data_dir=DATA_DIR):
    """Test model on a list of files."""
    correct = 0
    tested = 0
    
    for file in file_list:
        true_label = file.split("_")[0]
        file_path = os.path.join(data_dir, file)
        
        try:
            pred_label, confidence, votes = predict_with_confidence(
                model, label_encoder, file_path
            )
            
            is_correct = pred_label == true_label
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            
            print(f"\n  File: {file}")
            print(f"  True: {true_label}, Predicted: {pred_label} {status}")
            print(f"  Confidence: {confidence:.1%}")
            print(f"  Votes: B={votes.get('B', 0)}, F={votes.get('F', 0)}, I={votes.get('I', 0)}")
            
            if is_correct:
                correct += 1
            tested += 1
            
        except Exception as e:
            print(f"\n  File: {file} - Error: {e}")
    
    return correct, tested


def main():
    """Main analysis pipeline."""
    print("=" * 70)
    print("TESTING CAT MEOW MODEL")
    print("=" * 70)
    
    # Load model
    try:
        model, label_encoder = load_model()
        print(f"\n✓ Model loaded successfully!")
        print(f"Classes: {list(label_encoder.classes_)}")
    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
        print("Please run 'python train_model_improved.py' first.")
        return
    
    # Get all wav files
    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".wav")]
    
    # Test on SYNTHETIC files
    print("\n" + "=" * 70)
    print("TEST 1: SYNTHETIC AUDIO")
    print("=" * 70)
    
    synthetic_files = [f for f in all_files if "SYNTH" in f]
    
    if synthetic_files:
        print(f"\nFound {len(synthetic_files)} synthetic files")
        correct, tested = test_files(model, label_encoder, synthetic_files[:5])
        if tested > 0:
            print(f"\nSynthetic Accuracy: {correct}/{tested} = {correct/tested*100:.0f}%")
    else:
        print("No synthetic files found")
    
    # Test on ORIGINAL files
    print("\n" + "=" * 70)
    print("TEST 2: ORIGINAL AUDIO")
    print("=" * 70)
    
    original_files = [f for f in all_files if "SYNTH" not in f]
    
    if original_files:
        print(f"\nFound {len(original_files)} original files")
        correct, tested = test_files(model, label_encoder, original_files[:5])
        if tested > 0:
            print(f"\nOriginal Accuracy: {correct}/{tested} = {correct/tested*100:.0f}%")
    else:
        print("No original files found")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
