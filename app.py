import streamlit as st
import numpy as np
import librosa
import pickle
import tempfile
import os

# Configuration
N_MFCC = 40


def load_model(model_path="cat_meow_model.pkl", encoder_path="label_encoder.pkl"):
    """Load model with proper error handling."""
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        
        with open(encoder_path, "rb") as f:
            label_encoder = pickle.load(f)
        
        return model, label_encoder, None
    except Exception as e:
        return None, None, str(e)


def extract_features(audio_file, n_mfcc=N_MFCC):
    """Extract MFCC features from uploaded audio."""
    try:
        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.read())
            tmp_path = tmp.name
        
        # Load and process
        audio, sr = librosa.load(tmp_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        features = np.mean(mfcc.T, axis=0)
        
        # Cleanup
        os.unlink(tmp_path)
        
        return features, None
    except Exception as e:
        return None, str(e)


def predict_meow(model, label_encoder, features):
    """Predict cat meow context with confidence."""
    features_reshaped = features.reshape(1, -1)
    
    # Get prediction
    prediction_encoded = model.predict(features_reshaped)[0]
    prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]
    
    # Get confidence from neighbors
    distances, indices = model.kneighbors(features_reshaped)
    neighbor_labels = label_encoder.inverse_transform(model._y[indices[0]])
    
    vote_counts = {}
    for label in label_encoder.classes_:
        vote_counts[label] = int(np.sum(neighbor_labels == label))
    
    confidence = vote_counts[prediction_label] / len(neighbor_labels)
    
    return prediction_label, confidence, vote_counts


def main():
    """Main Streamlit app."""
    st.set_page_config(page_title="Cat Meow Classifier", page_icon="🐱")
    
    st.title("🐱 Cat Meow Classifier")
    st.write("Upload a cat meow audio file to classify its context.")
    
    # Load model
    model, label_encoder, error = load_model()
    
    if error:
        st.error(f"❌ Error loading model: {error}")
        st.warning("Please run `python train_model_improved.py` first to create the model.")
        st.stop()
    
    st.success("✅ Model loaded successfully!")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a cat meow audio file (.wav)", 
        type=["wav"]
    )
    
    if uploaded_file is not None:
        # Play audio
        st.audio(uploaded_file, format="audio/wav")
        
        # Reset file pointer
        uploaded_file.seek(0)
        
        with st.spinner("🔍 Analyzing meow..."):
            features, feat_error = extract_features(uploaded_file)
            
            if feat_error:
                st.error(f"Error processing audio: {feat_error}")
            else:
                label, confidence, votes = predict_meow(model, label_encoder, features)
                
                # Label descriptions
                label_map = {
                    'B': ('🖌️ Brushing', 'Your cat is being brushed or groomed'),
                    'F': ('🍽️ Waiting For Food', 'Your cat wants food or is eating'),
                    'I': ('😿 Isolation', 'Your cat feels lonely or isolated')
                }
                
                emoji, description = label_map.get(label, ('❓', 'Unknown context'))
                
                # Display results
                st.markdown("---")
                st.header(f"Prediction: {emoji}")
                st.write(description)
                
                # Confidence meter
                st.metric("Confidence", f"{confidence:.0%}")
                
                # Progress bar for confidence
                st.progress(confidence)
                
                # Vote breakdown
                st.markdown("---")
                st.subheader("📊 Vote Breakdown")
                
                cols = st.columns(3)
                cols[0].metric("🖌️ Brushing (B)", votes.get('B', 0))
                cols[1].metric("🍽️ Waiting For Food (F)", votes.get('F', 0))
                cols[2].metric("😿 Isolation (I)", votes.get('I', 0))
    
    # Footer
    st.markdown("---")
    st.caption("Made with ❤️ for cat lovers")


if __name__ == "__main__":
    main()
