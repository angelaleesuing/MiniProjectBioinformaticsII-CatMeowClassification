import joblib
import os

print("Checking model files...")

# Check meow detector
if os.path.exists("meow_detector.pkl"):
    print("✓ meow_detector.pkl exists")
    try:
        model = joblib.load("meow_detector.pkl")
        print(f"  ✓ Successfully loaded: {type(model)}")
    except Exception as e:
        print(f"  ✗ Error loading: {e}")
else:
    print("✗ meow_detector.pkl NOT found")

# Check meow encoder
if os.path.exists("meow_label_encoder.pkl"):
    print("✓ meow_label_encoder.pkl exists")
    try:
        encoder = joblib.load("meow_label_encoder.pkl")
        print(f"  ✓ Successfully loaded: {type(encoder)}")
        print(f"  Classes: {encoder.classes_}")
    except Exception as e:
        print(f"  ✗ Error loading: {e}")
else:
    print("✗ meow_label_encoder.pkl NOT found")

# Check context model
if os.path.exists("cat_meow_model.pkl"):
    print("✓ cat_meow_model.pkl exists")
    import pickle
    try:
        with open("cat_meow_model.pkl", "rb") as f:
            model = pickle.load(f)
        print(f"  ✓ Successfully loaded")
        print(f"  Classes: {model['classes']}")
    except Exception as e:
        print(f"  ✗ Error loading: {e}")
else:
    print("✗ cat_meow_model.pkl NOT found")
