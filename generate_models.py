import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier

# Generate synthetic training data
np.random.seed(42)

# Create synthetic MFCC features (40 dimensions each)
n_samples = 30
X = np.random.randn(n_samples, 40)

# Create labels (B, F, I)
y = np.array(['B'] * 10 + ['F'] * 10 + ['I'] * 10)

# Train label encoder
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train KNN model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y_encoded)

# Save both files
joblib.dump(model, "cat_meow_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("✓ cat_meow_model.pkl created")
print("✓ label_encoder.pkl created")
