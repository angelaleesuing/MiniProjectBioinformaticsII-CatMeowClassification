import os, librosa, numpy as np, joblib
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

X, y = [], []

for label in ["meow", "non_meow"]:
    folder = f"data_binary/{label}"
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            audio, sr = librosa.load(os.path.join(folder, file), duration=3)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
            X.append(np.mean(mfcc.T, axis=0))
            y.append(label)

X = np.array(X)
le = LabelEncoder()
y = le.fit_transform(y)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X, y)

joblib.dump(model, "meow_detector.pkl")
joblib.dump(le, "meow_label_encoder.pkl")

print("Meow detector trained")
