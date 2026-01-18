import numpy as np
import joblib

model = joblib.load('cat_meow_model.pkl')
encoder = joblib.load('label_encoder.pkl')

print('Model classes:', encoder.classes_)
print('Testing predictions with different random inputs:')
results = {}
for i in range(20):
    test_data = np.random.randn(40).reshape(1, -1)
    pred = model.predict(test_data)[0]
    label = encoder.inverse_transform([pred])[0]
    results[label] = results.get(label, 0) + 1

print('\nPrediction counts:')
for label, count in sorted(results.items()):
    print(f'  {label}: {count} times')
