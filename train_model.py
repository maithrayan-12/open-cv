import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Create directories if they don't exist
if not os.path.exists('models'):
    os.makedirs('models')

# Load training data
X = []  # Features
y = []  # Labels

gesture_data_dir = 'gesture_data'

for gesture in os.listdir(gesture_data_dir):
    gesture_path = os.path.join(gesture_data_dir, gesture)
    if not os.path.isdir(gesture_path):
        continue
    
    print(f"Loading data for gesture: {gesture}")
    
    for sample_file in os.listdir(gesture_path):
        if sample_file.endswith('.pkl'):
            file_path = os.path.join(gesture_path, sample_file)
            with open(file_path, 'rb') as f:
                hand_data = pickle.load(f)
                X.append(hand_data)
                y.append(gesture)

print(f"\nTotal samples loaded: {len(X)}")

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode gesture labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"Gesture classes: {label_encoder.classes_}")

# Train classifier
print("\nTraining Random Forest Classifier...")
clf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42)
clf.fit(X, y_encoded)

# Save model and label encoder
joblib.dump(clf, 'models/gesture_model.pkl')
joblib.dump(label_encoder, 'models/label_encoder.pkl')

print("Model and label encoder saved successfully!")
