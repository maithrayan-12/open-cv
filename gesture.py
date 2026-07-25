
import cv2
import mediapipe as mp
import numpy as np
import joblib
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Load trained model and label encoder
if os.path.exists('models/gesture_model.pkl') and os.path.exists('models/label_encoder.pkl'):
    clf = joblib.load('models/gesture_model.pkl')
    label_encoder = joblib.load('models/label_encoder.pkl')
    model_loaded = True
    print("Model loaded successfully!")
else:
    model_loaded = False
    print("Warning: Model not found. Please run collect_gesture_data.py and train_model.py first.")

cap = cv2.VideoCapture(0)

# Settings: target gesture name and confidence threshold
TARGET_GESTURE = 'Signal for Help'
CONFIDENCE_THRESHOLD = 0.75

# Keep a simple state so we only print when the help state changes
help_active = False

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    # By default no message
    show_help_message = False

    if result.multi_hand_landmarks and model_loaded:
        # Check all detected hands; if any hand matches the target with
        # sufficient confidence, we trigger the help message.
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            # Extract hand features
            hand_data = []
            for lm in handLms.landmark:
                hand_data.extend([lm.x, lm.y, lm.z])

            # Predict gesture
            hand_data = np.array(hand_data).reshape(1, -1)
            prediction = clf.predict(hand_data)[0]
            probabilities = clf.predict_proba(hand_data)[0]
            confidence = max(probabilities)
            gesture_detected = label_encoder.inverse_transform([prediction])[0]

            # Trigger only for the configured target gesture and confidence
            if gesture_detected == TARGET_GESTURE and confidence >= CONFIDENCE_THRESHOLD:
                show_help_message = True
                break

        # Visual feedback: show help message only when triggered
        if show_help_message:
            # Large red text to indicate need for help
            cv2.putText(img, "NEED HELP!", (50, 150), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 0, 255), 4)
            if not help_active:
                print("Help signal detected")
                help_active = True
        else:
            # Clear help state (no onscreen help message)
            if help_active:
                print("Help signal cleared")
            help_active = False

    elif result.multi_hand_landmarks and not model_loaded:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
        cv2.putText(img, "Model not trained yet", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(img, "No Hand Detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Hand Sign Recognition", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

