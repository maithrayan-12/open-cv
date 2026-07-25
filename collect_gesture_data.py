import cv2
import mediapipe as mp
import numpy as np
import os
import pickle

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Create directory for gesture data
if not os.path.exists('gesture_data'):
    os.makedirs('gesture_data')

# Define gestures to collect
gestures = ['Signal for Help']  # Add more gestures here
samples_per_gesture = 50  # Number of samples to collect per gesture

cap = cv2.VideoCapture(0)

for gesture in gestures:
    gesture_dir = f'gesture_data/{gesture}'
    if not os.path.exists(gesture_dir):
        os.makedirs(gesture_dir)
    
    sample_count = 0
    print(f"\nCollecting data for '{gesture}'")
    print("Show the gesture to the camera. Press SPACE to capture, Q to skip to next gesture")
    
    while sample_count < samples_per_gesture:
        success, img = cap.read()
        if not success:
            break
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)
        
        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
        
        # Display status
        cv2.putText(img, f"Gesture: {gesture}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, f"Samples: {sample_count}/{samples_per_gesture}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, "Press SPACE to capture, Q to skip", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow("Data Collection", img)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # Space key to capture
            if result.multi_hand_landmarks:
                # Extract hand landmarks
                hand_data = []
                for handLms in result.multi_hand_landmarks:
                    for lm in handLms.landmark:
                        hand_data.extend([lm.x, lm.y, lm.z])
                
                # Save the data
                file_path = f'{gesture_dir}/sample_{sample_count}.pkl'
                with open(file_path, 'wb') as f:
                    pickle.dump(hand_data, f)
                
                sample_count += 1
                print(f"Captured sample {sample_count}/{samples_per_gesture}")
        elif key == ord('q'):  # Q key to skip gesture
            break
    
    print(f"Finished collecting {gesture}")

cap.release()
cv2.destroyAllWindows()
print("\nData collection complete!")
