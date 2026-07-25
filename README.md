# Hand Sign Recognition Setup

## Files Created

1. **collect_gesture_data.py** - Collects training data for hand signs
2. **train_model.py** - Trains the classifier on collected data
3. **gesture.py** - Updated recognition script with real-time detection

## Usage Instructions

### Step 1: Install Required Packages
```bash
pip install opencv-python mediapipe scikit-learn joblib numpy
```

### Step 2: Collect Training Data
Run the data collection script:
```bash
python collect_gesture_data.py
```

**Instructions:**
- Show your "Signal for Help" gesture to the camera
- Press **SPACE** to capture a sample
- Repeat until you've captured ~50 samples
- Press **Q** to move to the next gesture (or finish if no more gestures)

**Tips for better results:**
- Capture samples from different angles and distances
- Vary hand position and rotation
- Make sure lighting is consistent

### Step 3: Train the Model
Train the classifier on your collected data:
```bash
python train_model.py
```

This will create a `models/` folder with:
- `gesture_model.pkl` - The trained classifier
- `label_encoder.pkl` - Gesture label mapping

### Step 4: Run Recognition
Run the updated gesture tracker:
```bash
python gesture.py
```

The script will display:
- Detected gesture name
- Confidence score (0-1)
- Hand landmarks in real-time

Press **Q** to exit.

## Adding More Gestures

To add more hand signs:

1. Edit `collect_gesture_data.py` and add gesture names to the list:
   ```python
   gestures = ['Signal for Help', 'Thumbs Up', 'Peace Sign']
   ```

2. Run `collect_gesture_data.py` again and collect samples for new gestures

3. Re-run `train_model.py` to retrain the model

4. Run `gesture.py` to test all gestures

## Troubleshooting

- **No hand detected**: Ensure good lighting and clear hand visibility
- **Low confidence**: Collect more training samples (aim for 75-100 per gesture)
- **Wrong predictions**: Verify you're showing the gesture consistently during collection
- **ModuleNotFoundError**: Install missing packages with pip
