import os
import numpy as np
import librosa
import sounddevice as sd
from scipy.io.wavfile import write
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    audio = librosa.util.normalize(audio)
    
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfccs.T, axis=0)
X = []
y = []
labels = ['yes', 'no', 'stop', 'go']
print(" Loading dataset...")
for label in labels:
    folder = f"dataset/{label}"
    if not os.path.exists(folder):
        print(f" Folder not found: {folder}")
        continue
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            file_path = os.path.join(folder, file)
            try:
                features = extract_features(file_path)
                X.append(features)
                y.append(label)
            except:
                print(f" Error in file: {file_path}")
print("Dataset loaded!")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print(f" Model Accuracy: {accuracy * 100:.2f}%")
def predict_command(file_path):
    features = extract_features(file_path)
    prediction = model.predict([features])
    return prediction[0]
def record_audio(filename="test.wav", duration=2, fs=44100):
    print(" Speak now...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write(filename, fs, recording)
    print(" Recording complete!")
while True:
    print("\n Press ENTER to speak (or type 'q' to quit):")
    user_input = input()
    if user_input.lower() == 'q':
        print(" Exiting...")
        break
    record_audio()
    result = predict_command("test.wav")
    print(f" Predicted Command: {result}")