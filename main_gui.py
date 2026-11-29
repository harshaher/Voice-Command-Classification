import os
import numpy as np
import librosa
import sounddevice as sd
from scipy.io.wavfile import write
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import tkinter as tk

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    audio = librosa.util.normalize(audio)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfccs.T, axis=0)

X = []
y = []

labels = ['yes', 'no', 'stop', 'go']

for label in labels:
    folder = f"dataset/{label}"
    if not os.path.exists(folder):
        continue

    for file in os.listdir(folder):
        if file.endswith(".wav"):
            file_path = os.path.join(folder, file)
            try:
                features = extract_features(file_path)
                X.append(features)
                y.append(label)
            except:
                pass

# Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

def predict_command(file_path):
    features = extract_features(file_path)
    return model.predict([features])[0]
def record_and_predict():
    status_label.config(text="🎤 Listening...")
    
    fs = 44100
    duration = 2
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write("test.wav", fs, recording)
    result = predict_command("test.wav")
    status_label.config(text=f"🧠 Result: {result}")
root = tk.Tk()
root.title("Voice Command System")
root.geometry("400x300")

title = tk.Label(root, text="Voice Command Detector", font=("Arial", 16))
title.pack(pady=20)

btn = tk.Button(root, text="🎤 Speak", font=("Arial", 14), command=record_and_predict)
btn.pack(pady=20)

status_label = tk.Label(root, text="Click button and speak", font=("Arial", 12))
status_label.pack(pady=20)

root.mainloop()