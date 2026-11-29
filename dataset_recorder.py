import os
import sounddevice as sd
from scipy.io.wavfile import write

labels = ['yes', 'no', 'stop', 'go']
samples_per_label = 15
fs = 44100
duration = 2

for label in labels:
    folder = f"dataset/{label}"
    os.makedirs(folder, exist_ok=True)

    print(f"\nRecording for '{label}'")

    for i in range(samples_per_label):
        input(f" Press ENTER and say '{label}' ({i+1}/{samples_per_label})")

        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()

        file_path = f"{folder}/{label}{i+1}.wav"
        write(file_path, fs, recording)

        print(f"Saved: {file_path}")
        