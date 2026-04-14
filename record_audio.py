import sounddevice as sd
from scipy.io.wavfile import write

fs = 16000  # IMPORTANT
seconds = 3

print("🎤 Speak your command...")
audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()

write("command.wav", fs, audio)

print("✅ Saved as command.wav")