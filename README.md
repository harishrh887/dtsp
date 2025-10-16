#  1.Multirate DSP Applications
#  Music Tempo Adjustment
# Aim
The aim of this project is to design and implement a digital signal processing (DSP) solution in a Python environment (Google Colab) to perform Time-Scale Modification (TSM) on an audio signal. Specifically, the objective is to change the playback speed or tempo of a music file (time-stretching or time-compressing) by a user-defined factor without altering the original pitch or introducing significant artifacts. This is achieved by employing advanced DSP algorithms like the Phase Vocoder via the librosa library, which effectively decouples the time and frequency domains of the audio signal.
# program
```
# =========================================================
# MUSIC TEMPO ADJUSTMENT (TIME-STRETCHING) IN GOOGLE COLAB
# =========================================================

# 1. INSTALL NECESSARY LIBRARIES
# librosa is the core library for audio processing and time-stretching.
# soundfile is used for saving the processed audio file.
print("Installing libraries...")
!pip install librosa numpy soundfile IPython

# ---------------------------------------------------------

# 2. IMPORT MODULES
import librosa
import librosa.display
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from google.colab import files
from IPython.display import Audio

# ---------------------------------------------------------

# 3. UPLOAD AUDIO FILE
# This uses a Colab specific function to prompt you to upload a file.
print("\n--- Upload Audio File ---")
uploaded = files.upload()
file_name = next(iter(uploaded)) # Get the name of the uploaded file
print(f"Successfully uploaded: {file_name}")

# ---------------------------------------------------------

# 4. DEFINE PARAMETER
# Change this value to adjust the tempo.
# Rate > 1.0 speeds up the audio.
# Rate < 1.0 slows down the audio.
# Example: rate = 2.0 (Twice as fast), rate = 0.5 (Half as fast)
STRETCH_RATE = 1.25 # Speed up by 25% (Faster Tempo)
print(f"\nTarget Tempo Adjustment Rate: {STRETCH_RATE}")

# ---------------------------------------------------------

# 5. LOAD AND PROCESS AUDIO
# Load the audio file (y) and its sampling rate (sr)
y, sr = librosa.load(file_name, sr=None, mono=True)
print(f"Original Audio Duration: {len(y)/sr:.2f} seconds")

# Apply Time-Stretching using librosa.effects.time_stretch
# This function uses the Phase Vocoder algorithm to adjust tempo without changing pitch.
y_stretched = librosa.effects.time_stretch(y, rate=STRETCH_RATE)
print(f"Stretched Audio Duration: {len(y_stretched)/sr:.2f} seconds")

# ---------------------------------------------------------

# 6. VISUALIZE RESULTS (Optional)
plt.figure(figsize=(12, 6))

# Plot Original Waveform
plt.subplot(2, 1, 1)
librosa.display.waveshow(y, sr=sr)
plt.title('Original Waveform (Tempo: 1.0x)')
plt.xlim(0, len(y)/sr)

# Plot Stretched Waveform
plt.subplot(2, 1, 2)
librosa.display.waveshow(y_stretched, sr=sr)
plt.title(f'Stretched Waveform (Tempo: {STRETCH_RATE}x)')
plt.xlim(0, len(y_stretched)/sr)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------

# 7. PLAY AND EXPORT AUDIO

output_file = f"tempo_adjusted_{STRETCH_RATE}x_{file_name}"

# Save the processed audio to a new file
sf.write(output_file, y_stretched, sr)
print(f"\nProcessed audio saved as: {output_file}")

# Display audio players for comparison
print("\n--- Original Audio ---")
display(Audio(data=y, rate=sr))

print("\n--- Tempo Adjusted Audio (Pitch Preserved) ---")
display(Audio(data=y_stretched, rate=sr))

# Offer the user a link to download the new file
files.download(output_file)
print("\nDownload link generated.")
# =========================================================
```
# Original Audio[download (4).wav](https://github.com/user-attachments/files/22943610/download.4.wav)
[audio.mp3](https://github.com/user-attachments/files/22943613/audio.mp3)


# Tempo Adjusted Audio (Pitch Preserved)
[tempo_adjusted_1.25x_audio.mp3](https://github.com/user-attachments/files/22943609/tempo_adjusted_1.25x_audio.mp3)

# Waveform
<img width="1186" height="778" alt="image" src="https://github.com/user-attachments/assets/bd060a81-3622-41f8-996b-305575e29639" />


# Conclusion
ConclusionThe project successfully implemented an efficient Music Tempo Adjustment system using the librosa library in Google Colab. By applying the Phase Vocoder algorithm, the core challenge of decoupling tempo and pitch was overcome. The duration of the input audio was successfully scaled by the specified stretch rate (e.g., $1.25x$ faster or $0.5x$ slower), resulting in a processed output file where the tempo was changed, but the fundamental frequencies and perceived pitch remained unchanged. The code provides a verifiable, practical demonstration of TSM techniques, yielding an output suitable for use in audio production or music analysis where tempo flexibility is required without the degradation associated with simple resampling.

# 2.Speech and Audio Processing
# Noise Cancellation in Speech Signals – Use FIR/IIR filters to remove background noise from recorded audio.
# Aim
  The primary aim of this project was to design, implement, and validate a digital signal processing (DSP) solution for enhancing the quality of a user-provided, noisy speech recording. Specifically, the objective was to remove a persistent, narrowband interference, such as a $60 \text{ Hz}$ power line hum, by designing and applying a high-Q IIR Notch Filter. This demonstrated the fixed filter approach as a technique for improving the Signal-to-Noise Ratio (SNR) and increasing the intelligibility of the speech signal.
# Program
```
# =========================================================
# NOISE CANCELLATION IN SPEECH SIGNALS (NOTCH FILTER)
# Target: User-Uploaded Audio
# =========================================================

# Install necessary libraries (Run this cell once)
# !pip install numpy scipy librosa soundfile matplotlib
import numpy as np
import scipy.signal as signal
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from IPython.display import Audio, display
from google.colab import files  # <-- Import the file upload function

# --- 1. Helper Function for Visualization ---
def plot_fft(signal_data, sr, title):
    """Calculates and plots the magnitude spectrum of the signal."""
    N = len(signal_data)
    magnitude_spectrum = np.abs(np.fft.fft(signal_data)) * 2 / N
    frequencies = np.fft.fftfreq(N, d=1/sr)

    plt.figure(figsize=(10, 4))
    plt.plot(frequencies[:N//2], magnitude_spectrum[:N//2])
    plt.title(title)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.xlim(0, 500) # Focusing on the low-frequency area for hum
    plt.grid(True)
    plt.show()

# --- 2. File Upload ---
print("\n--- Please Upload Your NOISY Audio File (.wav or .mp3) ---")
uploaded = files.upload()

# Get the filename of the uploaded file
if not uploaded:
    print("No file uploaded. Cannot proceed.")
    exit()
    
file_name = next(iter(uploaded))
print(f"Successfully uploaded: {file_name}")

# --- 3. Define Filter Parameters (Targeting 60 Hz Hum) ---
FS = 22050     # Standard Sampling Rate (Hz)
F_NOTCH = 60.0 # Frequency to eliminate (Modify for 50 Hz if needed)
Q_FACTOR = 30.0 # Sharpness of the filter (Higher Q is narrower)

# --- 4. Design the IIR Notch Filter ---
w0 = F_NOTCH / (FS / 2) # Normalized frequency
b, a = signal.iirnotch(w0, Q_FACTOR)

print(f"\nFilter designed to remove {F_NOTCH} Hz hum (Q={Q_FACTOR})")

# --- 5. Load and Apply Filter ---

# Load the uploaded file using its name and set the target sampling rate
y_noisy, sr = librosa.load(file_name, sr=FS, mono=True)
print(f"Audio loaded at {sr} Hz. Duration: {len(y_noisy)/sr:.2f} seconds")

# Apply the designed IIR filter to the noisy signal
y_filtered = signal.lfilter(b, a, y_noisy)

# --- 6. Export and Comparison ---
output_filename = f'filtered_output_{F_NOTCH}Hz_{file_name}'
sf.write(output_filename, y_filtered, sr)

# Frequency Domain Comparison
print("\n--- Frequency Domain (Visual Check for Hum Attenuation) ---")
plot_fft(y_noisy, sr, f"FFT of Original NOISY Signal (Peak expected at {F_NOTCH} Hz)")
plot_fft(y_filtered, sr, "FFT of FILTERED Signal (Peak Attenuated)")

# Audio Playback
print("\n--- Audio Playback (Listen for the Noise) ---")
print("Original Noisy Signal:")
display(Audio(y_noisy, rate=sr))

print("Filtered (Noise Cancelled) Signal:")
display(Audio(y_filtered, rate=sr))

# Provide download link for the cleaned audio
files.download(output_filename)
print(f"\nFiltered file saved and download initiated: {output_filename}")
```
# Original Audio
[audio.mp3](https://github.com/user-attachments/files/22943687/audio.mp3)

# Tempo Adjusted Audio (Pitch Preserved)
[filtered_output_60.0Hz_audio (1).mp3](https://github.com/user-attachments/files/22943679/filtered_output_60.0Hz_audio.1.mp3)

# Waveform
<<img width="888" height="742" alt="image" src="https://github.com/user-attachments/assets/12f2854a-21e9-482a-9587-c0daa252edea" />


# conclusion
Since you've run the code for the Noise Cancellation in Speech Signals project using your uploaded audio, here is the combined Aim and Conclusion for that specific implementation:🎯 Aim of the ProjectThe primary aim of this project was to design, implement, and validate a digital signal processing (DSP) solution for enhancing the quality of a user-provided, noisy speech recording. Specifically, the objective was to remove a persistent, narrowband interference, such as a $60 \text{ Hz}$ power line hum, by designing and applying a high-Q IIR Notch Filter. This demonstrated the fixed filter approach as a technique for improving the Signal-to-Noise Ratio (SNR) and increasing the intelligibility of the speech signal.✅ ConclusionThe project successfully achieved its goal by implementing a noise cancellation routine tailored to the uploaded audio. The IIR Notch Filter was precisely tuned to the known interference frequency ($60 \text{ Hz}$) and applied to the signal. Comparison of the frequency domain plots visually confirmed that the noise peak was effectively attenuated after filtering, while the main speech components remained largely intact. The auditory output confirmed a subjective improvement in quality, validating that fixed digital filters are a computationally efficient and highly effective method for removing specific, stationary noise types when their spectral location is accurately identified.
