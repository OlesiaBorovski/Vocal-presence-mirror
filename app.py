import io
import numpy as np
import streamlit as st
import librosa
import soundfile as sf
from scipy.signal import butter, lfilter
import matplotlib.pyplot as plt
from audiorecorder import audiorecorder  # pip install streamlit-audiorecorder
def self_report_ui(label: str, key_prefix: str):
    st.markdown(f"**Self-report for {label}**")

    presence = st.slider(
        "How present did this feel?",
        0, 10, 5,
        key=f"{key_prefix}_presence"
    )

    comfort = st.slider(
        "How comfortable did this feel?",
        0, 10, 5,
        key=f"{key_prefix}_comfort"
    )

    return presence, comfort

st.set_page_config(page_title="Vocal Presence Mirror", layout="wide")
st.title("Vocal Presence Mirror (prototype)")
st.caption("Compare two takes of the same phrase: Regulated vs Released. Record in-browser or upload files.")

SR = 22050
HOP = 256
N_FFT = 2048

# ---------- Audio helpers ----------
def bytes_to_audio(file_bytes: bytes, target_sr=SR):
    """Load audio bytes via soundfile, resample, mono, normalize."""
    y, orig_sr = sf.read(io.BytesIO(file_bytes))
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)
    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)
    y = y / (np.max(np.abs(y)) + 1e-9)
    return y, target_sr

def numpy_to_wav_bytes(y: np.ndarray, sr: int) -> bytes:
    bio = io.BytesIO()
    sf.write(bio, y, sr, format="WAV")
    return bio.getvalue()

def band_energy_ratio(y, sr, fmin, fmax):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    band = (freqs >= fmin) & (freqs <= fmax)
    return float(S[band].sum() / (S.sum() + 1e-12))

def spectral_features(y, sr):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))

    centroid = float(librosa.feature.spectral_centroid(S=S, sr=sr).mean())
    bandwidth = float(librosa.feature.spectral_bandwidth(S=S, sr=sr).mean())
    rolloff = float(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85).mean())
    flatness = float(librosa.feature.spectral_flatness(S=S).mean())

    # Simple spectral flux proxy
    flux = float(np.mean(np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0))))

    # f0 via YIN
    f0 = librosa.yin(y, fmin=70, fmax=900, sr=sr, frame_length=N_FFT, hop_length=HOP)
    f0 = np.where(np.isfinite(f0), f0, np.nan)
    f0_std = float(np.nanstd(f0))
    f0_cv = float(f0_std / (np.nanmean(f0) + 1e-9))

    # RMS envelope variability
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP).flatten()
    rms_var = float(np.std(rms) / (np.mean(rms) + 1e-9))

    # High-frequency energy ratio (breath/noise emphasis)
    hf_ratio = band_energy_ratio(y, sr, 3000, 8000)

    return {
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "flatness": flatness,
        "flux": flux,
        "f0_cv": f0_cv,
        "rms_var": rms_var,
        "hf_ratio": hf_ratio,
        "f0_track": f0,
        "rms_track": rms,
    }

def presence_index(feat):
    """
    Transparent heuristic composite (higher = more instability/noise/spread).
    Keep weights explicit in your paper.
    """
    z = 0.0
    z += 1.4 * feat["flatness"]
    z += 1.2 * feat["hf_ratio"]
    z += 0.8 * np.tanh(feat["flux"] / 50.0)
    z += 0.8 * np.tanh(feat["f0_cv"] * 10.0)
    z += 0.6 * np.tanh(feat["rms_var"] * 3.0)
    z += 0.4 * np.tanh(feat["bandwidth"] / 3000.0)
    return float(z)

def chaos_morph(y, sr, chaos=0.0):
    chaos = float(np.clip(chaos, 0.0, 1.0))
    if chaos == 0.0:
        return y.copy()

    # shaped noise (high-passed)
    noise = np.random.randn(len(y)).astype(np.float32)
    b, a = butter(2, 2000 / (sr / 2), btype="highpass")
    noise = lfilter(b, a, noise)
    noise = noise / (np.max(np.abs(noise)) + 1e-9)

    # mild micro-wobble via time-warp
    t = np.linspace(0, 1, len(y), endpoint=False)
    wobble = 1.0 + chaos * 0.01 * np.sin(2 * np.pi * 6 * t) + chaos * 0.004 * np.sin(2 * np.pi * 13 * t)
    idx = np.cumsum(wobble)
    idx = idx * (len(y) - 1) / idx[-1]
    y_w = np.interp(idx, np.arange(len(y)), y).astype(np.float32)

    out = (1.0 - 0.25 * chaos) * y_w + (0.20 * chaos) * noise
    out = out / (np.max(np.abs(out)) + 1e-9)
    return out

# ---------- UI: Acquire audio (Record or Upload) ----------
st.subheader("1) Provide two takes")

colA, colB = st.columns(2)

def take_input_ui(label: str, key_prefix: str):
    st.markdown(f"### {label}")
    tab_rec, tab_up = st.tabs(["Record", "Upload"])

    audio_bytes = None

    with tab_rec:
        st.write("Press record, speak/sing, press stop. Then it appears below.")
        rec = audiorecorder(f"Record {label}", f"Stop {label}", key=f"{key_prefix}_rec")
        if rec is not None and len(rec) > 0:
            # audiorecorder returns an AudioSegment-like object with export()
            wav_io = io.BytesIO()
            rec.export(wav_io, format="wav")
            audio_bytes = wav_io.getvalue()
            st.audio(audio_bytes, format="audio/wav")

    with tab_up:
        up = st.file_uploader(f"Upload audio for {label}", type=["wav", "flac", "aiff", "aif", "mp3", "m4a"], key=f"{key_prefix}_up")
        if up is not None:
            audio_bytes = up.read()
            st.audio(audio_bytes)

    return audio_bytes

with colA:
    bytesA = take_input_ui("Take A — Regulated / controlled", "A")
presenceA = comfortA = None
if bytesA:
    presenceA, comfortA = self_report_ui("Take A", "A")

with colB:
    bytesB = take_input_ui("Take B — Released / present", "B")
presenceB = comfortB = None
if bytesB:
    presenceB, comfortB = self_report_ui("Take B", "B")

# ---------- Analysis ----------
if bytesA and bytesB:
    yA, sr = bytes_to_audio(bytesA, target_sr=SR)
    yB, _ = bytes_to_audio(bytesB, target_sr=SR)

    featA = spectral_features(yA, sr)
    featB = spectral_features(yB, sr)

    idxA = presence_index(featA)
    idxB = presence_index(featB)
    st.subheader("Self-report comparison")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Felt presence (A)", presenceA)
    c2.metric("Felt presence (B)", presenceB, delta=presenceB - presenceA)
    c3.metric("Comfort (A)", comfortA)
    c4.metric("Comfort (B)", comfortB, delta=comfortB - comfortA)

    st.divider()
    st.subheader("2) Results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Presence Index (A)", f"{idxA:.3f}")
    c2.metric("Presence Index (B)", f"{idxB:.3f}", delta=f"{(idxB - idxA):.3f}")
    c3.metric("Δ Presence (B−A)", f"{(idxB - idxA):.3f}")

    show_keys = ["flatness", "hf_ratio", "flux", "f0_cv", "rms_var", "centroid", "bandwidth", "rolloff"]
    table = {
        "feature": show_keys,
        "A": [featA[k] for k in show_keys],
        "B": [featB[k] for k in show_keys],
        "Δ (B−A)": [featB[k] - featA[k] for k in show_keys],
    }
    st.dataframe(table, use_container_width=True)

    st.subheader("3) Tracks (intuition)")
    fig = plt.figure()
    plt.plot(featA["rms_track"], label="RMS A")
    plt.plot(featB["rms_track"], label="RMS B")
    plt.legend()
    plt.title("RMS envelope (intensity modulation proxy)")
    st.pyplot(fig)

    fig2 = plt.figure()
    plt.plot(featA["f0_track"], label="f0 A")
    plt.plot(featB["f0_track"], label="f0 B")
    plt.legend()
    plt.title("Estimated f0 track (micro-variability shows as jittery contour)")
    st.pyplot(fig2)

    st.subheader("4) Chaos Morph (synthesis-lite)")
    chaos = st.slider("Morph Take A toward controlled instability", 0.0, 1.0, 0.0, 0.05)
    yM = chaos_morph(yA, sr, chaos=chaos)
    st.audio(numpy_to_wav_bytes(yM, sr), format="audio/wav")

else:
    st.info("Provide both takes (record or upload) to run the analysis.")
