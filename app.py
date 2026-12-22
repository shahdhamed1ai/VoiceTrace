import os, io, subprocess, torch, librosa, numpy as np, pandas as pd
import streamlit as st, matplotlib.pyplot as plt
from features import SR, LEN, Extractor, make_head

OUT = os.getenv("DF_OUT", ".")
BG, INK, REAL, FAKE = "#10243A", "#EAF2F8", "#4FD1C5", "#FF7A6B"
st.set_page_config(page_title="VoiceTrace", page_icon="🎙️", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Manrope:wght@400;600&display=swap');
html, body, p, label {{font-family:Manrope,sans-serif}}
h1,h2,h3 {{font-family:Syne,sans-serif !important}}
h1 {{font-size:clamp(2.4rem,7vw,4.5rem) !important; line-height:1}}
.verdict {{border-left:10px solid var(--c); padding:1rem 1.5rem; margin:1rem 0; background:#17314D}}
.verdict b {{font:800 2.4rem Syne,sans-serif; color:var(--c); display:block}}
.strip {{display:flex; gap:3px; height:56px; margin:.5rem 0}}
.strip div {{flex:1; border-radius:3px}}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    ck = torch.load(os.path.join(OUT, "best_model.pt"), map_location="cpu", weights_only=False)
    head = make_head(**ck["cfg"]); head.load_state_dict(ck["state"]); head.eval()
    return Extractor(), head, ck

st.title("VoiceTrace")
st.write("Is this voice real or generated? Every 2 seconds of the clip is checked separately.")
tab_check, tab_exp = st.tabs(["Check a clip", "Experiments"])

with tab_check:
    up = st.file_uploader("Upload audio", type=["wav", "mp3", "flac", "mpeg", "m4a", "ogg", "opus", "mp4", "aac"])
    mic = st.audio_input("Or record your voice") if hasattr(st, "audio_input") else None
    src = up or mic
    if src is None:
        st.info("Upload or record a clip to start.")
    else:
        data = src.getvalue()
        st.audio(data)
        try:
            open("/tmp/in_audio", "wb").write(data)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "/tmp/in_audio", "-t", "60", "-ac", "1", "-ar", "16000", "/tmp/in_audio.wav"], check=True)
            y, _ = librosa.load("/tmp/in_audio.wav", sr=SR)
        except Exception:
            st.error("This file couldn't be read. Try a WAV file."); st.stop()
        if len(y) < SR // 2:
            st.warning("The clip is too short. Use at least half a second."); st.stop()
        ex, head, ck = load(); name = ck["name"]
        chunks = [y[i:i + LEN] for i in range(0, len(y), LEN)]
        if len(chunks) > 1 and len(chunks[-1]) < SR: chunks.pop()
        x = np.stack([np.pad(c, (0, LEN - len(c))) for c in chunks]).astype("float32")
        with torch.no_grad():
            f = (ex(torch.from_numpy(x))[:, ck["layer"]] - ck["mean"]) / ck["std"]
            p = torch.softmax(head(f), 1)[:, 0].numpy()
        t = ck["threshold"]
        p = np.where(p >= t, .5 + .5 * (p - t) / (1 - t + 1e-9), .5 * p / (t + 1e-9))
        score = float(p.mean())
        label, color, val = ("Likely fake", FAKE, score) if score >= .5 else ("Likely real", REAL, 1 - score)
        st.markdown(f'<div class="verdict" style="--c:{color}"><b>{label}</b>'
                    f'Model score {val:.0%} (model: {name}). This is an estimate, not proof.</div>',
                    unsafe_allow_html=True)
        st.subheader("Timeline")
        cells = "".join(f'<div title="{i*2}-{i*2+2}s: fake {v:.0%}" style="background:{FAKE if v>=.5 else REAL};'
                        f'opacity:{.35 + .65*abs(v-.5)*2:.2f}"></div>' for i, v in enumerate(p))
        st.markdown(f'<div class="strip">{cells}</div>', unsafe_allow_html=True)
        st.caption("Coral means fake, teal means real. Stronger color means a more decided score.")
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), facecolor=BG)
        axes[0].plot(np.arange(len(y)) / SR, y, color=color, lw=.6)
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR), ref=np.max)
        axes[1].imshow(mel, origin="lower", aspect="auto", cmap="magma")
        for ax, t in zip(axes, ["Waveform", "Mel spectrogram"]):
            ax.set_title(t, color=INK); ax.set_facecolor(BG); ax.tick_params(colors=INK)
        fig.tight_layout(); st.pyplot(fig)

with tab_exp:
    path = os.path.join(OUT, "results.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        st.dataframe(df, hide_index=True)
        st.bar_chart(df.set_index("experiment")[["dev", "test_for", "test_itw"]], stack=False)
    else:
        st.info("Run the notebook experiments to fill this table.")