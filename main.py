import os, tempfile, json
import numpy as np
import librosa
import anthropic
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="NarrativeIQ API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_env():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

load_env()

# Also accept key directly from environment (Railway sets this)
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

ARCHETYPES = ["slow-burn", "quiet-storm", "open-road", "spark", "lantern", "tide"]

def extract_features(audio_path: str) -> dict:
    y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=300)

    # pitch / F0 via pyin
    f0, voiced_flag, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
    f0_clean = f0[voiced_flag & ~np.isnan(f0)]
    pitch_mean   = float(np.mean(f0_clean))   if len(f0_clean) > 0 else 0
    pitch_std    = float(np.std(f0_clean))    if len(f0_clean) > 0 else 0
    pitch_range  = float(np.ptp(f0_clean))    if len(f0_clean) > 0 else 0

    # energy / RMS
    rms = librosa.feature.rms(y=y)[0]
    energy_mean  = float(np.mean(rms))
    energy_std   = float(np.std(rms))
    # energy arc: compare first third vs last third
    third = len(rms) // 3
    energy_arc   = float(np.mean(rms[-third:]) - np.mean(rms[:third]))

    # tempo / rhythm
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    tempo_val    = float(tempo) if np.isscalar(tempo) else float(tempo[0])

    # spectral contrast — timbral richness
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean = float(np.mean(contrast))

    # pause detection via silence
    intervals = librosa.effects.split(y, top_db=30)
    total_dur = len(y) / sr
    speech_dur = sum((e - s) for s, e in intervals) / sr
    pause_ratio = float(1 - (speech_dur / total_dur)) if total_dur > 0 else 0
    n_pauses = len(intervals) - 1

    # speaking rate proxy (zero crossing rate)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = float(np.mean(zcr))

    # MFCCs — voice texture
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = [float(x) for x in np.mean(mfcc, axis=1)]

    return {
        "duration_seconds": round(total_dur, 1),
        "pitch_mean_hz":    round(pitch_mean, 1),
        "pitch_std_hz":     round(pitch_std, 1),
        "pitch_range_hz":   round(pitch_range, 1),
        "energy_mean":      round(energy_mean, 4),
        "energy_std":       round(energy_std, 4),
        "energy_arc":       round(energy_arc, 4),
        "tempo_bpm":        round(tempo_val, 1),
        "spectral_contrast":round(contrast_mean, 2),
        "pause_ratio":      round(pause_ratio, 3),
        "pause_count":      n_pauses,
        "zcr_mean":         round(zcr_mean, 4),
        "mfcc_means":       [round(x, 2) for x in mfcc_means],
    }

def classify_with_claude(features: dict) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or api_key == "your_api_key_here":
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set in api/.env")

    client = anthropic.Anthropic(api_key=api_key)

    system = """You are NarrativeIQ's voice analysis engine. You receive acoustic features extracted from a person telling a story and determine their vocal storytelling archetype.

The six archetypes are:
- slow-burn: High warmth, rising energy arc, patient pacing, low-to-mid pitch range. Voice builds trust slowly.
- quiet-storm: Controlled energy, low variability, precise pacing, meaningful pauses. Intensity under stillness.
- open-road: High pitch variability, curious wandering tempo, lots of vocal texture variation. Exploratory energy.
- spark: High energy, fast tempo, wide pitch range, low pause ratio. Electric and vivid.
- lantern: Consistent energy, steady tempo, low variation, clear and grounding. Reliable pacing.
- tide: Dramatic energy arc swings, high contrast between soft and loud, rhythmic pauses, powerful build-release.

Respond ONLY with a valid JSON object, no markdown, no explanation outside the JSON:
{
  "archetype": "<one of the six ids>",
  "confidence": <0.0-1.0>,
  "warmth": <0-100>,
  "emotional_range": <0-100>,
  "authenticity": <0-100>,
  "storytelling_energy": <0-100>,
  "curiosity_index": <0-100>,
  "narrative_rhythm": <0-100>,
  "insight_1": "<specific observation about their voice, 1-2 sentences>",
  "insight_2": "<another specific observation, 1-2 sentences>",
  "insight_3": "<a third specific observation, 1-2 sentences>"
}"""

    user = f"Analyze these vocal features from a storytelling session and classify the archetype:\n\n{json.dumps(features, indent=2)}"

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=600,
        system=system,
        messages=[{"role": "user", "content": user}],
    )

    raw = message.content[0].text.strip()
    # strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return json.loads(raw)

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    content_type = file.content_type or ''
    if 'mp4' in content_type or 'm4a' in content_type:
        suffix = '.m4a'
    elif 'webm' in content_type:
        suffix = '.webm'
    elif 'wav' in content_type:
        suffix = '.wav'
    else:
        suffix = '.m4a'  # default for mobile
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        features = extract_features(tmp_path)
        result   = classify_with_claude(features)
        result["features"] = features
        return result
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Claude returned invalid JSON")
    finally:
        os.unlink(tmp_path)

@app.get("/health")
def health():
    return {"status": "ok"}
