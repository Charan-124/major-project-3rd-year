import os
import torch
import torchaudio
import gc
import time
import traceback
import uuid
import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import os
from dotenv import load_dotenv

load_dotenv()

# Get credentials from environment instead of hardcoding
TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID')
TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER')
MY_PHONE_NUMBER = os.getenv('MY_PHONE_NUMBER')

# --- TWILIO SETUP ---
try:
    from twilio.rest import Client
    TWILIO_INSTALLED = True
except ImportError:
    TWILIO_INSTALLED = False
    print("⚠️ Twilio library not found. Run 'pip install twilio' to enable SMS.")

# Your Credentials (REMEMBER TO REGENERATE YOUR TOKEN AFTER YOUR EXAMS!)
TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID')
TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER')
MY_PHONE_NUMBER = os.getenv('MY_PHONE_NUMBER')    

# Import your model architecture
from ml_core.models.deep_audio import DeepAudioAdvanced

router = APIRouter()

# ── Configuration ────────────────────────────────────────────────────────
TARGET_SAMPLE_RATE = 22050
N_MELS             = 64
MAX_LENGTH         = 173
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = [
    "Air Conditioner", "Car Horn", "Children Playing", "Dog Bark",
    "Drilling", "Engine Idling", "Gunshot", "Jackhammer", "Siren", "Street Music"
]

# ── Load model once at startup ───────────────────────────────────────────
print(f"🖥️  Device: {DEVICE}")
model = DeepAudioAdvanced(num_classes=10).to(DEVICE)
weights_path = "ml_core/weights/best_model.pt"

if os.path.exists(weights_path):
    state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    print("✅ Weights loaded.")
else:
    print("⚠️  best_model.pt not found — random weights.")

model.eval()

_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=TARGET_SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=N_MELS
)
_db_transform = torchaudio.transforms.AmplitudeToDB()

inference_count = 0

# ── Preprocessing ────────────────────────────────────────────────────────
def process_audio(file_path: str) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(file_path, backend="soundfile")
    if waveform.numel() == 0:
        raise ValueError("Audio file is empty or unreadable.")

    if sample_rate != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, TARGET_SAMPLE_RATE)
        waveform = resampler(waveform)

    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    with torch.no_grad():
        mel_spec     = _mel_transform(waveform)
        log_mel_spec = _db_transform(mel_spec)

    if log_mel_spec.shape[2] > MAX_LENGTH:
        log_mel_spec = log_mel_spec[:, :, :MAX_LENGTH]
    else:
        padding = MAX_LENGTH - log_mel_spec.shape[2]
        log_mel_spec = torch.nn.functional.pad(log_mel_spec, (0, padding))

    return log_mel_spec.unsqueeze(0)

# ── Endpoint: Audio Detection ────────────────────────────────────────────
@router.post("/detect")
async def detect_audio(file: UploadFile = File(...)):
    global inference_count
    inference_count += 1

    unique_id = str(uuid.uuid4())
    timestamp = int(time.time() * 1000)
    temp_path = f"temp_{timestamp}_{unique_id}_{file.filename}"

    try:
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        with open(temp_path, "wb") as f:
            f.write(content)

        input_tensor = process_audio(temp_path).to(DEVICE)
        
        with torch.no_grad():
            logits = model(input_tensor)
            probs  = torch.nn.functional.softmax(logits, dim=1)

        probs_np = probs.squeeze(0).cpu().numpy()
        predicted_idx  = int(np.argmax(probs_np))
        confidence_pct = round(float(probs_np[predicted_idx]) * 100, 2)
        detected_class = CLASSES[predicted_idx]
        is_emergency   = detected_class in ["Gunshot", "Siren"]

        top5_idx = np.argsort(probs_np)[::-1][:5]
        top5 = [{"class": CLASSES[i], "confidence": round(float(probs_np[i]) * 100, 2)} for i in top5_idx]

        print(f"✅  {detected_class}  ({confidence_pct}%)")

        return JSONResponse(
            content={
                "status": "success",
                "file": file.filename,
                "detected_class": detected_class,
                "confidence": confidence_pct,
                "emergency": is_emergency,
                "top5": top5
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"\n❌  CRITICAL ERROR: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        gc.collect()

# ── Endpoint: Manual SMS Dispatch ────────────────────────────────────────
class AlertPayload(BaseModel):
    detected_class: str
    confidence: float

@router.post("/dispatch-sms")
async def dispatch_sms(payload: AlertPayload):
    if TWILIO_INSTALLED:
        try:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            message = client.messages.create(
                body=f"🚨 MANUAL DISPATCH TRIGGERED: {payload.detected_class} ({payload.confidence}%) confirmed at Node Alpha-7. Immediate action requested.",
                from_=TWILIO_PHONE_NUMBER,
                to=MY_PHONE_NUMBER
            )
            print(f"📱 Manual Dispatch SMS Sent: {message.sid}")
            return {"status": "success", "message": "SMS Dispatched successfully"}
        except Exception as e:
            print(f"⚠️ Twilio Error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    else:
        raise HTTPException(status_code=500, detail="Twilio is not configured.")