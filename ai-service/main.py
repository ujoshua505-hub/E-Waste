import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# ---------------------------------------------------------------
# 1. LOAD THE MODEL (runs once, when the server starts)
# ---------------------------------------------------------------
# Path(__file__).parent = the folder this main.py is in,
# so it works no matter where you run the command from.
MODEL_PATH = Path(__file__).parent / "e_waste_classifier.onnx"

if not MODEL_PATH.exists():
    raise SystemExit(f"Model file not found: {MODEL_PATH}\n"
                     "Put e_waste_classifier.onnx in the same folder as main.py.")

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
print("Model loaded OK:", MODEL_PATH.name)

# ---------------------------------------------------------------
# 2. LABELS
# ---------------------------------------------------------------
# Position in this list = the class number the model returns.
# This is the alphabetical folder order from your training dataset
# (checked against the test images: 94% accuracy).
CLASS_NAMES = [
    "Battery",          # 0
    "Keyboard",         # 1
    "Microwave",        # 2
    "Mobile",           # 3
    "Mouse",            # 4
    "PCB",              # 5
    "Player",           # 6
    "Printer",          # 7
    "Television",       # 8
    "Washing Machine",  # 9
]

# The category names the website understands
VALID_CATEGORIES = {"Laptop", "Mobile Phone", "Monitor", "Keyboard", "Mouse",
                    "Circuit Board", "Charger or Cable", "Battery", "Other Electronics"}

# Model label -> website category (only for names that differ)
TO_WEBSITE_CATEGORY = {
    "Mobile": "Mobile Phone",
    "PCB": "Circuit Board",
    # Microwave, Player, Printer, Television and Washing Machine have no website
    # category yet, so they fall back to "Other Electronics".
    # When you add them to the website, add them to VALID_CATEGORIES above.
}

# Below this confidence (%), the website should ask the user to double-check.
# On the test set: 70% kept 273/300 images and raised accuracy from 94% to 97.8%.
LOW_CONFIDENCE = 70

# ---------------------------------------------------------------
# 3. THE API
# ---------------------------------------------------------------
app = FastAPI(title="EcoLoop AI Classifier")

# CORS = lets your website (a different address) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000","http://localhost:3001", "http://127.0.0.1:3001","http://localhost:3002", "http://127.0.0.1:3002","https://ecoloop-delta-two.vercel.app"],  # add your real site URL later
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def predict(image):
    image = image.resize((224, 224), Image.BILINEAR)   # same resize style as training
    x = np.array(image, dtype="float32")               # raw 0-255 pixels. NO "/255" (the model does it inside)
    x = np.expand_dims(x, axis=0)                      # model wants a batch: (1, 224, 224, 3)

    probs = session.run(None, {input_name: x})[0][0]
    order = np.argsort(probs)[::-1]                    # best first

    results = []
    for i in order[:3]:
        raw_name = CLASS_NAMES[i]
        results.append({
            "category": raw_name if raw_name in VALID_CATEGORIES
                        else TO_WEBSITE_CATEGORY.get(raw_name, "Other Electronics"),
            "rawClass": raw_name,                      # what the model really saw
            "classIndex": int(i),
            "confidence": round(float(probs[i]) * 100),
        })
    return results


@app.get("/")
def home():
    return {"message": "EcoLoop AI service is running. Open /docs to test."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(status_code=400, detail="Please upload a JPG, PNG or WEBP image.")

    data = await file.read()
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 5 MB).")

    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this image.")

    top3 = predict(image)
    best = top3[0]
    return {
        "category": best["category"],
        "rawClass": best["rawClass"],
        "confidence": best["confidence"],
        "lowConfidence": best["confidence"] < LOW_CONFIDENCE,
        "top3": top3,
        "modelVersion": "v1",
    }


# Lets you start the server with:  python main.py
if __name__ == "__main__":
    print("Starting server... open http://localhost:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
