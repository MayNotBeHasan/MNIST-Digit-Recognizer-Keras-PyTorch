"""Local handwritten-digit web demo. Start with python -m deep_learning_lab.digit_app."""
import base64
from io import BytesIO
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .mnist import ROOT

app = FastAPI(title="MNIST Digit Recognizer")
model = None


def prepare_image(image):
    """Convert white ink on black into a centered MNIST-shaped float array."""
    gray = image.convert("L")
    box = gray.point(lambda p: 255 if p > 25 else 0).getbbox()
    if box is None:
        raise ValueError("Draw a digit before predicting.")
    crop = gray.crop(box)
    crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, ((28-crop.width)//2, (28-crop.height)//2))
    pixels = np.asarray(canvas, dtype=np.float32)
    yy, xx = np.indices(pixels.shape)
    mass = pixels.sum()
    if mass:
        dx = int(round(13.5 - (xx*pixels).sum()/mass))
        dy = int(round(13.5 - (yy*pixels).sum()/mass))
        shifted = Image.new("L", (28, 28), 0)
        shifted.paste(canvas, (dx, dy))
        pixels = np.asarray(shifted, dtype=np.float32)
    return pixels.reshape(1, 784) / 255.0


def get_model():
    global model
    if model is None:
        import keras
        path = ROOT / "artifacts/mnist-relu.keras"
        if not path.exists():
            raise FileNotFoundError("Train the MNIST model first with python -m deep_learning_lab.mnist.")
        model = keras.models.load_model(path, compile=False)
    return model


class Drawing(BaseModel):
    image: str


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "digit_canvas.html").read_text(encoding="utf8")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(drawing: Drawing):
    start = perf_counter()
    try:
        if len(drawing.image) > 2_000_000:
            raise ValueError("Image is too large.")
        raw = base64.b64decode(drawing.image.split(",", 1)[-1], validate=True)
        with Image.open(BytesIO(raw)) as image:
            inputs = prepare_image(image)
        import keras
        probabilities = keras.ops.convert_to_numpy(get_model()(inputs, training=False))[0]
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"digit": int(np.argmax(probabilities)), "probabilities": probabilities.tolist(),
            "latency_ms": round((perf_counter()-start)*1000, 2)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
