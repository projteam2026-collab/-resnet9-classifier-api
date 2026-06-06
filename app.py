import io
import os
import math
import logging
from typing import List, Tuple, Dict, Any

from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


MODEL_PATH = os.environ.get("MODEL_PATH", "resnet9_final.pth")
MAX_CONTENT_LENGTH = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", 0.55))
MARGIN_THRESHOLD = float(os.environ.get("MARGIN_THRESHOLD", 0.15))
TOP_K = int(os.environ.get("TOP_K", 3))
MIN_IMAGE_SIZE = int(os.environ.get("MIN_IMAGE_SIZE", 32))


def conv_block(in_channels: int, out_channels: int, pool: bool = False) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)

        self.residual1 = nn.Sequential(
            conv_block(128, 128),
            conv_block(128, 128),
        )

        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)

        self.residual2 = nn.Sequential(
            conv_block(512, 512),
            conv_block(512, 512),
        )

        self.pool = nn.AdaptiveMaxPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.residual1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.residual2(out) + out
        out = self.pool(out)
        out = self.flatten(out)
        out = self.dropout(out)
        return self.classifier(out)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
class_names: List[str] = []
image_size = 256
transform = None

# ---- Plant Gate (MobileNet pretrained) ----
PLANT_GATE_ENABLED = os.environ.get("PLANT_GATE_ENABLED", "1") == "1"
PLANT_GATE_THRESHOLD = float(os.environ.get("PLANT_GATE_THRESHOLD", 0.25))  # جرّب 0.25~0.5
REJECTED_CONFIDENCE = float(os.environ.get("REJECTED_CONFIDENCE", 0.15))

plant_gate_model = None
plant_gate_preprocess = None
plant_gate_categories = None
plant_gate_plant_indices = None

PLANT_KEYWORDS = {
    "plant", "leaf", "tree", "flower", "seed", "fruit", "vegetable", "mushroom", "fungus", "herb",
    "corn", "tomato", "strawberry", "pineapple", "banana", "cucumber", "pepper", "cabbage", "broccoli",
    "cauliflower", "orange", "lemon", "apple", "pear", "peach", "grape", "fig", "pomegranate",
    "rose", "daisy", "sunflower", "tulip", "lotus", "palm", "pine", "oak", "maple",
}

def load_plant_gate():
    global plant_gate_model, plant_gate_preprocess, plant_gate_categories, plant_gate_plant_indices
    weights = MobileNet_V3_Small_Weights.DEFAULT
    plant_gate_model = mobilenet_v3_small(weights=weights).to(DEVICE)
    plant_gate_model.eval()
    plant_gate_preprocess = weights.transforms()
    plant_gate_categories = weights.meta["categories"]

    # precompute plant-like class indices across ALL 1000 classes
    plant_gate_plant_indices = []
    for i, label in enumerate(plant_gate_categories):
        low = label.lower()
        if any(k in low for k in PLANT_KEYWORDS):
            plant_gate_plant_indices.append(i)

    logger.info(f"Plant-gate plant-like classes: {len(plant_gate_plant_indices)} / {len(plant_gate_categories)}")

def is_plant_image(pil_image: Image.Image) -> Dict[str, Any]:
    if plant_gate_model is None or plant_gate_plant_indices is None:
        load_plant_gate()

    img = pil_image.convert("RGB")
    x = plant_gate_preprocess(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = plant_gate_model(x)
        probs = torch.softmax(logits, dim=1)[0]  # [1000]

    # plant_score = sum of probabilities over plant-like classes
    if len(plant_gate_plant_indices) == 0:
        plant_score = 0.0
    else:
        plant_score = float(probs[plant_gate_plant_indices].sum().item())

    # top5 for debugging فقط
    top_probs, top_idxs = torch.topk(probs, k=5)
    top5 = []
    for p, idx in zip(top_probs.tolist(), top_idxs.tolist()):
        top5.append({"label": plant_gate_categories[idx], "score": round(float(p), 4)})

    return {
        "is_plant": plant_score >= PLANT_GATE_THRESHOLD,
        "plant_score": round(plant_score, 4),
        "top5": top5,
        "threshold": PLANT_GATE_THRESHOLD,
    }
# ---- end Plant Gate ----

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model_and_metadata(model_path: str):
    checkpoint = torch.load(model_path, map_location=DEVICE)

    loaded_class_names = checkpoint["class_names"]
    loaded_num_classes = checkpoint["num_classes"]
    loaded_image_size = checkpoint["image_size"]

    loaded_model = ResNet9(in_channels=3, num_classes=loaded_num_classes).to(DEVICE)
    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()

    # مطابق لما ظهر في notebook: Resize + ToTensor فقط
    loaded_transform = transforms.Compose([
        transforms.Resize((loaded_image_size, loaded_image_size)),
        transforms.ToTensor(),
    ])

    return loaded_model, loaded_class_names, loaded_image_size, loaded_transform


# def prepare_image(file_bytes: bytes) -> torch.Tensor:
#     image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
#
#     if image.width < MIN_IMAGE_SIZE or image.height < MIN_IMAGE_SIZE:
#         raise ValueError(f"Image is too small. Minimum size is {MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE}px.")
#
#     tensor = transform(image).unsqueeze(0).to(DEVICE)
#     return tensor
def prepare_image_pil(image: Image.Image) -> torch.Tensor:
    if image.width < MIN_IMAGE_SIZE or image.height < MIN_IMAGE_SIZE:
        raise ValueError(f"Image is too small. Minimum size is {MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE}px.")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    return tensor

def normalized_entropy(probs: torch.Tensor) -> float:
    # probs shape: [1, C]
    eps = 1e-12
    p = probs.clamp_min(eps)
    entropy = -(p * p.log()).sum(dim=1).item()
    max_entropy = math.log(p.shape[1])
    return float(entropy / max_entropy) if max_entropy > 0 else 0.0


def predict_tensor(input_tensor: torch.Tensor) -> Dict[str, Any]:
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(probabilities, k=min(TOP_K, probabilities.shape[1]), dim=1)

    probs = top_probs[0].tolist()
    indices = top_indices[0].tolist()

    top_k = [
        {
            "label": class_names[idx],
            "score": round(float(score), 4)
        }
        for idx, score in zip(indices, probs)
    ]

    p1 = float(probs[0])
    p2 = float(probs[1]) if len(probs) > 1 else 0.0
    margin = p1 - p2
    ent = normalized_entropy(probabilities)

    predicted_label = class_names[indices[0]]

    status = "ok"
    if p1 < CONFIDENCE_THRESHOLD or margin < MARGIN_THRESHOLD:
        status = "uncertain"

    return {
        "status": status,
        "prediction": predicted_label,
        "confidence": round(p1, 4),
        "margin": round(margin, 4),
        "entropy": round(ent, 4),
        "top_k": top_k,
    }


try:
    model, class_names, image_size, transform = load_model_and_metadata(MODEL_PATH)
    logger.info(f"Model loaded successfully from: {MODEL_PATH}")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Number of classes: {len(class_names)}")
    logger.info(f"Image size: {image_size}x{image_size}")
except Exception:
    logger.exception("Failed to load model")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if model is not None else "error",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "device": str(DEVICE),
        "num_classes": len(class_names),
        "image_size": image_size,
    }), 200 if model is not None else 500


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or transform is None or not class_names:
        return jsonify({"error": "Model is not loaded correctly on the server."}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file part in request. Send the image using form field 'file'."}), 400

    file = request.files["file"]

    if file.filename is None or file.filename.strip() == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Allowed types: png, jpg, jpeg, webp, bmp."}), 400

    try:
        file_bytes = file.read()
        if not file_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400

        pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")

        if PLANT_GATE_ENABLED:
            gate = is_plant_image(pil)
            if not gate["is_plant"]:
                return jsonify({
                    "status": "rejected",
                    "prediction": "Unknown",
                    "confidence": round(REJECTED_CONFIDENCE, 4),
                    "reason": "non_plant_image",
                    "plant_gate": gate,  # اختياري (مفيد للتصحيح)
                    "top_k": [],
                }), 200
        if not file_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400

        input_tensor = prepare_image_pil(pil)
        result = predict_tensor(input_tensor)

        if result["status"] == "uncertain":
            return jsonify(result), 422

        return jsonify(result), 200

    except UnidentifiedImageError:
        return jsonify({"error": "Invalid image file."}), 400

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed due to an internal server error."}), 500


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File is too large. Maximum allowed size is 10 MB."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
