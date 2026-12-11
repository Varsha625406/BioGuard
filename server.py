import io
import os
import sys
import base64
import pathlib
import torch

# Patch torch.load to default to weights_only=False for YOLOv5 backward compatibility
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from app.services.hardware_service import hardware_service

# Fix for loading models trained on Linux/Posix on Windows
if os.name == 'nt':
    pathlib.PosixPath = pathlib.WindowsPath

BASE_DIR = pathlib.Path(__file__).parent
MODEL_PATH = str(BASE_DIR / "best.pt")
LOCAL_YOLOV5 = BASE_DIR / "yolov5"

app = FastAPI(title="Bio-Medical Waste Classification API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_model():
    """Load the custom YOLOv5 model.

    Prefers a local ./yolov5 checkout; falls back to downloading
    the official ultralytics/yolov5 repo via torch.hub.
    """
    # Monkeypatch torch.load to bypass the weights_only=True default in PyTorch 2.6+
    _original_load = torch.load
    def safe_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    torch.load = safe_load
    
    if (LOCAL_YOLOV5 / "hubconf.py").exists():
        sys.path.insert(0, str(LOCAL_YOLOV5))
        return torch.hub.load(str(LOCAL_YOLOV5), 'custom', path=MODEL_PATH, source='local')
    return torch.hub.load('ultralytics/yolov5', 'custom', path=MODEL_PATH, trust_repo=True)


# Load Model
print("Loading YOLOv5 model...")
try:
    model = load_model()
    model.conf = 0.55
    model.iou = 0.45
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Multi-language Disposal & Risk Intelligence (Tamil Nadu Pollution Control Board - TNPCB Guidelines)
DISPOSAL_INFO = {
    "en": {
        0: {
            "name": "Disposable Waste",
            "color": (68, 68, 239), "hex": "#EF4444", "risk": "🔴 CONTAMINATED",
            "bin": "Red Category",
            "tnpcb_action": "♨️ AUTOCLAVE + SHRED (RECYCLE)",
            "tnpcb_method": "Autoclaving (121°C, 15 psi for 30 mins) or Hydroclaving, followed by shredding. STRICTLY DO NOT BURN (prevents toxic Dioxin/Furan release). Send to authorized TNPCB recycler.",
            "tnpcb_rule": "TNPCB Non-Burn Protocol: Recyclable Contaminated Plastics",
            "instructions": ["Place in RED bin", "Autoclave & Shred before recycling", "DO NOT INCINERATE / BURN"]
        },
        1: {
            "name": "Infectious Waste",
            "color": (36, 191, 251), "hex": "#FBBF24", "risk": "🟡 INFECTIOUS",
            "bin": "Yellow Category",
            "tnpcb_action": "🔥 INCINERATION (HIGH TEMP BURN)",
            "tnpcb_method": "High-temperature incineration at >1050°C in double-chamber CBMWTF facility or Plasma Pyrolysis.",
            "tnpcb_rule": "TNPCB High-Thermal Protocol: Anatomical, Soiled & Infectious Waste",
            "instructions": ["Place in YELLOW bin", "Incinerate at approved CBMWTF facility", "Seal in double-layered yellow bag"]
        },
        2: {
            "name": "Glass / Sharps",
            "color": (246, 130, 59), "hex": "#3B82F6", "risk": "🔵 SHARP WASTE",
            "bin": "Blue Category",
            "tnpcb_action": "🧪 DISINFECT (NaOCl) + RECYCLE",
            "tnpcb_method": "Soaking in 1-2% Sodium Hypochlorite / Autoclaving followed by glass recycling or return to foundry.",
            "tnpcb_rule": "TNPCB Chemical Disinfection Protocol: Glassware & Metal Implants",
            "instructions": ["Place in BLUE bin / Puncture-proof container", "Disinfect with Sodium Hypochlorite", "Send to glass foundry for recycling"]
        },
        3: {
            "name": "General Waste",
            "color": (39, 24, 17), "hex": "#111827", "risk": "⚫ GENERAL",
            "bin": "Black Category",
            "tnpcb_action": "🗑️ MUNICIPAL DUMP / LANDFILL",
            "tnpcb_method": "Segregated municipal solid waste disposal, composting, or sanitary landfill.",
            "tnpcb_rule": "TNPCB Municipal Waste Protocol: Non-hazardous Solid Waste",
            "instructions": ["Place in BLACK bin", "Municipal composting / Sanitary Landfill", "Non-biomedical general disposal"]
        },
        4: {
            "name": "Mixed Waste / Manual Segregation",
            "color": (22, 115, 249), "hex": "#F97316", "risk": "⚠️ HAZARDOUS MIXED",
            "bin": "Manual Segregation Bin",
            "tnpcb_action": "⚠️ MANUAL SEGREGATION REQUIRED (PUNCTURE PROOF)",
            "tnpcb_method": "Mixed Contaminated Plastic (Glove) + Sharp Needle/Metal detected! DO NOT SHRED OR INCINERATE DIRECTLY. Transfer to Puncture-Proof Manual Segregation Unit.",
            "tnpcb_rule": "TNPCB Mixed Biomedical Hazard Regulation (Rule 4-C)",
            "instructions": ["Place in MANUAL SEGREGATION bin", "Use cut-resistant tongs under safety hood", "Separate metal needle from glove before autoclaving"]
        }
    }
}

def draw_colored_boxes(img, df, lang="en"):
    """Custom drawing to ensure boxes match our legend colors."""
    img_cv = np.array(img)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
    
    lang_info = DISPOSAL_INFO.get(lang, DISPOSAL_INFO["en"])
    
    for _, row in df.iterrows():
        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
        class_id = int(row['class'])
        conf = row['confidence']
        
        info = lang_info.get(class_id, DISPOSAL_INFO["en"][0])
        color = info["color"]
        # Use English name for internal labels to avoid encoding issues in OpenCV draw if fonts are missing
        # But we can try to use localized name if possible. Let's stick to English for the box label for safety.
        label = f"{DISPOSAL_INFO['en'][class_id]['name']} {conf:.2f}"
        label = f"{DISPOSAL_INFO['en'].get(class_id, {}).get('name', 'Item')} {conf:.2f}"
        
        # Draw Box
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 3)
        
        # Draw Label Background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img_cv, (x1, y1 - 25), (x1 + w, y1), color, -1)
        cv2.putText(img_cv, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
    return cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

def fuse_waste_detection(detections: list, metal_detected: bool, lang: str = "en") -> dict:
    """
    Centralized Sensor Fusion Layer between AI classification and Physical Metal Sensor.
    
    Decision Rules:
    CASE 1: AI detects non-metal waste AND metal_detected == False -> Keep AI category & bin.
    CASE 2: AI detects Sharps/Metal AND metal_detected == True -> Confirm Sharps, Bin = Blue Category.
    CASE 3: AI detects non-metal waste (Glove, Plastic, Infectious, General, etc.) AND metal_detected == True
            -> CONFLICT / HIDDEN METAL -> Bin = Manual Segregation Bin.
    CASE 4: AI confidence is low (< 0.55) AND metal_detected == True -> Bin = Manual Segregation Bin.
    CASE 5: AI confidence is low AND metal_detected == False -> Preserve existing AI handling.
    """
    lang_info = DISPOSAL_INFO.get(lang, DISPOSAL_INFO["en"])
    manual_info = lang_info.get(4, DISPOSAL_INFO["en"][4])
    
    if not detections:
        if metal_detected:
            print("[SENSOR FUSION] No AI object detected, but physical metal sensor is ACTIVE -> Manual Segregation")
            return {
                "final_category": manual_info["name"],
                "bin_name": manual_info["bin"],
                "is_mixed_hazard": True,
                "reason": "Physical metal detected without visible AI object."
            }
        return {
            "final_category": "General Waste",
            "bin_name": "Black Category",
            "is_mixed_hazard": False,
            "reason": "No waste detected."
        }

    # Find highest confidence AI detection
    top_item = max(detections, key=lambda d: d.get('confidence', 0.0))
    ai_cls_id = top_item.get('class', 3)
    ai_confidence = top_item.get('confidence', 0.0)
    ai_name = top_item.get('name', 'Unknown')
    
    # Class 2 is Glass / Sharps in model
    is_ai_sharps = (ai_cls_id == 2) or any(k in ai_name.lower() for k in ['needle', 'syringe', 'sharp', 'glass'])
    is_low_conf = ai_confidence < 0.55

    # Check multi-object dual hazard in frame (e.g., both Glove and Needle detected by AI)
    detected_classes = {d['class'] for d in detections}
    has_glove_or_plastic = 0 in detected_classes
    has_sharps_or_needle = 2 in detected_classes
    is_multi_object_hazard = has_glove_or_plastic and has_sharps_or_needle
    
    if is_ai_sharps and metal_detected and not is_multi_object_hazard:
        # CASE 2: AI and physical metal sensor AGREE on Sharps/Metal
        sharps_info = lang_info.get(2, DISPOSAL_INFO["en"][2])
        print(f"[SENSOR FUSION] CASE 2: AI ({ai_name}) & Metal Sensor AGREE on Sharps/Metal -> Bin: {sharps_info['bin']}")
        return {
            "final_category": sharps_info["name"],
            "bin_name": sharps_info["bin"],
            "is_mixed_hazard": False,
            "reason": f"AI ({ai_name}) and physical metal sensor AGREE on Sharps/Metal."
        }
    elif (not is_ai_sharps and metal_detected) or is_multi_object_hazard:
        # CASE 3: CONFLICT / HIDDEN METAL: AI detects non-metal (Glove, Plastic, etc.) but physical metal detected
        print(f"[SENSOR FUSION] CASE 3: CONFLICT / HIDDEN METAL (AI: {ai_name}, Metal: YES) -> Bin: {manual_info['bin']}")
        return {
            "final_category": manual_info["name"],
            "bin_name": manual_info["bin"],
            "is_mixed_hazard": True,
            "reason": f"CONFLICT / HIDDEN METAL: AI detected non-metal '{ai_name}' ({ai_confidence*100:.1f}%), but physical metal sensor detected hidden metal."
        }
    elif is_low_conf and metal_detected:
        # CASE 4: Low confidence AI + physical metal
        print(f"[SENSOR FUSION] CASE 4: Low AI confidence ({ai_confidence*100:.1f}%) + Metal DETECTED -> Bin: {manual_info['bin']}")
        return {
            "final_category": manual_info["name"],
            "bin_name": manual_info["bin"],
            "is_mixed_hazard": True,
            "reason": f"Uncertain AI classification ({ai_confidence*100:.1f}%) with physical metal detected."
        }
    else:
        # CASE 1 & 5: Metal NOT detected -> Keep AI classification
        top_cat_info = lang_info.get(ai_cls_id, DISPOSAL_INFO["en"].get(ai_cls_id, {}))
        bin_name = top_cat_info.get("bin", "Black Category")
        print(f"[SENSOR FUSION] CASE 1: No metal conflict. AI category '{ai_name}' -> Bin: {bin_name}")
        return {
            "final_category": top_cat_info.get("name", ai_name),
            "bin_name": bin_name,
            "is_mixed_hazard": False,
            "reason": f"No metal conflict. AI classification '{ai_name}' preserved."
        }

@app.post("/detect")
async def detect(
    file: UploadFile = File(...), 
    conf: float = Form(0.55), 
    lang: str = Form("en"),
    metal_detected: Optional[bool] = Form(None)
):
    if model is None:
        return {"error": "Model initialization failed."}
    
    # Update confidence
    model.conf = conf
    
    # Read Image and immediately resize using fast OpenCV to max 640px
    contents = await file.read()
    img_np = np.array(Image.open(io.BytesIO(contents)).convert("RGB"))
    
    h, w = img_np.shape[:2]
    max_dim = 640
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img_np = cv2.resize(img_np, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    
    image = Image.fromarray(img_np)
    
    # Inference (force inference size to 640 for speed)
    results = model(image, size=640)
    df = results.pandas().xyxy[0]
    
    # Custom Rendering
    rendered_np = draw_colored_boxes(image, df, lang)
    rendered_img = Image.fromarray(rendered_np)
    
    # Convert to Base64 for the frontend
    buffered = io.BytesIO()
    rendered_img.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    # Prepare Detections & Disposal Info
    detections = []
    summary = {}
    
    lang_info = DISPOSAL_INFO.get(lang, DISPOSAL_INFO["en"])
    
    if not df.empty:
        for class_id in df['class'].unique():
            cls_id = int(class_id)
            cls_df = df[df['class'] == class_id]
            avg_conf = cls_df['confidence'].mean()
            count = len(cls_df)
            
            info = lang_info.get(cls_id, {})
            category_name = info.get("name", f"Class {cls_id}")
            
            summary[category_name] = {
                "count": count,
                "avg_confidence": float(avg_conf),
                "hex": info.get("hex", "#FFFFFF"),
                "risk": info.get("risk", "UNKNOWN"),
                "bin": info.get("bin", "Black Category"),
                "tnpcb_action": info.get("tnpcb_action", "🗑️ MUNICIPAL DUMP / LANDFILL"),
                "tnpcb_method": info.get("tnpcb_method", "Municipal Solid Waste Disposal"),
                "tnpcb_rule": info.get("tnpcb_rule", "TNPCB Standard Protocol"),
                "instructions": info.get("instructions", [])
            }
            
        for _, row in df.iterrows():
            cls_idx = int(row['class'])
            cls_info = lang_info.get(cls_idx, {})
            detections.append({
                "class": cls_idx,
                "name": cls_info.get("name", "Unknown"),
                "confidence": float(row['confidence']),
                "bbox": [float(row['xmin']), float(row['ymin']), float(row['xmax']), float(row['ymax'])],
                "tnpcb_action": cls_info.get("tnpcb_action", "🗑️ MUNICIPAL DUMP / LANDFILL"),
                "tnpcb_method": cls_info.get("tnpcb_method", "Municipal Solid Waste Disposal")
            })

    # Determine effective physical/simulated metal state
    if metal_detected is None:
        effective_metal = hardware_service.is_metal_detected()
    else:
        effective_metal = metal_detected
        hardware_service.set_metal_detected_override(effective_metal)

    fusion_result = fuse_waste_detection(detections, effective_metal, lang)
    bin_name = fusion_result["bin_name"]
    is_mixed_hazard = fusion_result["is_mixed_hazard"]

    if is_mixed_hazard and summary:
        manual_info = lang_info.get(4, DISPOSAL_INFO["en"][4])
        summary["Mixed Waste / Manual Segregation"] = {
            "count": 1,
            "avg_confidence": max([d['confidence'] for d in detections], default=0.95),
            "hex": manual_info["hex"],
            "risk": manual_info["risk"],
            "bin": manual_info["bin"],
            "tnpcb_action": manual_info["tnpcb_action"],
            "tnpcb_method": manual_info["tnpcb_method"],
            "tnpcb_rule": manual_info["tnpcb_rule"],
            "instructions": manual_info["instructions"],
            "fusion_reason": fusion_result["reason"]
        }

    hardware_status = None
    if detections or effective_metal:
        hardware_status = hardware_service.send_sort_command(bin_name)

    return {
        "image": f"data:image/jpeg;base64,{img_str}",
        "detections": detections,
        "summary": summary,
        "hardware": hardware_status,
        "is_mixed_hazard": is_mixed_hazard,
        "metal_detected": effective_metal,
        "fusion_result": fusion_result
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "hardware": hardware_service.get_status()
    }

@app.get("/hardware/status")
@app.get("/api/hardware/status")
def get_hardware_status():
    return hardware_service.get_status()

@app.post("/hardware/test")
@app.post("/api/hardware/test")
def test_hardware(category: str = Form("Red Category")):
    result = hardware_service.send_sort_command(category)
    return {"result": result, "hardware": hardware_service.get_status()}

@app.post("/hardware/metal")
@app.post("/api/hardware/metal")
def set_metal_sensor_status(detected: bool = Form(True)):
    hardware_service.set_metal_detected_override(detected)
    return {"status": "ok", "metal_detected": hardware_service.is_metal_detected(), "hardware": hardware_service.get_status()}

@app.post("/hardware/alarm")
@app.post("/api/hardware/alarm")
def trigger_alarm():
    result = hardware_service.send_alarm_command()
    return {"result": result, "hardware": hardware_service.get_status()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
