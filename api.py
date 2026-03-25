from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import shutil
import torch
import os
from ultralytics import YOLO
from PIL import Image

app = FastAPI()

# 🔓 CORS (IMPORTANTE para Flutter)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# 🔥 CARGAR MODELOS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model1 = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path=os.path.join(BASE_DIR, 'models', 'agave_model.pt')
)

model2 = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path=os.path.join(BASE_DIR, 'models', 'damage_model.pt')
)

model3 = YOLO(os.path.join(BASE_DIR, 'models', 'plagas_yolo11.pt'))

# =========================
# 📚 BASE DE DATOS
# =========================
IP102_INFO = {
    "aphid": {
        "que_es": "Insecto chupador de savia",
        "que_hace": "Debilita la planta y transmite virus",
        "como_trata": "Imidacloprid o jabón potásico",
        "porque_sale": "Clima templado y plantas jóvenes"
    },
    "whitefly": {
        "que_es": "Mosca blanca",
        "que_hace": "Chupa savia y transmite virus",
        "como_trata": "Aceite de neem + insecticida sistémico",
        "porque_sale": "Climas cálidos"
    }
}

# =========================
# 🚀 ENDPOINT
# =========================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    img = Image.open(file_path)

    # 🔹 1. SALUD
    results1 = model1(img)
    detections1 = results1.pandas().xyxy[0]

    estado = "AGAVE_SANO"
    if not detections1.empty:
        estado = "AGAVE_ENFERMO"

    # 🔹 2. DAÑO
    tipo_danio = "N/A"
    if estado == "AGAVE_ENFERMO":
        results2 = model2(img)
        detections2 = results2.pandas().xyxy[0]
        if not detections2.empty:
            tipo_danio = detections2.iloc[0]['name']

    # 🔹 3. PLAGAS
    results3 = model3(img)

    plagas = []
    for box in results3[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        name = results3[0].names[cls]

        info = IP102_INFO.get(name.lower(), {
            "que_es": "No disponible",
            "que_hace": "No disponible",
            "como_trata": "Consultar especialista",
            "porque_sale": "Condiciones ambientales"
        })

        plagas.append({
            "nombre": name,
            "confianza": conf,
            "info": info
        })

    os.remove(file_path)

    return {
        "estado": estado,
        "danio": tipo_danio,
        "plagas": plagas
    }

# =========================
# ▶️ RUN SERVER
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)