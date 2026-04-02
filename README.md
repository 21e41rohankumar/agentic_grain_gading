# Grain Detection - Local YOLOv8m

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your dataset
Export from Roboflow as **YOLOv8 format** and extract to `./dataset/`

```
dataset/
├── data.yaml
├── train/images/ & labels/
├── valid/images/ & labels/
└── test/images/ & labels/
```

### 3. Verify dataset
```bash
python dataset_check/verify_dataset.py
```

### 4. Train model
```bash
python train.py
```
Best model saved → `runs/train/grain_v1/weights/best.pt`

### 5. Start API
```bash
python app.py
```

---

## API Usage

### Health Check
```
GET http://localhost:8888/health
```

### Detect Grains
```
POST http://localhost:8888/detect-upload
Body: form-data → key: image, value: <image file>
```

### Optional confidence threshold
```
POST http://localhost:8888/detect-upload?conf=0.5
```

### Response Example
```json
{
  "status": "success",
  "total": 42,
  "counts": { "healthy": 30, "fungus": 5, "2": 7 },
  "percentages": { "healthy": "71.4%", "fungus": "11.9%", "2": "16.7%" },
  "quality_score": "71.4%",
  "detections": [...],
  "annotated_image": "<base64>"
}
```

---

## Classes (same as Roboflow)
| Class | Meaning |
|-------|---------|
| healthy | Healthy maize kernel |
| fungus | Fungus infected kernel |
| 2 | Broken/Damaged |
| 3 | Severely Broken |
