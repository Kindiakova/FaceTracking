# Face Detection & Tracking — YOLO + DeepSORT

Цей репозиторій містить систему для детекції та трекінгу облич у реальному часі, створену на основі:

- **YOLOv8 / YOLOv11** (Ultralytics)
- **DeepSORT Realtime**
- **OpenCV**
- **Threading** для підвищення FPS

Проєкт включає:
- `faces.py` — основний код реального часу  
- `trainings.ipynb` — ноутбук з тренування моделей  
- `runs/detect/...` — директорії з натренованими YOLO моделями  
- `.gitignore`

## Структура репозиторію

```
.
├── faces.py
├── trainings.ipynb
├── requirements.txt
├── runs/
│   └── detect/
│       ├── wider_face_yolov11n/
│       └── wider_face_yolov8n/
└── .gitignore
```

## 🔧 Встановлення

### 1️. Клонування репозиторію
```
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

### 2️. Створення віртуального середовища
```
python -m venv venv
source venv/bin/activate        # Linux / MacOS
venv\Scripts\activate         # Windows
```

### 3️. Встановлення залежностей
```
pip install -r requirements.txt
```

## 4. Запуск детекції та трекінгу
```
python faces.py
```

##  Тренування YOLO моделей
Файл `trainings.ipynb` містить підготовку датасету, тренування YOLOv8n / YOLOv11n та експорт моделей.

## requirements.txt
```
ultralytics>=8.2.0
torch>=2.1.0
opencv-python>=4.8.0
numpy>=1.23.0
deep-sort-realtime>=1.4.0
filterpy
lap
scikit-learn
protobuf
```
