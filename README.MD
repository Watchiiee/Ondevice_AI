# 🚗 RoadWatch: AI Lane Violation Detection System

YOLOv8과 OpenCV를 결합하여 블랙박스 영상 내 차량을 추적하고 실선 위반
여부를 감지하는 지능형 교통 감시 시스템입니다.

본 프로젝트는 PC 환경에서 최적화된 AI 파이프라인을 구축하며, 향후 Jetson
Orin Nano와 같은 Edge Device 배포를 목표로 합니다.

---

## 🛠️ Tech Stack

- **Language**: Python 3.9+
- **AI Model**: Ultralytics YOLOv8 (Nano / Small)
- **Computer Vision**: OpenCV (Hough Transform, Canny Edge Detection)
- **Hardware Target**:
  - Development: PC\
  - Deployment: NVIDIA Jetson Orin Nano

---

## 🚀 Getting Started

### 1. 환경 구축 (Prerequisites)

의존성 라이브러리를 설치합니다.

```bash
pip install ultralytics opencv-python numpy
```

---

### 2. 레포지토리 클론

```bash
git clone https://github.com/Watchiiee/Your-Repo-Name.git
cd Your-Repo-Name
```

---

### 3. 프로젝트 구성

- **test_yolo.py**\
  → YOLOv8 모델을 활용한 차량 객체 탐지 및 추적 테스트

- **test_lane.py**\
  → OpenCV 기반 ROI 설정 및 차선 인식 알고리즘 최적화

- **main_tracker.py**\
  → YOLO와 OpenCV 로직을 결합한 통합 하이브리드 파이프라인

- **final_detector.py**\
  → 차량 바퀴 좌표와 차선 방정식을 비교하는 위반 판정 프로토타입

---

## ⚙️ Key Configuration (Hyperparameters)

현재 영상 소스(터널 블랙박스)에 최적화된 설정값입니다.\
환경에 따라 ROI polygon 좌표를 수정하여 사용하세요.

### 🔹 Detection Confidence

    0.25

### 🔹 Tracking Algorithm

    BoT-SORT

### 🔹 ROI (Region of Interest)

```python
polygon = np.array([[
    (int(width * 0.05), int(height * 0.85)), # 좌측 하단
    (int(width * 0.42), int(height * 0.62)), # 좌측 상단
    (int(width * 0.52), int(height * 0.62)), # 우측 상단
    (int(width * 0.95), int(height * 0.85))  # 우측 하단
]], np.int32)
```

---

## 📈 Detection Results

- **Vehicle Classes Filtering**

      Car(2), Bus(5), Truck(7)

- **Performance Optimization**

      Frame Skip: 3
      imgsz: 960

---

## 📝 License

This project is for educational and research purposes only.
