import cv2
import numpy as np
from ultralytics import YOLO

# 1. YOLO 모델 초기화
model = YOLO("yolov8n.pt")  # 또는 yolov8s.pt
video_path = "20260502-11h42m40s_N_muted.mp4"  # 실제 파일명으로 변경
cap = cv2.VideoCapture(video_path)

frame_count = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1
    if frame_count % 3 != 0:  # 3프레임당 1번 연산 (속도 확보)
        continue

    frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    height, width = frame.shape[:2]

    # ==========================================
    # [STEP 1] YOLO로 차량 먼저 찾고 박스 그리기
    # ==========================================
    results = model.track(
        frame,
        persist=True,
        conf=0.25,
        classes=[2, 5, 7],
        imgsz=960,
        tracker="botsort.yaml",
    )

    # YOLO가 자동차 박스와 ID를 그려놓은 '도화지'를 가져옵니다.
    annotated_frame = results[0].plot()

    # ==========================================
    # [STEP 2] OpenCV로 차선 찾기
    # ==========================================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    # 확정하신 완벽한 ROI 좌표!
    polygon = np.array(
        [
            [
                (int(width * 0.05), int(height * 0.85)),
                (int(width * 0.42), int(height * 0.62)),
                (int(width * 0.52), int(height * 0.62)),
                (int(width * 0.95), int(height * 0.85)),
            ]
        ],
        np.int32,
    )
    cv2.fillPoly(mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        cropped_edges, 1, np.pi / 180, threshold=40, minLineLength=50, maxLineGap=150
    )

    # ==========================================
    # [STEP 3] 두 세계 합치기 (도화지 위에 차선 덧그리기)
    # ==========================================
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # 원본 frame이 아닌, 박스가 그려진 'annotated_frame' 위에 빨간 차선을 긋습니다!
            cv2.line(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

    # (선택) 초록색 가이드라인도 덧그려줍니다.
    cv2.polylines(annotated_frame, polygon, True, (0, 255, 0), 2)

    # 최종 결과물 화면에 띄우기
    cv2.imshow("Hybrid Tracker (YOLO + OpenCV)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
