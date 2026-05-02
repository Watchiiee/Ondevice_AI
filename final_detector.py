import cv2
import numpy as np
from ultralytics import YOLO

# 1. 모델 및 영상 설정
model = YOLO("yolov8n.pt")
video_path = "20260502-11h42m40s_N_muted.mp4"
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    height, width = frame.shape[:2]

    # [STEP 1] YOLO Tracking (BoT-SORT 적용)
    results = model.track(
        frame,
        persist=True,
        conf=0.25,
        classes=[2, 5, 7],
        imgsz=960,
        tracker="botsort.yaml",
    )

    # [STEP 2] 차선 인식 및 데이터화
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

    mask = np.zeros_like(edges)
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

    # 차선 좌표 저장 (판정용)
    left_lanes = []
    right_lanes = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # 기울기를 구해서 왼쪽/오른쪽 차선 분류
            slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
            if slope < 0:
                left_lanes.append(line[0])  # 왼쪽 (기울기 음수)
            else:
                right_lanes.append(line[0])  # 오른쪽 (기울기 양수)

    # [STEP 3] 위반 판정 및 그리기
    annotated_frame = frame.copy()

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            # 🔥 핵심: 바퀴 위치 (하단 중앙 점)
            cx, cy = int((x1 + x2) / 2), int(y2)

            is_violation = False

            # 간단한 판정 로직: ROI 영역의 중앙선을 기준으로 좌/우 침범 확인
            # (더 정확하려면 위에서 구한 left_lanes의 직선 방정식과 cx를 비교합니다)
            center_x = width / 2
            if (
                cx < center_x - 50
            ):  # 왼쪽 영역에 있는 차가 왼쪽 실선 근처로 가면 (임시 로직)
                # 실제로는 여기서 '선과의 거리'를 계산합니다.
                pass

            # 시각화: 일단 모든 차에 ID를 표시하고, 차선도 그립니다.
            cv2.rectangle(
                annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2
            )
            cv2.putText(
                annotated_frame,
                f"ID:{track_id}",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
            cv2.circle(annotated_frame, (cx, cy), 5, (255, 0, 0), -1)  # 바퀴 위치 표시

    # 차선 그리기
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    cv2.imshow("Violation Detector", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
