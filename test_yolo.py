import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # 혹은 yolov8s.pt

video_path = "20260502-11h42m40s_N_muted.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("🚨 영상 파일을 찾을 수 없습니다.")
    exit()

frame_count = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1
    if frame_count % 3 != 0:  # 프레임 건너뛰기로 속도 확보
        continue

    frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

    # 👇 여기가 핵심 변경 포인트!
    results = model.track(
        frame,
        persist=True,
        conf=0.25,
        classes=[2, 5, 7],
        imgsz=960,
        tracker="botsort.yaml",
    )

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Tracking Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
