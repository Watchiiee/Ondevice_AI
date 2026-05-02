import cv2
import numpy as np

# 1. 영상 불러오기 (아까 쓰던 파일명)
video_path = "20260502-11h42m40s_N_muted.mp4"
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 속도를 위해 크기 줄이기
    frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    height, width = frame.shape[:2]

    # 2. 이미지를 흑백으로 변환 (연산량 감소)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 3. 노이즈 제거 (블러 처리)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. 외곽선(Edge) 추출 (색상 차이가 심한 선을 찾음)
    edges = cv2.Canny(blur, 50, 150)

    # 5. 🔥 핵심: ROI (관심 영역) 설정 - 화면 하단 사다리꼴
    mask = np.zeros_like(edges)
    # 사다리꼴 좌표 (내 블랙박스 화각에 맞춰 나중에 숫자를 조금씩 조절해야 함)
    polygon = np.array(
        [
            [
                (int(width * 0.05), int(height * 0.85)),  # 좌측 하단 (조금 더 넓게)
                (int(width * 0.42), int(height * 0.62)),  # 좌측 중앙 (왼쪽으로 이동)
                (int(width * 0.52), int(height * 0.62)),  # 우측 중앙 (왼쪽으로 이동)
                (int(width * 0.95), int(height * 0.85)),  # 우측 하단 (조금 더 넓게)
            ]
        ],
        np.int32,
    )

    cv2.fillPoly(mask, polygon, 255)

    # 외곽선 이미지에 사다리꼴 마스크를 씌워서 도로 부분만 남김
    cropped_edges = cv2.bitwise_and(edges, mask)

    # 6. 허프 변환으로 직선 찾기
    lines = cv2.HoughLinesP(
        cropped_edges, 1, np.pi / 180, threshold=40, minLineLength=50, maxLineGap=150
    )

    # 7. 찾은 직선을 원본 화면에 빨간색으로 그리기
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

    # 확인용: ROI 사다리꼴 영역을 초록색 선으로 그려보기
    cv2.polylines(frame, polygon, True, (0, 255, 0), 2)

    # 화면에 띄우기 (원본에 선 그은 것과, 컴퓨터가 보는 흑백 엣지 화면 두 개를 띄움)
    cv2.imshow("Lane Detection", frame)
    cv2.imshow("Cropped Edges", cropped_edges)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
