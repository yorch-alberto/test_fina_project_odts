
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO


# Configuration
VIDEO_DIR = Path("data/videos")
OUTPUT_DIR = Path("output")

MODEL_PATH = "yolo11n.pt"
TARGET_CLASSES = [0, 39, 41]

CONFIDENCE = 0.25
IMAGE_SIZE = 640


def process_video(video_path):

    print(f"\nProcessing: {video_path.name}")

    # New model instance resets tracking for each video
    model = YOLO(MODEL_PATH)

    video_output = OUTPUT_DIR / video_path.stem
    video_output.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = video_output / "tracked.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    tracking_data = []
    frame_number = 0

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            # Detect and track people and objects
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=TARGET_CLASSES,
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                verbose=False
            )[0]

            timestamp = frame_number / fps

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()

                for box, track_id, class_id, score in zip(
                    boxes, ids, classes, scores
                ):

                    x1, y1, x2, y2 = box

                    tracking_data.append({
                        "frame": frame_number,
                        "timestamp": round(timestamp, 3),
                        "track_id": track_id,
                        "class_id": class_id,
                        "class_name": model.names[class_id],
                        "confidence": round(score, 4),
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "center_x": float((x1 + x2) / 2),
                        "center_y": float((y1 + y2) / 2)
                    })

            # Draw bounding boxes and tracking IDs
            annotated_frame = result.plot()

            writer.write(annotated_frame)

            frame_number += 1

            if frame_number % 100 == 0:
                print(f"Processed {frame_number} frames")

    finally:
        cap.release()
        writer.release()

    # Export tracking information
    columns = [
        "frame", "timestamp", "track_id",
        "class_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2",
        "center_x", "center_y"
    ]

    df = pd.DataFrame(tracking_data, columns=columns)

    df.to_csv(
        video_output / "tracking_data.csv",
        index=False
    )

    print(f"Frames processed: {frame_number}")
    print(f"Tracking records: {len(df)}")
    print(f"Results saved to: {video_output}")

    return df


def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    videos = sorted(VIDEO_DIR.glob("*.mp4"))

    if not videos:
        print("No videos found in data/videos/")
        return

    print(f"Found {len(videos)} videos")

    for video in videos:
        process_video(video)

    print("\nAll videos processed successfully!")


if __name__ == "__main__":
    main()
