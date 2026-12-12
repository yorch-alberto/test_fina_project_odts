
from pathlib import Path
import json
import csv
import time

import cv2
import numpy as np
from ultralytics import YOLO

from association import estimate_holder
from transfer_detector import TransferDetector


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_DIR = BASE_DIR / "data" / "videos"
OUTPUT_DIR = BASE_DIR / "output"

DETECTION_MODEL = "yolo11m.pt"
POSE_MODEL = "yolo11n-pose.pt"

TRACKER = str(BASE_DIR / "custom_bytetrack.yaml")

TARGET_CLASSES = [
    0,       # person
    39,      # bottle
    73,      # book
]

DETECTION_CONFIDENCE = 0.4
DETECTION_IMAGE_SIZE = 1080

POSE_CONFIDENCE = 0.25
WRIST_CONFIDENCE = 0.35

MAX_DISTANCE = 0.35
AMBIGUITY_MARGIN = 0.025

CONFIRMATION_SECONDS = 0.05
MAX_GAP_SECONDS = 4.0


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def draw_label(
    frame,
    text,
    position,
    color=(255, 255, 255)
):

    height, width = frame.shape[:2]

    scale = max(0.6, width / 1400)
    thickness = max(2, int(scale * 2))

    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), baseline = cv2.getTextSize(
        text,
        font,
        scale,
        thickness
    )

    x, y = position

    x = max(0, min(x, width - tw - 12))
    y = max(th + 8, min(y, height - baseline - 8))

    cv2.rectangle(
        frame,
        (x, y - th - 8),
        (x + tw + 10, y + baseline + 4),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        text,
        (x + 5, y),
        font,
        scale,
        color,
        thickness
    )


def export_csv(path, rows, columns):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# EXTRACT TRACKED OBJECTS
# ==========================================

def extract_tracks(result, model):

    people = {}
    objects = {}

    if (
        result.boxes is None
        or result.boxes.id is None
    ):
        return people, objects

    boxes = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.int().cpu().tolist()
    classes = result.boxes.cls.int().cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()

    for box, track_id, class_id, score in zip(
        boxes, ids, classes, scores
    ):

        if class_id == 0:

            people[track_id] = {
                "bbox": box,
                "wrists": []
            }

        else:

            objects[track_id] = {
                "bbox": box,
                "class": class_id,
                "class_name": model.names[class_id],
                "confidence": score
            }

    return people, objects


# ==========================================
# MATCH WRISTS TO TRACKED PEOPLE
# ==========================================

def match_poses(people, pose, annotated):

    if (
        pose.keypoints is None
        or pose.boxes is None
    ):
        return

    pose_boxes = pose.boxes.xyxy.cpu().numpy()
    keypoints = pose.keypoints.xy.cpu().numpy()

    if pose.keypoints.conf is not None:
        scores = pose.keypoints.conf.cpu().numpy()
    else:
        scores = np.ones(keypoints.shape[:2])

    matches = []

    for person_id, person in people.items():

        for i, pose_box in enumerate(pose_boxes):

            iou = calculate_iou(
                person["bbox"],
                pose_box
            )

            if iou > 0.3:
                matches.append((iou, person_id, i))

    used_people = set()
    used_poses = set()

    for iou, person_id, pose_index in sorted(
        matches,
        reverse=True
    ):

        if (
            person_id in used_people
            or pose_index in used_poses
        ):
            continue

        used_people.add(person_id)
        used_poses.add(pose_index)

        for wrist_index in [9, 10]:

            if (
                scores[pose_index][wrist_index]
                < WRIST_CONFIDENCE
            ):
                continue

            wrist = keypoints[pose_index][wrist_index]

            if wrist[0] <= 0 or wrist[1] <= 0:
                continue

            people[person_id]["wrists"].append(
                wrist.tolist()
            )

            x, y = map(int, wrist)

            radius = max(
                5,
                annotated.shape[1] // 200
            )

            cv2.circle(
                annotated,
                (x, y),
                radius,
                (0, 255, 255),
                -1
            )

            draw_label(
                annotated,
                f"P{person_id} wrist",
                (x + 10, y),
                (0, 255, 255)
            )


# ==========================================
# PROCESS ONE VIDEO
# ==========================================

def process_video(
    video_path,
    pose_model,
    output_dir=None,
    model_name=None,
    confidence=None,
    target_classes=None,
    progress_callback=None
):

    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print(f"PROCESSING: {video_path.name}")
    print("=" * 60)

    video_output = (
    Path(output_dir)
    if output_dir is not None
    else OUTPUT_DIR / video_path.stem
    )
    video_output.mkdir(parents=True, exist_ok=True)

    # Reset tracking IDs for each video
    detection_model = YOLO(
    model_name or DETECTION_MODEL)

    transfer_detector = TransferDetector(
        confirmation_seconds=CONFIRMATION_SECONDS,
        max_gap_seconds=MAX_GAP_SECONDS
    )

    trajectories = []

    detected_people = set()
    detected_objects = set()
    detected_classes = set()

    frames_with_objects = 0

    last_transfer_message = ""
    last_transfer_time = -100.0

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    writer = cv2.VideoWriter(
        str(video_output / "tracked.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    frame_number = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_number / fps

            # 1. Object detection and tracking
            tracking = detection_model.track(
                frame,
                persist=True,
                tracker=TRACKER,
                classes=(
                    target_classes
                    if target_classes is not None
                    else TARGET_CLASSES
                ),
                conf=(
                    confidence
                    if confidence is not None
                    else DETECTION_CONFIDENCE
                ),
                imgsz=DETECTION_IMAGE_SIZE,
                verbose=False
            )[0]

            # 2. Human pose estimation
            pose = pose_model.predict(
                frame,
                conf=POSE_CONFIDENCE,
                verbose=False
            )[0]

            annotated = tracking.plot()

            # 3. Extract tracked entities
            people, objects = extract_tracks(
                tracking,
                detection_model
            )

            # 4. Match wrists to person IDs
            match_poses(
                people,
                pose,
                annotated
            )

            detected_people.update(people.keys())
            detected_objects.update(objects.keys())

            if objects:
                frames_with_objects += 1

            # 5. Handle missing objects
            for object_id in list(
                transfer_detector.last_seen
            ):

                if object_id not in objects:

                    transfer_detector.update(
                        object_id,
                        None,
                        "unknown",
                        timestamp
                    )

            # 6. Process every tracked object
            for object_id, obj in objects.items():

                class_name = obj["class_name"]

                detected_classes.add(class_name)

                holder_id, status = estimate_holder(
                    obj["bbox"],
                    people,
                    max_distance=MAX_DISTANCE,
                    ambiguity_margin=AMBIGUITY_MARGIN
                )

                # Avoid unreliable release events
                if status == "unheld" and any(
                    not p["wrists"]
                    for p in people.values()
                ):
                    status = "unknown"
                    holder_id = None

                # 7. Detect transfer events
                event = transfer_detector.update(
                    object_id,
                    holder_id,
                    status,
                    timestamp
                )

                if event:

                    event["object_class"] = class_name
                    event["video"] = video_path.name

                    print(f"EVENT: {event}")

                    if event["event_type"] == "transfer":

                        last_transfer_message = (
                            f"TRANSFER: {class_name} "
                            f"#{object_id} | "
                            f"P{event['from_person']} -> "
                            f"P{event['to_person']}"
                        )

                        last_transfer_time = timestamp

                        print(last_transfer_message)

                confirmed_holder = (
                    transfer_detector.holders.get(
                        object_id
                    )
                )

                # 8. Record object movement
                x1, y1, x2, y2 = map(
                    float,
                    obj["bbox"]
                )

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                trajectories.append({
                    "video": video_path.name,
                    "frame": frame_number,
                    "timestamp": round(timestamp, 3),
                    "object_id": object_id,
                    "object_class": class_name,
                    "confidence": round(
                        obj["confidence"], 4
                    ),
                    "center_x": round(cx, 2),
                    "center_y": round(cy, 2),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "estimated_holder": holder_id,
                    "confirmed_holder": confirmed_holder,
                    "association_status": status
                })

                # 9. Draw possession information
                if confirmed_holder is not None:

                    label = (
                        f"{class_name} #{object_id} | "
                        f"Last holder: P{confirmed_holder}"
                    )

                    color = (0, 255, 0)

                else:

                    label = (
                        f"{class_name} #{object_id} | "
                        "Holder: unknown"
                    )

                    color = (0, 165, 255)

                draw_label(
                    annotated,
                    label,
                    (int(x1), int(y1) - 55),
                    color
                )

                draw_label(
                    annotated,
                    f"State: {status}",
                    (int(x1), int(y2) + 40),
                    (0, 255, 255)
                )

                # 10. Draw wrist-object connection
                if (
                    holder_id is not None
                    and holder_id in people
                ):

                    wrists = people[holder_id]["wrists"]

                    if wrists:

                        nearest = min(
                            wrists,
                            key=lambda w: (
                                (w[0] - cx) ** 2
                                + (w[1] - cy) ** 2
                            )
                        )

                        cv2.line(
                            annotated,
                            tuple(map(int, nearest)),
                            (int(cx), int(cy)),
                            (0, 255, 0),
                            3
                        )

            # 11. System information
            transfer_count = sum(
                e["event_type"] == "transfer"
                for e in transfer_detector.events
            )

            spacing = max(40, width // 35)

            draw_label(
                annotated,
                f"Time: {timestamp:.2f}s",
                (20, spacing)
            )

            draw_label(
                annotated,
                f"People: {len(people)} | "
                f"Objects: {len(objects)}",
                (20, spacing * 2)
            )

            draw_label(
                annotated,
                f"Transfers: {transfer_count}",
                (20, spacing * 3),
                (0, 255, 0)
            )

            if (
                last_transfer_message
                and timestamp - last_transfer_time < 2
            ):

                draw_label(
                    annotated,
                    last_transfer_message,
                    (20, height - 40),
                    (0, 255, 0)
                )

            writer.write(annotated)

            frame_number += 1

            if progress_callback is not None:

                progress_callback(
                    frame_number,
                    total_frames
                )

            if frame_number % 50 == 0:

                print(
                    f"Processed {frame_number}/"
                    f"{total_frames} frames"
                )

    finally:

        cap.release()
        writer.release()

    # ======================================
    # EXPORT EVENTS
    # ======================================

    events = transfer_detector.events

    with open(
        video_output / "transfers.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(events, file, indent=4)

    # ======================================
    # EXPORT TRAJECTORIES
    # ======================================

    trajectory_columns = [
        "video",
        "frame",
        "timestamp",
        "object_id",
        "object_class",
        "confidence",
        "center_x",
        "center_y",
        "x1",
        "y1",
        "x2",
        "y2",
        "estimated_holder",
        "confirmed_holder",
        "association_status"
    ]

    export_csv(
        video_output / "trajectories.csv",
        trajectories,
        trajectory_columns
    )

    # ======================================
    # EXPORT OBJECT HISTORY
    # ======================================

    history = {}

    for row in trajectories:

        object_id = str(row["object_id"])

        if object_id not in history:

            history[object_id] = {
                "object_id": row["object_id"],
                "object_class": row["object_class"],
                "first_seen": row["timestamp"],
                "last_seen": row["timestamp"],
                "holder_history": [],
                "events": []
            }

        history[object_id]["last_seen"] = (
            row["timestamp"]
        )

    for event in events:

        object_id = str(event["object_id"])

        if object_id not in history:
            continue

        history[object_id]["events"].append(event)

        if event["to_person"] is not None:

            history[object_id]["holder_history"].append({
                "person_id": event["to_person"],
                "timestamp": event["timestamp"],
                "event_type": event["event_type"]
            })

    with open(
        video_output / "object_history.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(history, file, indent=4)

    # ======================================
    # EXPERIMENT SUMMARY
    # ======================================

    elapsed = time.perf_counter() - start_time

    summary = {
        "video": video_path.name,
        "frames": frame_number,
        "duration_seconds": round(
            frame_number / fps, 2
        ),
        "person_tracks": len(detected_people),
        "object_tracks": len(detected_objects),
        "object_classes": ", ".join(
            sorted(detected_classes)
        ),
        "acquisitions": sum(
            e["event_type"] == "acquisition"
            for e in events
        ),
        "transfers": sum(
            e["event_type"] == "transfer"
            for e in events
        ),
        "releases": sum(
            e["event_type"] == "release"
            for e in events
        ),
        "object_frame_coverage_pct": round(
            100 * frames_with_objects /
            max(frame_number, 1),
            2
        ),
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(
            frame_number / max(elapsed, 0.001),
            2
        )
    }

    print("\nVIDEO COMPLETED")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"Saved to: {video_output}")

    return summary


# ==========================================
# PROCESS ALL VIDEOS
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    supported_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    }

    videos = sorted(
        path for path in VIDEO_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in supported_extensions
    )

    if not videos:
        print("No videos found.")
        return

    print(f"Found {len(videos)} videos")

    print("Loading pose model...")

    pose_model = YOLO(POSE_MODEL)

    summaries = []

    for index, video in enumerate(videos, start=1):

        print(f"\nVideo {index}/{len(videos)}")

        try:

            summary = process_video(
                video,
                pose_model
            )

            summaries.append(summary)

        except Exception as error:

            print(
                f"ERROR processing {video.name}: "
                f"{error}"
            )

    if summaries:

        export_csv(
            OUTPUT_DIR / "summary.csv",
            summaries,
            list(summaries[0].keys())
        )

    print("\n" + "=" * 60)
    print("BATCH PROCESSING FINISHED")
    print("=" * 60)

    print(
        f"Successfully processed: "
        f"{len(summaries)}/{len(videos)}"
    )

    print(
        "Total detected transfers:",
        sum(s["transfers"] for s in summaries)
    )

    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
