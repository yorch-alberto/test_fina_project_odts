
from pathlib import Path
import json
import csv

import cv2
import numpy as np
from ultralytics import YOLO

from association import estimate_holder
from transfer_detector import TransferDetector


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "data" / "videos" / "video1.mp4"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "pose_tracking.mp4"
EVENTS_PATH = OUTPUT_DIR / "transfers.json"
TRAJECTORY_PATH = OUTPUT_DIR / "trajectories.csv"

TARGET_CLASSES = [0, 39, 41]

DETECTION_CONFIDENCE = 0.10
DETECTION_IMAGE_SIZE = 1280

POSE_CONFIDENCE = 0.25
WRIST_CONFIDENCE = 0.5

MAX_DISTANCE = 0.15
AMBIGUITY_MARGIN = 0.025

CONFIRMATION_SECONDS = 0.25
MAX_GAP_SECONDS = 0.8


# ==========================================
# INITIALIZE MODELS
# ==========================================

print("Loading YOLO models...")

detection_model = YOLO("yolo11n.pt")
pose_model = YOLO("yolo11n-pose.pt")

transfer_detector = TransferDetector(
    confirmation_seconds=CONFIRMATION_SECONDS,
    max_gap_seconds=MAX_GAP_SECONDS
)

trajectory_data = []

last_transfer_message = ""
last_transfer_time = -100.0


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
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
    color=(0, 255, 0),
    font_scale=0.8
):
    x, y = position

    height, width = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2

    (text_width, text_height), baseline = (
        cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )
    )

    x = max(0, min(x, width - text_width - 12))
    y = max(text_height + 8, y)
    y = min(y, height - baseline - 6)

    cv2.rectangle(
        frame,
        (x, y - text_height - 8),
        (x + text_width + 10, y + baseline + 4),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        text,
        (x + 5, y),
        font,
        font_scale,
        color,
        thickness
    )


# ==========================================
# OPEN VIDEO
# ==========================================

print(f"Opening video: {VIDEO_PATH}")

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open input video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if not np.isfinite(fps) or fps <= 0:
    fps = 30.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

print(f"Resolution: {width} x {height}")
print(f"FPS: {fps:.2f}")
print(f"Total frames: {total_frames}")

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video")

frame_number = 0

print("\nStarting video analysis...\n")


# ==========================================
# MAIN PROCESSING LOOP
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        timestamp = frame_number / fps

        # ----------------------------------
        # 1. OBJECT DETECTION AND TRACKING
        # ----------------------------------

        tracking = detection_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=TARGET_CLASSES,
            conf=DETECTION_CONFIDENCE,
            imgsz=DETECTION_IMAGE_SIZE,
            verbose=False
        )[0]

        # ----------------------------------
        # 2. HUMAN POSE ESTIMATION
        # ----------------------------------

        pose = pose_model.predict(
            frame,
            conf=POSE_CONFIDENCE,
            verbose=False
        )[0]

        annotated = tracking.plot()

        people = {}
        objects = {}

        # ----------------------------------
        # 3. EXTRACT TRACKED PEOPLE AND OBJECTS
        # ----------------------------------

        if (
            tracking.boxes is not None
            and tracking.boxes.id is not None
        ):

            boxes = tracking.boxes.xyxy.cpu().numpy()
            ids = tracking.boxes.id.int().cpu().tolist()
            classes = tracking.boxes.cls.int().cpu().tolist()

            for box, track_id, class_id in zip(
                boxes, ids, classes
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
                        "class_name": detection_model.names[
                            class_id
                        ]
                    }

        # ----------------------------------
        # 4. MATCH POSES TO TRACKED PEOPLE
        # ----------------------------------

        if (
            pose.keypoints is not None
            and pose.boxes is not None
        ):

            pose_boxes = pose.boxes.xyxy.cpu().numpy()

            keypoints = (
                pose.keypoints.xy.cpu().numpy()
            )

            if pose.keypoints.conf is not None:

                scores = (
                    pose.keypoints.conf.cpu().numpy()
                )

            else:

                scores = np.ones(
                    keypoints.shape[:2]
                )

            matches = []

            for person_id, person in people.items():

                for i, pose_box in enumerate(pose_boxes):

                    iou = calculate_iou(
                        person["bbox"],
                        pose_box
                    )

                    if iou > 0.3:

                        matches.append(
                            (iou, person_id, i)
                        )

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

                # COCO keypoints:
                # 9 = left wrist
                # 10 = right wrist

                for wrist_index in [9, 10]:

                    if (
                        scores[pose_index][wrist_index]
                        < WRIST_CONFIDENCE
                    ):
                        continue

                    wrist = keypoints[
                        pose_index
                    ][wrist_index]

                    if wrist[0] <= 0 or wrist[1] <= 0:
                        continue

                    people[person_id]["wrists"].append(
                        wrist.tolist()
                    )

                    x, y = map(int, wrist)

                    # Draw visible wrist marker
                    cv2.circle(
                        annotated,
                        (x, y),
                        10,
                        (0, 255, 255),
                        -1
                    )

                    cv2.putText(
                        annotated,
                        f"P{person_id} wrist",
                        (x + 12, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

        # ----------------------------------
        # 5. HANDLE MISSING OBJECTS
        # ----------------------------------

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

        # ----------------------------------
        # 6. PERSON-OBJECT ASSOCIATION
        # ----------------------------------

        for object_id, obj in objects.items():

            holder_id, status = estimate_holder(
                obj["bbox"],
                people,
                max_distance=MAX_DISTANCE,
                ambiguity_margin=AMBIGUITY_MARGIN
            )

            # Avoid declaring release when some
            # tracked people have no visible wrists.
            if status == "unheld" and any(
                not person["wrists"]
                for person in people.values()
            ):
                status = "unknown"
                holder_id = None

            # ----------------------------------
            # 7. TRANSFER DETECTION
            # ----------------------------------

            event = transfer_detector.update(
                object_id,
                holder_id,
                status,
                timestamp
            )

            if event:

                event["object_class"] = obj["class_name"]

                print(
                    f"[{timestamp:.2f}s] EVENT: {event}"
                )

                if event["event_type"] == "transfer":

                    last_transfer_message = (
                        f"TRANSFER: "
                        f"{obj['class_name']} #{object_id} | "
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

            # ----------------------------------
            # 8. OBJECT TRAJECTORY RECORDING
            # ----------------------------------

            x1, y1, x2, y2 = map(
                float,
                obj["bbox"]
            )

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            trajectory_data.append({
                "frame": frame_number,
                "timestamp": round(timestamp, 3),
                "object_id": object_id,
                "object_class": obj["class_name"],
                "center_x": round(center_x, 2),
                "center_y": round(center_y, 2),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "estimated_holder": holder_id,
                "confirmed_holder": confirmed_holder,
                "association_status": status
            })

            # ----------------------------------
            # 9. DISPLAY HOLDER INFORMATION
            # ----------------------------------

            if confirmed_holder is not None:

                holder_label = (
                    f"Last confirmed holder: "
                    f"P{confirmed_holder}"
                )

                holder_color = (0, 255, 0)

            else:

                holder_label = "Holder: Unknown"
                holder_color = (0, 165, 255)

            draw_label(
                annotated,
                holder_label,
                (int(x1), int(y1) - 45),
                holder_color
            )

            # Association state
            if status == "held":
                state_color = (0, 255, 0)

            elif status == "ambiguous":
                state_color = (0, 255, 255)

            elif status == "unheld":
                state_color = (0, 165, 255)

            else:
                state_color = (180, 180, 180)

            draw_label(
                annotated,
                f"State: {status}",
                (int(x1), int(y2) + 30),
                state_color
            )

            # ----------------------------------
            # 10. DRAW WRIST-OBJECT CONNECTION
            # ----------------------------------

            if (
                holder_id is not None
                and holder_id in people
            ):

                wrists = people[holder_id]["wrists"]

                if wrists:

                    nearest_wrist = min(
                        wrists,
                        key=lambda wrist: (
                            (wrist[0] - center_x) ** 2
                            + (wrist[1] - center_y) ** 2
                        )
                    )

                    wrist_point = tuple(
                        map(int, nearest_wrist)
                    )

                    object_point = (
                        int(center_x),
                        int(center_y)
                    )

                    cv2.line(
                        annotated,
                        wrist_point,
                        object_point,
                        (0, 255, 0),
                        3
                    )

        # ----------------------------------
        # 11. DISPLAY SYSTEM INFORMATION
        # ----------------------------------

        draw_label(
            annotated,
            f"Time: {timestamp:.2f}s",
            (20, 40),
            (255, 255, 255)
        )

        draw_label(
            annotated,
            f"People: {len(people)} | "
            f"Objects: {len(objects)}",
            (20, 80),
            (255, 255, 255)
        )

        transfer_count = sum(
            event["event_type"] == "transfer"
            for event in transfer_detector.events
        )

        draw_label(
            annotated,
            f"Transfers: {transfer_count}",
            (20, 120),
            (0, 255, 0)
        )

        # Show transfer notification for 2 seconds
        if (
            last_transfer_message
            and timestamp - last_transfer_time < 2.0
        ):

            draw_label(
                annotated,
                last_transfer_message,
                (20, height - 40),
                (0, 255, 0),
                font_scale=1.0
            )

        # ----------------------------------
        # 12. SAVE ANNOTATED FRAME
        # ----------------------------------

        writer.write(annotated)

        frame_number += 1

        if frame_number % 50 == 0:

            print(
                f"Processed {frame_number}/"
                f"{total_frames} frames"
            )

finally:

    cap.release()
    writer.release()


# ==========================================
# EXPORT TRANSFER EVENTS
# ==========================================

with open(
    EVENTS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        transfer_detector.events,
        file,
        indent=4
    )


# ==========================================
# EXPORT OBJECT TRAJECTORIES
# ==========================================

fieldnames = [
    "frame",
    "timestamp",
    "object_id",
    "object_class",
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

with open(
    TRAJECTORY_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    csv_writer.writeheader()
    csv_writer.writerows(trajectory_data)


# ==========================================
# FINAL SUMMARY
# ==========================================

events = transfer_detector.events

transfers = [
    event for event in events
    if event["event_type"] == "transfer"
]

acquisitions = [
    event for event in events
    if event["event_type"] == "acquisition"
]

releases = [
    event for event in events
    if event["event_type"] == "release"
]

print("\n" + "=" * 50)
print("VIDEO ANALYSIS COMPLETED")
print("=" * 50)

print(f"Frames processed: {frame_number}")
print(f"Total events: {len(events)}")
print(f"Acquisitions: {len(acquisitions)}")
print(f"Transfers: {len(transfers)}")
print(f"Releases: {len(releases)}")

print("\nDetected transfers:")

if not transfers:

    print("No confirmed transfers detected.")

else:

    for event in transfers:

        print(
            f"Time: {event['timestamp']:.2f}s | "
            f"Object: {event['object_id']} | "
            f"Person {event['from_person']} -> "
            f"Person {event['to_person']}"
        )

print("\nOutput files:")
print(f"Video: {OUTPUT_PATH}")
print(f"Events: {EVENTS_PATH}")
print(f"Trajectories: {TRAJECTORY_PATH}")

print("=" * 50)
