
from pathlib import Path
from uuid import uuid4
import json

from ultralytics import YOLO

from database import init_db, get_connection
from process_all import process_video
from import_results import import_analysis
from video_utils import convert_to_web_video


BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
OUTPUT_DIR = BASE_DIR / "output"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}


def analyze_uploaded_video(
    uploaded_file,
    model_name="yolo11m.pt",
    confidence=0.15,
    target_classes=None,
    progress_callback=None,
    status_callback=None
):

    def update_status(message):

        if status_callback is not None:
            status_callback(message)

    # =====================================
    # 1. Create unique analysis directory
    # =====================================

    session_id = uuid4().hex

    original_name = Path(
        uploaded_file.name
    ).name

    extension = Path(
        original_name
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise ValueError(
            "Unsupported video format."
        )

    upload_folder = UPLOAD_DIR / session_id

    result_folder = OUTPUT_DIR / session_id

    upload_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    result_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    original_path = upload_folder / original_name

    # =====================================
    # 2. Save uploaded video
    # =====================================

    update_status("Saving uploaded video...")

    original_path.write_bytes(
        uploaded_file.getbuffer()
    )

    # =====================================
    # 3. Load pose model
    # =====================================

    update_status("Loading computer vision models...")

    pose_model = YOLO("yolo11n-pose.pt")

    # =====================================
    # 4. Run computer vision pipeline
    # =====================================

    update_status(
        "Detecting people, objects and transfers..."
    )

    summary = process_video(
        video_path=original_path,
        pose_model=pose_model,
        output_dir=result_folder,
        model_name=model_name,
        confidence=confidence,
        target_classes=target_classes,
        progress_callback=progress_callback
    )

    if summary["frames"] <= 0:

        raise RuntimeError(
            "No video frames could be processed."
        )

    # =====================================
    # 5. Convert processed video
    # =====================================

    update_status(
        "Preparing annotated video for playback..."
    )

    processed_path = convert_to_web_video(
        result_folder / "tracked.mp4",
        result_folder / "tracked_web.mp4"
    )

    # =====================================
    # 6. Convert original video
    # =====================================

    update_status(
        "Preparing original video for playback..."
    )

    original_web_path = convert_to_web_video(
        original_path,
        upload_folder / "original_web.mp4"
    )

    # =====================================
    # 7. Save configuration and summary
    # =====================================

    metadata = {
        "session_id": session_id,
        "video_name": original_name,
        "model": model_name,
        "confidence": confidence,
        "target_classes": target_classes,
        "summary": summary
    }

    with open(
        result_folder / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # =====================================
    # 8. Save analysis to SQLite
    # =====================================

    update_status(
        "Saving analysis results to database..."
    )

    init_db()

    conn = get_connection()

    try:

        with conn:

            analysis_id = import_analysis(
                conn,
                summary,
                result_dir=result_folder,
                original_path=original_web_path
            )

    finally:

        conn.close()

    # =====================================
    # 9. Return analysis information
    # =====================================

    update_status("Analysis completed successfully!")

    return {
        "analysis_id": analysis_id,
        "session_id": session_id,
        "video_name": original_name,
        "original_path": str(original_web_path),
        "processed_path": str(processed_path),
        "result_path": str(result_folder),
        "summary": summary
    }
