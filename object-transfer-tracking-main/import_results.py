
from pathlib import Path
import json

import pandas as pd

from database import init_db, get_connection


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
VIDEO_DIR = BASE_DIR / "data" / "videos"


def nullable_int(value):

    if value is None or pd.isna(value):
        return None

    return int(value)


def nullable_float(value):

    if value is None or pd.isna(value):
        return None

    return float(value)


def import_analysis(
    conn,
    summary,
    result_dir=None,
    original_path=None
):

    video_name = str(summary["video"])
    video_stem = Path(video_name).stem

    result_dir = (
    Path(result_dir)
    if result_dir is not None
    else OUTPUT_DIR / video_stem
    )

    trajectory_path = result_dir / "trajectories.csv"
    events_path = result_dir / "transfers.json"

    original_path = (
    Path(original_path)
    if original_path is not None
    else VIDEO_DIR / video_name
    )

    processed_path = result_dir / "tracked_web.mp4"

    if not processed_path.exists():
        processed_path = result_dir / "tracked.mp4"

    if not trajectory_path.exists():
        raise FileNotFoundError(trajectory_path)

    if not events_path.exists():
        raise FileNotFoundError(events_path)

    df = pd.read_csv(trajectory_path)

    with open(events_path, encoding="utf-8") as file:
        events = json.load(file)

    # =====================================
    # 1. Check whether already imported
    # =====================================

    existing = conn.execute("""
        SELECT id
        FROM analyses
        WHERE result_path = ?
    """, (str(result_dir),)).fetchone()

    if existing:

        print(f"Already imported: {video_name}")
        return existing["id"]

    

    # =====================================
    # 2. Insert analysis metadata
    # =====================================

    frames = int(summary["frames"])
    duration = float(summary["duration_seconds"])

    fps = frames / duration if duration > 0 else None

    cursor = conn.execute("""
        INSERT INTO analyses (
            video_name,
            original_path,
            processed_path,
            result_path,
            frames,
            fps,
            duration_seconds,
            processing_seconds,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        video_name,
        str(original_path),
        str(processed_path),
        str(result_dir),
        frames,
        fps,
        duration,
        float(summary["processing_seconds"]),
        "completed"
    ))

    analysis_id = cursor.lastrowid

    # =====================================
    # 3. Collect known person IDs
    # =====================================

    person_ids = set()

    for column in [
        "estimated_holder",
        "confirmed_holder"
    ]:

        if column in df.columns:

            person_ids.update(
                df[column].dropna().astype(int).tolist()
            )

    for event in events:

        for key in ["from_person", "to_person"]:

            person_id = nullable_int(event.get(key))

            if person_id is not None:
                person_ids.add(person_id)

    person_map = {}

    # =====================================
    # 4. Insert known persons
    # =====================================

    for track_id in sorted(person_ids):

        cursor = conn.execute("""
            INSERT INTO persons (
                analysis_id,
                track_id,
                first_seen,
                last_seen
            )
            VALUES (?, ?, ?, ?)
        """, (
            analysis_id,
            track_id,
            None,
            None
        ))

        person_map[track_id] = cursor.lastrowid

    # =====================================
    # 5. Insert objects
    # =====================================

    object_map = {}

    for track_id, group in df.groupby("object_id"):

        track_id = int(track_id)

        class_name = str(
            group["object_class"].mode().iloc[0]
        )

        cursor = conn.execute("""
            INSERT INTO objects (
                analysis_id,
                track_id,
                class_name,
                first_seen,
                last_seen
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            analysis_id,
            track_id,
            class_name,
            float(group["timestamp"].min()),
            float(group["timestamp"].max())
        ))

        object_map[track_id] = cursor.lastrowid

    # =====================================
    # 6. Insert transfer events
    # =====================================

    for event in events:

        track_id = int(event["object_id"])

        if track_id not in object_map:
            raise ValueError(
                f"Unknown object track: {track_id}"
            )

        from_person = nullable_int(
            event.get("from_person")
        )

        to_person = nullable_int(
            event.get("to_person")
        )

        conn.execute("""
            INSERT INTO transfer_events (
                object_id,
                from_person_id,
                to_person_id,
                event_type,
                timestamp,
                confirmed_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            object_map[track_id],
            person_map.get(from_person),
            person_map.get(to_person),
            event["event_type"],
            float(event["timestamp"]),
            nullable_float(event.get("confirmed_at"))
        ))

    # =====================================
    # 7. Insert trajectories
    # =====================================

    trajectory_rows = []

    for row in df.to_dict("records"):

        track_id = int(row["object_id"])

        holder = nullable_int(
            row.get("confirmed_holder")
        )

        trajectory_rows.append((
            object_map[track_id],
            person_map.get(holder),
            int(row["frame"]),
            float(row["timestamp"]),
            nullable_float(row.get("center_x")),
            nullable_float(row.get("center_y")),
            nullable_float(row.get("x1")),
            nullable_float(row.get("y1")),
            nullable_float(row.get("x2")),
            nullable_float(row.get("y2")),
            nullable_float(row.get("confidence")),
            row.get("association_status")
        ))

    conn.executemany("""
        INSERT INTO trajectories (
            object_id,
            holder_person_id,
            frame,
            timestamp,
            center_x,
            center_y,
            x1,
            y1,
            x2,
            y2,
            confidence,
            association_status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, trajectory_rows)

    print(f"\nImported: {video_name}")
    print(f"Analysis ID: {analysis_id}")
    print(f"Known person tracks: {len(person_map)}")
    print(f"Object tracks: {len(object_map)}")
    print(f"Events: {len(events)}")
    print(f"Trajectory observations: {len(trajectory_rows)}")

    return analysis_id

def main():

    init_db()

    summary_path = OUTPUT_DIR / "summary.csv"

    if not summary_path.exists():

        print("summary.csv not found.")
        return

    summaries = pd.read_csv(summary_path)

    conn = get_connection()

    try:

        for summary in summaries.to_dict("records"):

            try:

                with conn:
                    import_analysis(conn, summary)

            except Exception as error:

                print(
                    f"Import failed for "
                    f"{summary['video']}: {error}"
                )

        print("\n" + "=" * 50)
        print("DATABASE SUMMARY")
        print("=" * 50)

        for table in [
            "analyses",
            "persons",
            "objects",
            "transfer_events",
            "trajectories"
        ]:

            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"{table}: {count}")

    finally:

        conn.close()


if __name__ == "__main__":
    main()
