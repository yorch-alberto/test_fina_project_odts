
from pathlib import Path
import subprocess

import imageio_ffmpeg


def convert_to_web_video(
    source_path,
    destination_path
):

    source_path = Path(source_path)
    destination_path = Path(destination_path)

    if not source_path.is_file():

        raise FileNotFoundError(
            f"Video not found: {source_path}"
        )

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(source_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-movflags", "+faststart",
        str(destination_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Video conversion failed:\n"
            f"{result.stderr}"
        )

    return destination_path
