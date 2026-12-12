
from pathlib import Path
import subprocess
import imageio_ffmpeg

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

for video in OUTPUT_DIR.glob("*/tracked.mp4"):

    destination = video.parent / "tracked_web.mp4"

    print(f"Converting {video.parent.name}...")

    subprocess.run([
        ffmpeg,
        "-y",
        "-i", str(video),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(destination)
    ], check=True)

    print(f"Saved: {destination}")

print("All videos converted successfully!")
