"""Video helper: OpenCV's pip wheel has no H.264 encoder, so we write mp4v then transcode with the static
ffmpeg bundled in imageio-ffmpeg (libx264), giving files that play in browsers and default players."""
import os
import subprocess


def to_h264(path: str, crf: int = 23) -> str:
    import imageio_ffmpeg
    tmp = path[:-4] + ".h264.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, path)
    return path
