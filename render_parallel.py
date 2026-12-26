import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

BASE_DIR = "/home/antigravity/roblox_movie"
AUDIO_PATH = os.path.join(BASE_DIR, "audio", "master_audio.wav")
MANIFEST_PATH = os.path.join(BASE_DIR, "manifest.json")
OUT_VIDEO = os.path.join(BASE_DIR, "output", "the_weakest_player_became_god.mp4")
SEG_DIR = os.path.join(BASE_DIR, "output", "segs")
os.makedirs(SEG_DIR, exist_ok=True)


def render_segment(args):
    seg_idx, f_start, f_end, shots, fps, w, h = args
    import render_video as rv
    seg_path = os.path.join(SEG_DIR, f"seg_{seg_idx}.mp4")
    log_path = f"/tmp/ff_seg_{seg_idx}.log"
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        seg_path,
    ]
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=lf)
        shot_idx = 0
        t0 = time.time()
        count = f_end - f_start
        for k, fi in enumerate(range(f_start, f_end)):
            gt = fi / fps
            while shot_idx < len(shots) - 1 and gt >= shots[shot_idx]["end"]:
                shot_idx += 1
            shot = shots[shot_idx]
            lt = max(0.0, gt - shot["start"])
            img = rv.render_frame(shot, lt, gt)
            proc.stdin.write(img.tobytes())
            if (k + 1) % 300 == 0 or (k + 1) == count:
                fps_r = (k + 1) / max(0.01, time.time() - t0)
                print(f"  [seg {seg_idx}] {k+1}/{count} ({fps_r:.1f} fps)", flush=True)
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        with open(log_path, "r", errors="ignore") as f:
            raise RuntimeError(f"seg {seg_idx} failed:\n" + f.read()[-1500:])
    return seg_path


def main():
    t0 = time.time()
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
    shots = manifest["shots"]
    total_dur = manifest["total_duration"]
    fps, w, h = 24, 1280, 720
    total_frames = int(round(total_dur * fps))
    n_workers = 4
    chunk = (total_frames + n_workers - 1) // n_workers
    tasks = []
    for i in range(n_workers):
        fs = i * chunk
        fe = min(total_frames, (i + 1) * chunk)
        if fs < fe:
            tasks.append((i, fs, fe, shots, fps, w, h))

    print(f"Parallel rendering {total_frames} frames across {len(tasks)} cores...", flush=True)
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        seg_paths = list(ex.map(render_segment, tasks))

    concat_txt = os.path.join(SEG_DIR, "concat.txt")
    with open(concat_txt, "w") as f:
        for p in seg_paths:
            f.write(f"file '{p}'\n")

    print("Muxing final H.264 + stereo AAC MP4...", flush=True)
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-i", AUDIO_PATH,
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        OUT_VIDEO,
    ], check=True, stdout=subprocess.DEVNULL, stderr=open("/tmp/ff_mux.log", "wb"))

    # Clean up temp segments
    for p in seg_paths:
        os.remove(p)
    os.remove(concat_txt)
    os.rmdir(SEG_DIR)

    sz_mb = os.path.getsize(OUT_VIDEO) / (1024 * 1024)
    print(f"DONE! {OUT_VIDEO} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
