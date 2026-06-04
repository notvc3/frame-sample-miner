import subprocess
import glob
import time

videos = sorted(glob.glob("vids/*.mp4"))
print(f"Найдено видео: {len(videos)}")

for i, video in enumerate(videos, 1):
    print(f"\n[{i}/{len(videos)}] {video}")
    t0 = time.time()
    result = subprocess.run(["python", "framesel.py", video])
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"  OK ({elapsed:.1f}s)")
    else:
        print(f"  ОШИБКА (code={result.returncode})")

print("\nГотово.")
