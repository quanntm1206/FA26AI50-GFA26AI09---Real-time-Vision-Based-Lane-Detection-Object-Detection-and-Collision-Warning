"""Keep only the newest N UFLD epoch checkpoints while training PID runs (each ep*.pth is 383 MB)."""
import glob
import os
import sys
import time

out, pid, keep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def alive(p):
    try:
        os.kill(p, 0)
        return True
    except OSError:
        return False


def prune(n):
    files = sorted(glob.glob(os.path.join(out, "*", "ep*.pth")), key=os.path.getmtime, reverse=True)
    for f in files[n:]:
        os.unlink(f)


while alive(pid):
    prune(keep)
    time.sleep(300)
prune(1)
