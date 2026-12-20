#!/usr/bin/env python3
"""gpu-share: let several projects take fair turns on one GPU. One file, no dependencies, Linux/macOS.

How it works (everything is a file in one shared directory, so it works across virtualenvs, users and languages):
  * Whoever uses the GPU holds a lock (flock) on DIR/gpu.lock. If a process dies, the kernel drops the lock.
  * Whoever waits touches DIR/gpu.want.<name> (or gpu.wantidle.<name> for work that is not in a hurry).
  * Fair turns: if another project is waiting, the holder hands over after SLICE seconds of use, at the next
    point where it can stop cleanly (after the current step, never in the middle of one).
  * Something is burning:  gpu_share.py urgent <name>  makes everyone else hand over after their current step
    and stay away until  gpu_share.py done <name>  (or until the urgent flag is 2 hours old).
  * Names look like "project" or "project.worker". Workers of the same project never push each other out;
    they sort that out among themselves.

In a script:
    from gpu_share import GpuShare
    gpu = GpuShare("myproject")
    gpu.acquire(min_free_mb=6000)    # waits for the lock (and for that much free VRAM)
    load_models()
    for item in items:
        if gpu.should_yield():       # ask between two steps
            unload_models(); gpu.release(); gpu.acquire(min_free_mb=6000); load_models()
        process(item)
    gpu.release()

For a program you cannot change:
    gpu_share.py run nightly-job -- python train.py     # holds the lock while the command runs

Look at the state:  gpu_share.py status

Environment:
    GPU_SHARE_DIR     shared directory for the lock and flag files (default: ~/.cache/gpu-share)
    GPU_SHARE_SLICE   seconds a holder may keep the GPU while another project waits (default: 600)
"""
import fcntl
import os
import sys
import time
from pathlib import Path

__version__ = "1.0.0"

DIR = Path(os.environ.get("GPU_SHARE_DIR") or Path.home() / ".cache" / "gpu-share")
LOCK = DIR / "gpu.lock"
SLICE = int(os.environ.get("GPU_SHARE_SLICE", 600))   # 10 minutes in a row, then a waiting project gets its turn
URGENT_MAX_AGE = 2 * 3600                              # forgotten urgent flags expire
WANT_MAX_AGE = 180   # waiting processes refresh their flag all the time; older ones come from dead processes
HANDOVER = 60        # seconds a project stays away after yielding, so the waiting one can actually take the GPU


def _group(name: str) -> str:
    """Project part of a name: "render.tts" and "render.video" belong to the project "render"."""
    return name.split(".", 1)[0]


def _check(name: str) -> str:
    if not name or name.startswith(".") or "/" in name or name != name.strip():
        raise ValueError(f"invalid name {name!r}: use something like 'project' or 'project.worker'")
    return name


def wanting(filename: str) -> bool:
    """Is DIR/<filename> a fresh waiting flag? Orphans (process killed, e.g. by a timeout) are deleted.
    Otherwise they would block the GPU for everyone else forever."""
    p = DIR / filename
    try:
        if time.time() - p.stat().st_mtime <= WANT_MAX_AGE:
            return True
        if not p.name.startswith("gpu.urgent"):
            p.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def _names(prefix: str) -> list[str]:
    out = []
    for p in DIR.glob(prefix + ".*"):
        if prefix.startswith("gpu.want") and not wanting(p.name):
            continue
        out.append(p.name[len(prefix) + 1:])
    return out


def urgent_others(me: str) -> list[str]:
    """Urgent flags of other projects (expired ones are cleaned up)."""
    out = []
    for n in _names("gpu.urgent"):
        p = DIR / f"gpu.urgent.{n}"
        try:
            if time.time() - p.stat().st_mtime > URGENT_MAX_AGE:
                p.unlink(missing_ok=True)
                continue
        except FileNotFoundError:
            continue
        if _group(n) != _group(me):
            out.append(n)
    return out


def foreign_waiting(me: str) -> list[str]:
    """Other projects waiting for the GPU (in a hurry or idle)."""
    return [n for n in _names("gpu.want") + _names("gpu.wantidle") if _group(n) != _group(me)]


def foreign_turn(me: str, held_since: float | None) -> bool:
    """Should `me` hand over to another project now? At once for a foreign urgent flag, otherwise after SLICE
    seconds if somebody is waiting."""
    if urgent_others(me):
        return True
    return bool(held_since and time.time() - held_since >= SLICE and foreign_waiting(me))


def note_yield(me: str):
    """`me` just handed over to another project: do not grab the GPU right back (see may_take)."""
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"gpu.yielded.{_group(me)}").touch()


def may_take(me: str) -> bool:
    """May `me` take the GPU now? Not during a foreign urgent flag, and not right after `me` handed over to a
    waiting project (that one gets HANDOVER seconds to take it)."""
    if urgent_others(me):
        return False
    y = DIR / f"gpu.yielded.{_group(me)}"
    try:
        recent = time.time() - y.stat().st_mtime < HANDOVER
    except OSError:
        recent = False
    return not (recent and foreign_waiting(me))


def _nvsmi(query: str) -> list[list[str]]:
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def vram_of(pid: int) -> int:
    """MB of VRAM the process `pid` holds right now (on all cards). 0 without nvidia-smi."""
    total = 0
    for r in _nvsmi("compute-apps=pid,used_memory"):
        if len(r) > 1 and r[0] == str(pid) and r[1].isdigit():
            total += int(r[1])
    return total


def free_vram(index: int = 0) -> int:
    """Free VRAM of the card in MB; -1 if unknown (no nvidia-smi)."""
    rows = _nvsmi("gpu=index,memory.free")
    return next((int(r[1]) for r in rows if len(r) > 1 and r[0] == str(index) and r[1].isdigit()), -1)


def wait_vram_released(pid: int | None = None, keep_mb: int = 1500, timeout: float = 30):
    """Call before release(): waits until your own process holds (almost) no VRAM any more. The CUDA context
    (~300–1000 MB) is only freed when the process exits, but that fits next to any model."""
    pid = pid or os.getpid()
    end = time.time() + timeout
    while time.time() < end and vram_of(pid) > keep_mb:
        time.sleep(0.5)


class GpuShare:
    """Cooperative lock on the shared GPU.

    name: "project" or "project.worker". idle=True marks the work as not urgent in `status`; turns are the same.
    poll: seconds between attempts while waiting."""

    def __init__(self, name: str, poll: float = 5, idle: bool = False):
        self.name, self.poll, self.fh, self.since = _check(name), poll, None, None
        self.want = DIR / f"gpu.{'wantidle' if idle else 'want'}.{name}"

    def acquire(self, min_free_mb: int = 0, index: int = 0, timeout: float | None = None) -> bool:
        """Waits for the GPU and takes it. Returns False if `timeout` seconds pass first.

        min_free_mb: after taking the lock, also wait until that much VRAM is free on card `index` (a safety net in
        case the previous holder is still shutting down; at most 60 s)."""
        DIR.mkdir(parents=True, exist_ok=True)
        end = time.time() + timeout if timeout is not None else None
        while True:
            if may_take(self.name):
                fh = open(LOCK, "a")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fh, self.since = fh, time.time()
                    self.want.unlink(missing_ok=True)
                    stop = time.time() + 60
                    while min_free_mb and 0 <= free_vram(index) < min_free_mb and time.time() < stop:
                        time.sleep(1)
                    return True
                except BlockingIOError:
                    fh.close()
            if end is not None and time.time() >= end:
                self.want.unlink(missing_ok=True)
                return False
            self.want.touch()
            time.sleep(self.poll)

    def should_yield(self) -> bool:
        """Ask between two steps. True means: unload your models, release(), acquire() again."""
        return self.fh is not None and foreign_turn(self.name, self.since)

    def release(self):
        """Gives the GPU back. Free your VRAM first (see wait_vram_released)."""
        self.want.unlink(missing_ok=True)
        if self.fh:
            handing_over = bool(foreign_waiting(self.name) or urgent_others(self.name))
            if handing_over:
                note_yield(self.name)
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()
            self.fh, self.since = None, None
            if handing_over:
                time.sleep(self.poll * 2)    # give the waiting project time to take the GPU

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def _status():
    DIR.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK, "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh, fcntl.LOCK_UN)
        print("GPU: free")
    except BlockingIOError:
        print("GPU: in use")
    print("waiting:", ", ".join(_names("gpu.want")) or "-")
    print("waiting (no hurry):", ", ".join(_names("gpu.wantidle")) or "-")
    print("urgent:", ", ".join(_names("gpu.urgent")) or "-")
    print("directory:", DIR)


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    if cmd == "urgent" and len(argv) == 2:
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / f"gpu.urgent.{_check(argv[1])}").touch()
        print(f"urgent flag set for {argv[1]}: the others hand over after their current step")
    elif cmd == "done" and len(argv) == 2:
        (DIR / f"gpu.urgent.{_check(argv[1])}").unlink(missing_ok=True)
        print(f"urgent flag for {argv[1]} removed: back to fair turns")
    elif cmd == "run" and len(argv) >= 3:
        import subprocess
        args = argv[2:]
        if args and args[0] == "--":
            args = args[1:]
        if not args:
            print(__doc__)
            return 2
        gpu = GpuShare(argv[1])
        gpu.acquire()
        try:
            return subprocess.call(args)
        finally:
            gpu.release()
    elif cmd == "status":
        _status()
    else:
        print(__doc__)
        return 0 if cmd in ("-h", "--help", "help") else 2
    return 0


def _cli():
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    _cli()
