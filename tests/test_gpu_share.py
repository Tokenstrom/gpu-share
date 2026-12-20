"""Tests with real processes and short time slices. No GPU needed (without nvidia-smi the VRAM checks are skipped)."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = tempfile.TemporaryDirectory()
os.environ["GPU_SHARE_DIR"] = TMP.name
os.environ["GPU_SHARE_SLICE"] = "1"
sys.path.insert(0, str(ROOT))

import gpu_share  # noqa: E402

gpu_share.HANDOVER = 3

# A worker that does `steps` short steps, yields when asked, and logs what it does
WORKER = """
import sys, time
sys.path.insert(0, {root!r})
import gpu_share
gpu_share.HANDOVER = 3
name, steps, log = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def say(what):
    with open(log, "a") as f:
        f.write(f"{{time.time():.2f}} {{name}} {{what}}\\n")
gpu = gpu_share.GpuShare(name, poll=0.1)
gpu.acquire(); say("got")
for i in range(steps):
    if gpu.should_yield():
        say("yield"); gpu.release(); gpu.acquire(); say("got")
    time.sleep(0.25)
say("end"); gpu.release()
"""


def spawn(name: str, steps: int, log: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", WORKER.format(root=str(ROOT)), name, str(steps), log])


def events(log: str) -> list[tuple[str, str]]:
    return [tuple(line.split()[1:3]) for line in open(log)]


class Sharing(unittest.TestCase):
    def setUp(self):
        for p in Path(TMP.name).glob("gpu.*"):
            p.unlink()
        self.log = os.path.join(TMP.name, f"log-{self.id()}.txt")

    def test_lock_is_exclusive(self):
        a = gpu_share.GpuShare("a", poll=0.1)
        b = gpu_share.GpuShare("b", poll=0.1)
        self.assertTrue(a.acquire())
        self.assertFalse(b.acquire(timeout=0.5))
        a.release()
        self.assertTrue(b.acquire(timeout=5))
        b.release()

    def test_two_projects_take_turns(self):
        a = spawn("a", 24, self.log)
        time.sleep(0.5)
        b = spawn("b", 24, self.log)
        self.assertEqual(a.wait(60), 0)
        self.assertEqual(b.wait(60), 0)
        ev = events(self.log)
        self.assertEqual(ev[0], ("a", "got"))
        self.assertIn(("a", "yield"), ev)
        self.assertIn(("b", "yield"), ev)                      # b had to give a its turn back, too
        holder = None                                           # never two holders at the same time
        for name, what in ev:
            if what == "got":
                self.assertIsNone(holder, ev)
                holder = name
            else:
                self.assertEqual(holder, name, ev)
                holder = None

    def test_same_project_does_not_preempt(self):
        a = gpu_share.GpuShare("render.tts", poll=0.1)
        a.acquire()
        a.since -= 10                                           # slice long over
        Path(TMP.name, "gpu.want.render.video").touch()
        self.assertFalse(a.should_yield())
        Path(TMP.name, "gpu.want.other").touch()
        self.assertTrue(a.should_yield())
        Path(TMP.name, "gpu.want.other").unlink()
        a.release()

    def test_urgent_makes_others_yield_and_stay_away(self):
        a = gpu_share.GpuShare("a", poll=0.1)
        a.acquire()
        self.assertFalse(a.should_yield())
        self.assertEqual(gpu_share.main(["urgent", "b"]), 0)
        self.assertTrue(a.should_yield())
        a.release()
        self.assertFalse(a.acquire(timeout=0.5))                # stays away while b is urgent
        self.assertEqual(gpu_share.main(["done", "b"]), 0)
        self.assertTrue(a.acquire(timeout=5))
        a.release()

    def test_stale_want_flag_is_removed(self):
        flag = Path(TMP.name, "gpu.want.dead")
        flag.touch()
        old = time.time() - gpu_share.WANT_MAX_AGE - 5
        os.utime(flag, (old, old))
        self.assertEqual(gpu_share.foreign_waiting("a"), [])
        self.assertFalse(flag.exists())

    def test_run_holds_the_lock(self):
        code = ("import sys; sys.path.insert(0, %r); import gpu_share; "
                "sys.exit(0 if not gpu_share.GpuShare('x', poll=0.1).acquire(timeout=0.3) else 1)" % str(ROOT))
        rc = subprocess.call([sys.executable, str(ROOT / "gpu_share.py"), "run", "job", "--", sys.executable, "-c", code])
        self.assertEqual(rc, 0)

    def test_bad_names(self):
        for bad in ("", ".x", "a/b", " a"):
            with self.assertRaises(ValueError):
                gpu_share.GpuShare(bad)


if __name__ == "__main__":
    unittest.main()
