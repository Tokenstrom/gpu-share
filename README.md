# gpu-share

Let several projects take fair turns on one GPU. One Python file, no dependencies, no daemon.

You have one graphics card and more than one thing that wants it: a TTS worker, an image generator, a transcription job from another project. Each of them loads a model that fills most of the VRAM, so they cannot run side by side, and whoever starts first keeps the card until it is done. `gpu-share` makes them take turns instead.

We wrote it at [Tokenstrom](https://tokenstrom.com) to split a single 24 GB Tesla P40 between several projects.

## How it works

Everything is a file in one shared directory, so it works across virtualenvs, users and programming languages:

- Whoever uses the GPU holds a lock (`flock`) on `gpu.lock`. If a process crashes, the kernel drops the lock.
- Whoever waits touches `gpu.want.<name>`.
- If another project is waiting, the holder hands over after its time slice (10 minutes by default), at the next point where it can stop cleanly. Nothing is ever killed in the middle of a step.
- If something is urgent, one command makes everyone else hand over after their current step and stay away until you are done.

This is cooperative. Each program asks "should I yield?" between two steps and unloads its models before it hands over. A program that never asks keeps the GPU.

## Use it in a script

Copy `gpu_share.py` next to your code, or `pip install git+https://github.com/tokenstrom/gpu-share`.

```python
from gpu_share import GpuShare, wait_vram_released

gpu = GpuShare("myproject")
gpu.acquire(min_free_mb=6000)        # waits for the lock, then for 6 GB of free VRAM
load_models()

for item in items:
    if gpu.should_yield():           # ask between two steps
        unload_models()
        wait_vram_released()         # until this process really gave the VRAM back
        gpu.release()
        gpu.acquire(min_free_mb=6000)
        load_models()
    process(item)

gpu.release()
```

Short jobs can use it as a context manager:

```python
with GpuShare("thumbnails"):
    render()
```

## Use it with a program you cannot change

```bash
python gpu_share.py run nightly -- python train.py --epochs 3
```

This waits for the GPU, holds the lock while the command runs and returns its exit code. The command cannot yield in the middle, so use this for jobs of a reasonable length.

## When something is burning

```bash
python gpu_share.py urgent myproject    # the others hand over after their current step and stay away
python gpu_share.py done myproject      # back to fair turns
python gpu_share.py status
```

An urgent flag that somebody forgot expires after 2 hours.

## Names and projects

A name is `project` or `project.worker`. Workers of the same project (`render.tts`, `render.video`) never push each other out; only other projects count as "somebody else is waiting". Give them one name per project if you want them to share a turn, or different project names if you want them to alternate.

## Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `GPU_SHARE_DIR` | `~/.cache/gpu-share` | Directory for the lock and flag files. Every participant must use the same one. For several users, point it at a directory all of them can write to. |
| `GPU_SHARE_SLICE` | `600` | Seconds a holder may keep the GPU while another project waits. |

## Good to know

- Free the VRAM before you release the lock. In PyTorch that means deleting the models and calling `torch.cuda.empty_cache()`. `wait_vram_released()` then waits until `nvidia-smi` agrees. The CUDA context itself (roughly 300 to 1000 MB) stays until the process exits.
- `acquire(min_free_mb=…)` is a safety net for the moment when the previous holder is still shutting down. It waits at most 60 seconds.
- A waiting process that gets killed leaves its flag behind. Flags older than 3 minutes are treated as dead and removed, so they cannot block everyone else.
- After handing over, a project stays away for up to 60 seconds so that the waiting one actually gets the GPU.
- One lock means one GPU. For a second card, run its users with a different `GPU_SHARE_DIR`.
- The VRAM helpers use `nvidia-smi`. Without it they report "unknown" and the lock still works.
- Linux and macOS (it uses `fcntl`). Not Windows.

## Tests

```bash
python -m unittest
```

The tests start real processes with one-second time slices and need no GPU.

## License

MIT

---

**Deutsch:** `gpu-share` lässt mehrere Projekte eine Grafikkarte fair abwechselnd nutzen: eine Python-Datei, keine Abhängigkeiten, kein Hintergrunddienst. Wer wartet, kommt nach einer Zeitscheibe dran, und zwar immer erst nach dem aktuellen Arbeitsschritt. Entstanden bei [Tokenstrom](https://tokenstrom.de), um eine Tesla P40 zwischen mehreren Projekten zu teilen.
