"""What /mnt/raid can actually do under SOLO's access pattern.

/mnt/raid is a hardware RAID (MR9361-8i) of ROTATIONAL disks; /mnt/claude is
NVMe. The 10^9 SQ4 stream is 384 GB at b=8 and does not fit on the NVMe, so
before writing it the question is whether the serving pattern survives on
spinning media -- and that pattern is not "random" and not "sequential": it is
k_s contiguous runs of ~37 KB each, scattered over the file, whose offsets are
all known before the query starts.

That last clause is the whole SOLO argument, and it is testable here: issuing
the same runs in sorted offset order should cost far less than issuing them in
list order, because the arm sweeps once instead of seeking back and forth.

Reports MB/s for: one long sequential read; k_s scattered runs in list order;
the same runs sorted by offset; and the same sorted runs issued from several
threads (the controller can overlap across spindles).
"""
import argparse
import os
import time

import numpy as np


def evict(fd):
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def seq(fd, size, nbytes=2 << 30, bs=1 << 20):
    evict(fd)
    off = 0
    t0 = time.perf_counter()
    while off < nbytes:
        os.pread(fd, bs, off)
        off += bs
    return nbytes / (time.perf_counter() - t0) / 2 ** 20


def runs(fd, size, nruns, runbytes, rng, sort, threads=1):
    """nruns contiguous runs scattered over the file -- the serving pattern."""
    offs = rng.integers(0, max(size - runbytes, 1), nruns)
    if sort:
        offs = np.sort(offs)
    evict(fd)

    def work(part):
        for o in part:
            os.pread(fd, runbytes, int(o))

    t0 = time.perf_counter()
    if threads == 1:
        work(offs)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, np.array_split(offs, threads)))
    dt = time.perf_counter() - t0
    return nruns * runbytes / dt / 2 ** 20, dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--runs", type=int, default=512)      # k_s
    ap.add_argument("--run-kb", type=int, default=37, dest="run_kb")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    fd = os.open(a.file, os.O_RDONLY)
    size = os.fstat(fd).st_size
    rb = a.run_kb << 10
    print(f"{a.file}: {size/2**30:.0f} GiB, {a.runs} runs x {a.run_kb} KiB "
          f"= {a.runs*rb/2**20:.1f} MiB per 'query'", flush=True)
    print(f"  sequential            {seq(fd, size):8.1f} MB/s", flush=True)
    for sort in (False, True):
        for t in ([1] if not sort else a.threads):
            rng = np.random.default_rng(a.seed)
            mbs, dt = runs(fd, size, a.runs, rb, rng, sort, t)
            tag = ("sorted  " if sort else "list ord") + f" t={t:<3d}"
            print(f"  {tag}  {mbs:8.1f} MB/s   {dt*1000:7.1f} ms/query "
                  f"-> {1/dt:6.1f} q/s", flush=True)
    os.close(fd)
