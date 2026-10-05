"""Turn the d0 cap-sweep drop files into the manifests behind the capped
baselines table (tab:capped-baselines).

The SPANN, Faiss IVF-PQ and misi-v1 arms run on d0 under the E5 protocol
(systemd-run --user --scope -p MemoryMax=C -p MemorySwapMax=0, inputs
evicted, the scope's own memory.peak reported), each dropping one small
JSON or log per (cap, knob). This collects them -- including the caps at
which the run died, which no drop file can record and only the sweep log
does -- into one manifest per system, so tools/make_tables_solo.py has a
single source for every cell. DiskANN keeps its original manifest; the
caps it was killed at since are folded into that run's oom_budgets.

  scp 'd0:/mnt/claude/graft-work/capped-{spann,ivfpq}-*.json' <dir>
  scp  d0:/mnt/claude/graft-work/{spann,ivfpq,misi,floor}-caps.log <dir>
  scp  d0:/mnt/claude/graft-work/{misi-cap-*,diskann-1g}.log <dir>
  python experiments/ingest_capped_baselines.py <dir>
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from manifest import RESULTS_DIR as RESULTS, write_manifest  # noqa: E402

DEEP = {"name": "deep", "n": 100_000_000, "d": 96, "metric": "l2"}
QUERIES = {"count": 10_000, "source": "query.public.10K.fbin",
           "gt": "deep-100M.ibin"}
GB = lambda c: float(c.rstrip("Gg"))                                # noqa: E731


def caps_from_log(log, knob):
    """Every (cap, knob) the sweep attempted, and whether it survived.

    rc=143 is the scope being torn down by the OOM killer: the child left no
    drop file, so the failure exists only here. Without these rows the table
    would silently start at the first cap that worked.
    """
    seen = {}
    cap = kn = None
    for line in log.splitlines():
        # "=== cap=8G sir=512" and the floor sweep's "=== spann cap=1G sir=512"
        h = re.match(r"=== (?:\w+ )?cap=(\S+)(?:\s+%s=(\d+))?" % knob, line)
        if h:
            cap, kn = h.group(1), h.group(2)
            continue
        r = re.match(r"\s+rc=(\d+)", line)
        if r and cap is not None:
            seen[(cap, kn)] = int(r.group(1))
    return seen


def collect(d, glob, knob, log_name, extra_logs=()):
    rows = []
    for p in sorted(d.glob(glob)):
        got = json.loads(p.read_text())
        rows += got if isinstance(got, list) else [got]
    rows = [r for r in rows if r.get("status") == "ok"]

    oom = []
    # a sweep may vary the knob per line (SPANN) or sweep it inside one
    # capped process (IVF-PQ, where the log line names only the cap)
    ok = {(r["cap"], str(r[knob])) for r in rows} | {(r["cap"], None) for r in rows}
    for name in (log_name,) + tuple(extra_logs):
        log = d / name
        if not log.exists():
            continue
        for (cap, kn), rc in caps_from_log(log.read_text(), knob).items():
            if rc != 0 and (cap, kn) not in ok:
                oom.append({"cap": cap, knob: int(kn) if kn else None, "rc": rc})
    rows.sort(key=lambda r: (GB(r["cap"]), r[knob]))
    oom.sort(key=lambda r: (GB(r["cap"]), r[knob] or 0))
    return rows, oom


def floor_gb(rows, oom):
    """The tightest cap at which the system answered at all, and the largest
    at which no configuration did. The pair is the claim: not 'needs X GB'
    but 'ran at X, died at Y'.

    A cap where some settings run and the most expensive one does not is a
    knob limit, not the system's floor, so it belongs to neither end.
    """
    ran = min((GB(r["cap"]) for r in rows), default=None)
    alive = {GB(r["cap"]) for r in rows}
    died = max((GB(r["cap"]) for r in oom if GB(r["cap"]) not in alive),
               default=None)
    return ran, died


def misi_caps(d):
    """The misi v1 arm, read from the per-cap run logs rather than from the
    runner's manifests: a run that measured its point and then died in the
    latency pass still measured its point, and a run the OOM killer took
    leaves no manifest at all. Recall comes from the 8 GB manifest, since a
    cap changes paging and not results."""
    rows, oom = [], []
    log = d / "misi-caps.log"
    if not log.exists():
        return rows, oom
    ref = json.loads((RESULTS / "v4-e5-misi-deep100M-8G.json").read_text())
    rec = {(r["k_s"], r["C"]): r["recall"] for r in ref["results"]["rows"]}
    for (cap, _), rc in caps_from_log(log.read_text(), "nprobe").items():
        per = d / f"misi-cap-{cap}.log"
        text = per.read_text() if per.exists() else ""
        pts = {}
        for ks, C, qps in re.findall(
                r"ks=(\d+) C=(\d+) rep\d+: ([\d.]+) qps", text):
            ks, C, qps = int(ks), int(C), float(qps)
            pts[(ks, C)] = max(qps, pts.get((ks, C), 0.0))   # best of the reps
        hwm = re.search(r"VmHWM ([\d.]+) GB", text)
        for (ks, C), qps in sorted(pts.items()):
            rows.append({"cap": cap, "k_s": ks, "C": C, "qps": qps,
                         "recall": rec.get((ks, C)),
                         "vm_hwm_gb": float(hwm.group(1)) if hwm else None})
        if not pts and rc != 0:
            oom.append({"cap": cap, "rc": rc})
    rows.sort(key=lambda r: (GB(r["cap"]), r["k_s"]))
    oom.sort(key=lambda r: GB(r["cap"]))
    return rows, oom


def scann_caps(d):
    """The ScaNN arms (misi2/capped_scann_d0.py, chain misi2/scann_chain_d0.sh):
    one process per (variant, cap), drop file capped-scann-<variant>-<cap>.json,
    kills recorded only in scann-caps.log as '== HH:MM:SS serve <v> cap=<c> exit=<rc>'."""
    out = {}
    log = d / "scann-caps.log"
    text = log.read_text() if log.exists() else ""
    for v in ("ah", "bf16", "int8"):
        rows = []
        for p in sorted(d.glob(f"capped-scann-{v}-*.json")):
            rows += [r for r in json.loads(p.read_text()) if r.get("status") == "ok"]
        alive = {r["cap"] for r in rows}
        oom = []
        # a scope that is OOM-killed while loading leaves no rows and no drop
        # file, and systemd-run --scope reported exit 0 for it (LOG 2026-10-04):
        # an attempted cap with no rows is a kill, whatever the recorded code
        seen = set()
        for cap, rc in re.findall(r"== \d\d:\d\d:\d\d serve %s cap=(\S+) exit=(\d+)" % v, text):
            if cap not in alive and cap != "none" and cap not in seen:
                oom.append({"cap": cap, "rc": int(rc), "evidence": "attempted, no rows"})
                seen.add(cap)
        if not rows and not oom:
            continue
        capped = [r for r in rows if r["cap"] != "none"]
        ran, died = floor_gb(capped, oom)
        rows.sort(key=lambda r: (GB(r["cap"]) if r["cap"] != "none" else 1e9, r["leaves"]))
        build = d / f"scann-build-{v}.json"
        out[v] = {"rows": rows, "oom": oom, "ran_at_gb": ran, "died_at_gb": died,
                  "ceiling": max((r["recall"] for r in rows), default=None),
                  "build": json.loads(build.read_text()) if build.exists() else None}
    return out


def rabitq_caps(d):
    """The RaBitQ arms (misi2/capped_rabitq_d0.py, chain misi2/rabitq_chain_d0.sh):
    two builds (rq4 = ex-RaBitQ 4-bit, rq1 = RaBitQ 1-bit), each served
    codes-only and refined against its mapped flat copy; one process per
    (variant, mode, cap), drop file capped-rabitq-<v>-<mode>-<cap>.json; a cap
    attempted with no drop file is a kill (the chain records exit 137)."""
    out = {}
    log = d / "rabitq-caps.log"
    text = log.read_text() if log.exists() else ""
    for v in ("rq4", "rq1"):
        for mode in ("codes", "refine"):
            rows = []
            for p in sorted(d.glob(f"capped-rabitq-{v}-{mode}-*.json")):
                rows += [r for r in json.loads(p.read_text()) if r.get("status") == "ok"]
            alive = {r["cap"] for r in rows}
            oom, seen = [], set()
            for cap, rc in re.findall(r"== \d\d:\d\d:\d\d serve %s %s cap=(\S+) exit=(\d+)" % (v, mode), text):
                if cap not in alive and cap != "none" and cap not in seen:
                    oom.append({"cap": cap, "rc": int(rc), "evidence": "attempted, no rows"})
                    seen.add(cap)
            if not rows and not oom:
                continue
            capped = [r for r in rows if r["cap"] != "none"]
            ran, died = floor_gb(capped, oom)
            rows.sort(key=lambda r: (GB(r["cap"]) if r["cap"] != "none" else 1e9, r["nprobe"], r["k_factor"] or 0))
            build = d / f"rabitq-build-{v}.json"
            out[f"{v}-{mode}"] = {"rows": rows, "oom": oom, "ran_at_gb": ran, "died_at_gb": died,
                                  "ceiling": max((r["recall"] for r in rows), default=None),
                                  "build": json.loads(build.read_text()) if build.exists() else None}
    return out


def ingest_rabitq(d):
    """The RaBitQ arms alone."""
    rb = rabitq_caps(d)
    if not rb:
        return
    macros = {}
    for key, res in rb.items():
        macros[f"capped/rabitq-{key}/ran-at-gb"] = res["ran_at_gb"]
        macros[f"capped/rabitq-{key}/died-at-gb"] = res["died_at_gb"]
        macros[f"capped/rabitq-{key}/ceiling"] = res["ceiling"]
        macros[f"capped/rabitq-{key}/bytes-per-object"] = (
            res["rows"][0]["bytes_per_object"] if res["rows"] else None)
    write_manifest(
        "v4-e5-rabitq-deep100M-caps",
        system={"name": "rabitq", "version": "faiss 1.15.1 IndexIVFRaBitQ + IndexRefineFlat",
                "index": "IVF16384 trained on the IVF-PQ arm's 2M sample; rq4 = ex-RaBitQ "
                         "4-bit codes (68 B), rq1 = RaBitQ 1-bit codes (20 B); 'codes' scores "
                         "on the codes (qb=8), 'refine' re-ranks k_factor*k candidates against "
                         "the flat copy (384 B/object) mapped with IO_FLAG_MMAP"},
        dataset=DEEP, queries=QUERIES,
        config={"protocol": "E5", "nlist": 16384, "train_sample": 2_000_000, "qb": 8,
                "threads": 32, "k": 10, "swap": "off"},
        results=rb, seed=1, macros=macros,
        notes="One process per (variant, mode, cap); artifact on /mnt/raid evicted before "
              "mapping. The codes-only modes are the IVF-PQ/ScaNN mechanism (codes as the "
              "final score); the refined modes page the flat copy under a cap.")
    for key, res in rb.items():
        print(f"rabitq {key}: {len(res['rows'])} rows, {len(res['oom'])} OOM, ran {res['ran_at_gb']} "
              f"died {res['died_at_gb']} ceiling {res['ceiling']}")


def diskann_extra(d):
    """Caps DiskANN was killed at outside its original sweep, folded into
    that run's oom_budgets so the table has one source per system."""
    log = d / "diskann-1g.log"
    if not log.exists():
        return set()
    out = set()
    cap = None
    for line in log.read_text().splitlines():
        h = re.match(r"=== diskann cap=(\S+)", line)
        if h:
            cap = h.group(1)
        r = re.match(r"\s+rc=(\d+)", line)
        if r and cap and int(r.group(1)) != 0:
            out.add(cap)
    return out


def ingest_scann(d):
    """The ScaNN arms alone (they landed later than the other four and can be
    re-ingested without the other drop files present)."""
    sc = scann_caps(d)
    if sc:
        macros = {}
        for v, res in sc.items():
            macros[f"capped/scann-{v}/ran-at-gb"] = res["ran_at_gb"]
            macros[f"capped/scann-{v}/died-at-gb"] = res["died_at_gb"]
            macros[f"capped/scann-{v}/ceiling"] = res["ceiling"]
            macros[f"capped/scann-{v}/bytes-per-object"] = (
                res["rows"][0]["bytes_per_object"] if res["rows"] else None)
            if res["build"]:
                macros[f"capped/scann-{v}/build-min"] = res["build"]["build_s"] / 60
        write_manifest(
            "v4-e5-scann-deep100M-caps",
            system={"name": "scann", "version": "1.4.2 (pip), AVX2",
                    "index": "tree 20000 leaves (2.5M training sample) + AH lut16 "
                             "2 dims/block, anisotropic threshold 0.2; 'ah' scores on "
                             "the 4-bit codes only, 'bf16' re-scores pre_reorder "
                             "candidates against a bfloat16 copy of the dataset"},
            dataset=DEEP, queries=QUERIES,
            config={"protocol": "E5", "num_leaves": 20000, "training_sample": 2_500_000,
                    "ah_dims_per_block": 2, "ah_threshold": 0.2, "reorder_k": 200,
                    "search": "search_batched_parallel, all hardware threads",
                    "swap": "off"},
            results=sc, seed=0, macros=macros,
            notes="One process per (variant, cap); artifacts on /mnt/raid evicted "
                  "before load_searcher. ScaNN loads its artifacts into RAM, so "
                  "its floor is its artifact size; the 'ah' variant is the IVF-PQ "
                  "analogue (codes are the final score), 'bf16' the quality "
                  "configuration.")
        for v, res in sc.items():
            print(f"scann-{v}: {len(res['rows'])} rows, {len(res['oom'])} OOM, "
                  f"ran {res['ran_at_gb']} died {res['died_at_gb']} ceiling {res['ceiling']}")



def main(dirname):
    d = pathlib.Path(dirname)

    sp, sp_oom = collect(d, "capped-spann-*.json", "sir", "spann-caps.log",
                         extra_logs=("floor-caps.log",))
    ran, died = floor_gb(sp, sp_oom)
    write_manifest(
        "v4-e5-spann-deep100M-caps",
        system={"name": "spann", "index": "SPTAG ssdserving, rebuilt 2026-09-22 "
                                          "(head 5.6 GB + head vectors 4.1 GB "
                                          "resident, 226 GB posting lists on SSD)"},
        dataset=DEEP, queries=QUERIES,
        config={"protocol": "E5", "threads": 32, "internal_result_num": 64,
                "result_num": 10, "vector_path": "blanked (the harness's own "
                "grading load, not SPANN's serving path)", "swap": "off",
                "bytes_per_object": 80},
        results={"rows": sp, "oom": sp_oom, "ran_at_gb": ran, "died_at_gb": died},
        seed=0,
        macros={"capped/spann/ran-at-gb": ran, "capped/spann/died-at-gb": died,
                "capped/spann/bytes-per-object": 80},
        notes="Cap sweep on the E5 protocol. SPANN's surplus above its floor is "
              "page cache, so it degrades gracefully: at SIR 512 it serves "
              "0.9911 at essentially the same rate under an 8 GB cap as "
              "uncapped. What it cannot do is run below that floor.")

    iv, iv_oom = collect(d, "capped-ivfpq-*.json", "nprobe", "ivfpq-caps.log")
    ran, died = floor_gb(iv, iv_oom)
    bpo = iv[0]["bytes_per_object"] if iv else None
    write_manifest(
        "v4-e5-ivfpq-deep100M-caps",
        system={"name": "ivfpq", "index": "faiss IndexIVFPQ nlist=16384 m=48 "
                                          "nbits=8, mmapped (IO_FLAG_MMAP)"},
        dataset=DEEP, queries=QUERIES,
        config={"protocol": "E5", "nlist": 16384, "m_pq": 48, "nbits": 8,
                "train_sample": 2_000_000, "threads": 32, "k": 10,
                "swap": "off", "bytes_per_object": bpo},
        results={"rows": iv, "oom": iv_oom, "ran_at_gb": ran, "died_at_gb": died,
                 "ceiling": max((r["recall"] for r in iv), default=None)},
        seed=1,
        macros={"capped/ivfpq/ran-at-gb": ran,
                "capped/ivfpq/bytes-per-object": bpo,
                "capped/ivfpq/ceiling": max((r["recall"] for r in iv), default=None)},
        notes="The one baseline that runs at 1 GB. Its limit is not memory but "
              "the code: PQ distances are the final score, not a screen, so "
              "recall saturates near 0.87 however many lists are probed -- the "
              "same ceiling SPANN's Int8 scorer hits at 0.9561 (sec:compare).")

    mi_rows, mi_oom = misi_caps(d)
    ran, died = floor_gb(mi_rows, mi_oom)
    write_manifest(
        "v4-e5-misi-deep100M-caps",
        system={"name": "misi", "index": "misi v1 vote-served postings over the "
                                         "same artifact SOLO serves "
                                         "(deep100m-u-s1, alpha=0.02, k_b=64)"},
        dataset=DEEP, queries={**QUERIES, "count": 500},
        config={"protocol": "E5", "point": "k_s=128, C=20000", "nq": 500,
                "reps": 1, "swap": "off", "bytes_per_object": 80,
                "recall_source": "v4-e5-misi-deep100M-8G.json (cap-independent)"},
        results={"rows": mi_rows, "oom": mi_oom, "ran_at_gb": ran,
                 "died_at_gb": died},
        seed=1,
        macros={"capped/misi/ran-at-gb": ran, "capped/misi/died-at-gb": died},
        notes="Only the arm's best-recall operating point is timed, on a "
              "reduced query set: a cap changes paging, not results, so the "
              "8 GB run supplies the recall and these runs supply the rate "
              "and whether the configuration runs at all.")

    da_oom = diskann_extra(d)
    if da_oom:
        path = RESULTS / "v4-e5-diskann-deep100M-12G.json"
        doc = json.loads(path.read_text())
        have = {b for b in doc["results"]["oom_budgets"]}
        doc["results"]["oom_budgets"] = sorted(
            have | da_oom, key=lambda b: -GB(b))
        path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"diskann: oom_budgets -> {doc['results']['oom_budgets']}")

    ingest_scann(d)
    ingest_rabitq(d)

    for name, rows, oom in (("spann", sp, sp_oom), ("ivfpq", iv, iv_oom),
                            ("misi", mi_rows, mi_oom)):
        print(f"{name}: {len(rows)} rows, {len(oom)} OOM")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
