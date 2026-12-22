"""GeoNames allCountries.zip -> sorted lists of distinct names, one per line.

ascii.txt : distinct asciiname
name.txt  : distinct name (UTF-8)
all.txt   : distinct strings over name, asciiname and alternatenames (UTF-8)
Whitespace is trimmed at the ends only. Nothing is extracted from the zip.
GeoNames is CC BY 4.0 (https://www.geonames.org); the source changes daily,
so the manifest records its SHA-256.

  .venv/bin/python -I experiments/geonames_prepare.py data/geonames OUT.json
"""
import hashlib, json, pathlib, sys, time, zipfile
import numpy as np

src = pathlib.Path(sys.argv[1])
z = src / "allCountries.zip"
with open(z, "rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
name, asc, alt = set(), set(), set()
rows = empty_ascii = non_ascii = bad = 0
with zipfile.ZipFile(z).open("allCountries.txt") as f:
    for line in f:
        c = line.rstrip(b"\n").split(b"\t")
        if len(c) != 19:
            bad += 1
            continue
        rows += 1
        n, a = c[1].strip(), c[2].strip()
        if n: name.add(n)
        if a:
            asc.add(a)
            non_ascii += not a.isascii()
        else:
            empty_ascii += 1
        if c[3]:
            alt.update(s for s in (t.strip() for t in c[3].split(b",")) if s)


def dump(label, s):
    v = sorted(s)
    blob = b"\n".join(v) + b"\n"
    (src / f"{label}.txt").write_bytes(blob)
    L = np.fromiter(map(len, v), np.int64, len(v))
    r = dict(distinct=len(v), sha256=hashlib.sha256(blob).hexdigest(),
             bytes_mean=float(L.mean()), over_64_bytes=float((L > 64).mean()),
             ascii_only=float(np.mean([x.isascii() for x in v])),
             **{f"bytes_p{p}": float(np.percentile(L, p)) for p in (1, 10, 50, 90, 99, 100)})
    print(label, json.dumps(r), flush=True)
    return r


out = dict(script="experiments/geonames_prepare.py", date=time.strftime("%Y-%m-%d"),
           source="https://download.geonames.org/export/dump/allCountries.zip",
           source_last_modified="2026-12-22T03:02:04Z", licence="CC BY 4.0", sha256=sha,
           rows=rows, malformed_rows=bad, empty_ascii=empty_ascii, non_ascii_asciiname=non_ascii,
           lists=dict(ascii=dump("ascii", asc), name=dump("name", name)))
alt |= name; alt |= asc
out["lists"]["all"] = dump("all", alt)
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print(rows, "rows", bad, "malformed", empty_ascii, "empty ascii", non_ascii, "non-ascii asciiname")
