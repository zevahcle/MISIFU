"""Peak resident memory of construction above the loaded vectors, 10^6. The vectors are written once as .npy and read without temporaries, so that memory freed after loading
does not hide the construction's (it did in review_costs.py, whose peak_bytes must not be used). Usage: review_peak.py OUT DATA SYS"""
import json, pathlib, platform, resource, subprocess, sys, tempfile
import numpy as np
out, data, sysn = sys.argv[1:4]; npy = pathlib.Path(tempfile.gettempdir()) / f"review-peak-{data}.npy"
if not npy.exists():
    subprocess.check_call([sys.executable, "-c", f"""
import h5py,numpy as np
X=h5py.File({dict(sift='data/sift-128-euclidean.hdf5', glove='data/glove-200-angular.hdf5')[data]!r})['train'][:].astype(np.float32)
if {data!r}=='glove': X/=np.linalg.norm(X,axis=1,keepdims=True)
np.save({str(npy)!r},X)"""])
import misifu, hnswlib, graft
X = np.load(npy); mx = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; b = mx(); assert b < X.nbytes * 1.3
if sysn == "misi": ix = misifu.MISIFU(alpha=.02, k_b=64, seed=1, n_threads=10, inner="graft").fit(X)
elif sysn == "hnswlib": ix = hnswlib.Index("l2", X.shape[1]); ix.init_index(len(X), M=16 if data == "sift" else 32, ef_construction=200, random_seed=100); ix.add_items(X, num_threads=10)
else: ix = graft.build(X, metric="l2", seed=42, threads=10)
r = dict(data=data, spec=sysn, peak_bytes=int(mx() - b), baseline_bytes=int(b), vectors_bytes=int(X.nbytes)); p = pathlib.Path(out); d = json.loads(p.read_text()) if p.exists() else dict(script="experiments/review_peak.py", machine=platform.platform(), rows=[]); d["rows"].append(r); p.write_text(json.dumps(d, indent=1)); print(r, flush=True)
