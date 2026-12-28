# Reproducing the paper "misi: a Metric Inverted Sample Index" (revision 1)

Repository tag: `is-revision-1`. Every run writes a JSON manifest under `experiments/results/`. The tables are generated from those manifests,
so they can be rebuilt without repeating any run. The first four scripts write to `MISIpaper/`; the paper's text is not in this repository.

## Software

| | laptop | server |
|---|---|---|
| machine | MacBook Air M5, 10 cores, 24 GB | 4 × Xeon E7-4809 v3, 64 threads, 1.5 TB |
| system | macOS 26.5, Apple clang 21 | Linux 6.8 |
| Python | 3.14.6 | recorded in each manifest where available |
| numpy / h5py / pybind11 | 2.5.2 / 3.16.0 / 3.1.0 | |
| hnswlib | 0.8.0 | 0.8.0 |
| NMSLIB | 2.1.2 | compiled from source for the processor |
| GRAFT | 0.2.0, commit `b9089b1` | same; needed for strings and bit-identical streamed builds |

    git clone https://github.com/zevahcle/MISIFU && cd MISIFU && git checkout is-revision-1
    python3 -m venv .venv && . .venv/bin/activate
    pip install numpy h5py scipy matplotlib pytest hnswlib==0.8.0
    pip install git+https://github.com/zevahcle/graft-ann@b9089b1
    pip install -e . && python -m pytest tests

## Data (place under `data/`)

| file | source | SHA-256 |
|---|---|---|
| `sift-128-euclidean.hdf5` | ann-benchmarks.com | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| `glove-200-angular.hdf5` | ann-benchmarks.com | `4839085e5a8bb293434a1a66e1aa0193afc3f07c6797a85f1dbd91656172da20` |
| `glove-100-angular.hdf5` | ann-benchmarks.com | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |
| GeoNames `allCountries.zip`, 22 Dec 2026 | download.geonames.org/export/dump | `5005f211b5e8438f1055d8540bf3bace9599efd496488a7d72d4fc171f44fd50` |
| EMNIST `gzip.zip` | biometrics.nist.gov/cs_links/EMNIST | `fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e` |
| Deep1B, prefixes of 10^6, 10^7, 10^8 | Yandex Research, billion-scale benchmarks | exact neighbours computed per prefix |
| GIST-960, MS MARCO passage embeddings (768-d, 10^6) | see `experiments/signature/global_pivots.py` for the expected files | |

GeoNames changes daily. `experiments/geonames_prepare.py` records the checksum of the extracted list, `7a47478a…1ed4` in our runs.

## From manifests to tables and figures

    python tools/make_tables.py            # vectors
    python tools/make_tables_strings.py    # strings
    python tools/make_tables_revision.py   # inner index, costs, re-sampling, expensive distances
    (cd tools && python make_figs_v4.py)
    python experiments/make_figs.py        # hardness histogram, written to paper/figs/hardness.pdf

## Runs

| result in the paper | command |
|---|---|
| 10^6 comparison, laptop | `THREADS=10 PREFIX=e1t10-m5 bash experiments/run_e1_equal_threads.sh`, then `run_e1_equal_threads_ext.sh` |
| 10^6 comparison, Xeon | `experiments/d0/e1_equal_threads.sh`, `e1_equal_threads_ext.sh` |
| inner index; size, memory, latency | `bash experiments/run_review_costs.sh` |
| stage times | `experiments/inner_stages.py` |
| one-byte against exact bounds | `experiments/bounds_exact.py` |
| re-sampling at equal postings | `bash experiments/signature/run_control.sh` |
| evidence placement | `experiments/run_v4_m3.py` |
| budget growth and dials on Deep | `experiments/run_v4_e4.py` |
| serving under memory limits | `experiments/run_v4_e5.py`; the systems shared with the SOLO paper are ingested by `ingest_capped_baselines.py` |
| identical builds in three modes | `experiments/build_modes_identity.py` |
| strings, growth and vocabulary size | `experiments/geonames_prepare.py`, then `experiments/d0/strings_growth.sh`, `strings_ceiling.sh` |
| distances per query | `bash experiments/signature/run_local_simplex.sh`, `run_dimension.sh`; `experiments/signature/graft_distances.py` |
| EMNIST one-pass job | `experiments/onepass/images_prepare.py`, `run_images.sh`, `images_dims.py` |
| place names one-pass job | `experiments/onepass/run_1m.sh`, `run_1m_ext.sh`, `run_confirm.sh` |

The launchers in `experiments/d0/` contain paths of our server. The runs at 10^8 need about 100 GB of memory for the in-memory
systems and, for the limited ones, a Linux system with cgroups. SPANN's index alone takes 57.5 hours to build.
