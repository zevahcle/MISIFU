from pybind11.setup_helpers import Pybind11Extension, build_ext
import platform

from setuptools import setup

ext = Pybind11Extension(
    "misifu._misifu",
    ["src/bindings.cpp"],
    include_dirs=["include"],
    depends=["include/misifu/batch.hpp", "include/misifu/brute.hpp", "include/misifu/parallel.hpp",
             "include/misifu/inverted_index.hpp", "include/misifu/strings.hpp",
             "include/misifu/levenshtein.hpp", "include/misifu/rescore.hpp"],   # header edits must trigger a rebuild
    cxx_std=17,
    # x86: the SQ8/SQ4 stream kernels have AVX2 paths (NEON is baseline on
    # arm64); the build targets the build machine, as hnswlib's does.
    extra_compile_args=["-O3"] + (["-march=native"] if platform.machine() in ("x86_64", "AMD64") else []),
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
