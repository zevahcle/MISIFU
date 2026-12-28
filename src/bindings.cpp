#include <pybind11/numpy.h>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "misifu/batch.hpp"
#include "misifu/strings.hpp"
#include "misifu/brute.hpp"
#include "misifu/inverted_index.hpp"
#include "misifu/rescore.hpp"

namespace py = pybind11;
using misifu::InvertedIndex;

template <class T>
using arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_misifu, mod) {
  mod.doc() = "MISIFU core: shared-neighbor inverted index over a linear-size sample";

  py::class_<InvertedIndex>(mod, "InvertedIndex")
      .def(py::init<>())
      .def(
          "build",
          [](InvertedIndex& self, arr<uint32_t> sig, uint32_t m, uint32_t cap,
             unsigned n_threads, std::optional<arr<uint8_t>> depth) {
            auto b = sig.request();
            if (b.ndim != 2) throw std::invalid_argument("signatures must be n x k_b");
            uint64_t n = b.shape[0];
            uint32_t k_b = uint32_t(b.shape[1]);
            const uint8_t* dptr = nullptr;
            if (depth) {
              auto db = depth->request();
              if (db.ndim != 1 || uint64_t(db.shape[0]) != n)
                throw std::invalid_argument("depth must have one uint8 entry per object");
              dptr = static_cast<const uint8_t*>(db.ptr);
            }
            py::gil_scoped_release rel;
            self.build(static_cast<const uint32_t*>(b.ptr), n, k_b, m, cap, n_threads, dptr);
          },
          py::arg("signatures"), py::arg("m"), py::arg("cap") = 0,
          py::arg("n_threads") = 0, py::arg("depth") = py::none(),
          "depth (optional, n x uint8): per-object posting prefix b(o) <= k_b; "
          "the object is posted under its first depth[o] signature terms only")
      .def(
          "merge",
          [](const InvertedIndex& self, arr<uint32_t> terms, uint32_t top_c,
             const std::string& scoring) {
            auto b = terms.request();
            if (b.ndim != 1) throw std::invalid_argument("terms must be 1-d");
            misifu::Scoring sc;
            if (scoring == "count") sc = misifu::Scoring::Count;
            else if (scoring == "idf") sc = misifu::Scoring::Idf;
            else throw std::invalid_argument("scoring must be 'count' or 'idf'");
            std::vector<uint32_t> ids;
            std::vector<float> scores;
            {
              py::gil_scoped_release rel;
              self.merge(static_cast<const uint32_t*>(b.ptr), uint32_t(b.shape[0]),
                         top_c, sc, ids, scores);
            }
            return py::make_tuple(py::array_t<uint32_t>(ids.size(), ids.data()),
                                  py::array_t<float>(scores.size(), scores.data()));
          },
          py::arg("terms"), py::arg("top_c"), py::arg("scoring") = "count")
      .def(
          "batch_merge",
          [](const InvertedIndex& self, arr<uint32_t> terms, uint32_t top_c,
             const std::string& scoring, unsigned n_threads, uint32_t max_rank,
             py::object obj_weight) {
            auto b = terms.request();
            if (b.ndim != 2) throw std::invalid_argument("terms must be nq x k_s");
            misifu::Scoring sc;
            if (scoring == "count") sc = misifu::Scoring::Count;
            else if (scoring == "idf") sc = misifu::Scoring::Idf;
            else if (scoring == "rank") sc = misifu::Scoring::Rank;
            else if (scoring == "rank_idf") sc = misifu::Scoring::RankIdf;
            else if (scoring == "rank_soft") sc = misifu::Scoring::RankSoft;
            else throw std::invalid_argument("unknown scoring: " + scoring);
            const float* ow = nullptr;
            arr<float> ow_arr;
            if (!obj_weight.is_none()) {
              ow_arr = obj_weight.cast<arr<float>>();
              auto owb = ow_arr.request();
              if (owb.ndim != 1 || uint64_t(owb.shape[0]) != self.db_size())
                throw std::invalid_argument("obj_weight must have n entries");
              ow = static_cast<const float*>(owb.ptr);
            }
            std::vector<uint32_t> flat;
            std::vector<uint64_t> off;
            {
              py::gil_scoped_release rel;
              self.batch_merge(static_cast<const uint32_t*>(b.ptr),
                               uint32_t(b.shape[0]), uint32_t(b.shape[1]), top_c,
                               sc, n_threads, flat, off, max_rank, ow);
            }
            return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()),
                                  py::array_t<uint64_t>(off.size(), off.data()));
          },
          py::arg("terms"), py::arg("top_c"), py::arg("scoring") = "count",
          py::arg("n_threads") = 0, py::arg("max_rank") = 0,
          py::arg("obj_weight") = py::none())
      .def(
          "attach_distances",
          [](InvertedIndex& self, arr<float> sig_d) {
            auto b = sig_d.request();
            if (b.ndim != 2 || uint64_t(b.shape[0]) != self.db_size() ||
                uint32_t(b.shape[1]) != self.k_build())
              throw std::invalid_argument("sig_d must be n x k_b (true L2)");
            py::gil_scoped_release rel;
            self.attach_distances(static_cast<const float*>(b.ptr));
          },
          py::arg("sig_d"))
      .def_property_readonly("has_distances", &InvertedIndex::has_distances)
      .def(
          "batch_merge_bounds",
          [](const InvertedIndex& self, arr<uint32_t> terms, arr<float> qdist,
             uint32_t top_c, const std::string& scoring, unsigned n_threads,
             uint32_t max_rank) {
            auto b = terms.request(), qb = qdist.request();
            if (b.ndim != 2 || qb.ndim != 2 || qb.shape[0] != b.shape[0] ||
                qb.shape[1] != b.shape[1])
              throw std::invalid_argument("terms and qdist must both be nq x k_s");
            misifu::Scoring sc;
            if (scoring == "count") sc = misifu::Scoring::Count;
            else if (scoring == "idf") sc = misifu::Scoring::Idf;
            else if (scoring == "rank") sc = misifu::Scoring::Rank;
            else if (scoring == "rank_idf") sc = misifu::Scoring::RankIdf;
            else if (scoring == "rank_soft") sc = misifu::Scoring::RankSoft;
            else throw std::invalid_argument("unknown scoring: " + scoring);
            std::vector<uint32_t> flat;
            std::vector<uint64_t> off;
            std::vector<float> lb, ub;
            {
              py::gil_scoped_release rel;
              self.batch_merge(static_cast<const uint32_t*>(b.ptr),
                               uint32_t(b.shape[0]), uint32_t(b.shape[1]), top_c,
                               sc, n_threads, flat, off, max_rank, nullptr,
                               static_cast<const float*>(qb.ptr), &lb, &ub);
            }
            return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()),
                                  py::array_t<uint64_t>(off.size(), off.data()),
                                  py::array_t<float>(lb.size(), lb.data()),
                                  py::array_t<float>(ub.size(), ub.data()));
          },
          py::arg("terms"), py::arg("qdist"), py::arg("top_c"),
          py::arg("scoring") = "idf", py::arg("n_threads") = 0,
          py::arg("max_rank") = 0)
      .def(
          "batch_merge_radix",
          [](const InvertedIndex& self, arr<uint32_t> terms, uint32_t top_c,
             const std::string& scoring, unsigned n_threads, uint32_t max_rank) {
            auto b = terms.request();
            if (b.ndim != 2) throw std::invalid_argument("terms must be nq x k_s");
            misifu::Scoring sc = scoring == "idf" ? misifu::Scoring::Idf
                                                  : misifu::Scoring::Count;
            std::vector<uint32_t> flat;
            std::vector<uint64_t> off;
            {
              py::gil_scoped_release rel;
              self.batch_merge_radix(static_cast<const uint32_t*>(b.ptr),
                                     uint32_t(b.shape[0]), uint32_t(b.shape[1]),
                                     top_c, sc, n_threads, flat, off, max_rank);
            }
            return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()),
                                  py::array_t<uint64_t>(off.size(), off.data()));
          },
          py::arg("terms"), py::arg("top_c"), py::arg("scoring") = "idf",
          py::arg("n_threads") = 0, py::arg("max_rank") = 0)
      .def(
          "batch_merge_sketch",
          [](const InvertedIndex& self, arr<uint32_t> terms, uint32_t top_c,
             const std::string& scoring, arr<uint32_t> sigs, unsigned n_threads,
             uint32_t max_rank, uint32_t slack) {
            auto b = terms.request(), sb = sigs.request();
            if (b.ndim != 2) throw std::invalid_argument("terms must be nq x k_s");
            if (sb.ndim != 2 || uint64_t(sb.shape[0]) != self.db_size() ||
                uint32_t(sb.shape[1]) != self.k_build())
              throw std::invalid_argument("sigs must be n x k_b");
            misifu::Scoring sc = scoring == "idf" ? misifu::Scoring::Idf
                                                  : misifu::Scoring::Count;
            std::vector<uint32_t> flat;
            std::vector<uint64_t> off;
            {
              py::gil_scoped_release rel;
              self.batch_merge_sketch(static_cast<const uint32_t*>(b.ptr),
                                      uint32_t(b.shape[0]), uint32_t(b.shape[1]),
                                      top_c, sc,
                                      static_cast<const uint32_t*>(sb.ptr),
                                      n_threads, flat, off, max_rank, slack);
            }
            return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()),
                                  py::array_t<uint64_t>(off.size(), off.data()));
          },
          py::arg("terms"), py::arg("top_c"), py::arg("scoring") = "idf",
          py::arg("sigs") = py::none(), py::arg("n_threads") = 0,
          py::arg("max_rank") = 0, py::arg("slack") = 4)
      .def(
          "batch_merge_gen",
          [](const InvertedIndex& self, arr<uint32_t> terms, uint32_t gen_r,
             uint32_t top_c, const std::string& scoring, arr<uint32_t> sigs,
             unsigned n_threads, uint32_t gen_rank) {
            auto b = terms.request(), sb = sigs.request();
            if (b.ndim != 2) throw std::invalid_argument("terms must be nq x k_s");
            if (sb.ndim != 2 || uint64_t(sb.shape[0]) != self.db_size() ||
                uint32_t(sb.shape[1]) != self.k_build())
              throw std::invalid_argument("sigs must be n x k_b");
            misifu::Scoring sc = scoring == "idf" ? misifu::Scoring::Idf
                                                  : misifu::Scoring::Count;
            std::vector<uint32_t> flat;
            std::vector<uint64_t> off;
            {
              py::gil_scoped_release rel;
              self.batch_merge_gen(static_cast<const uint32_t*>(b.ptr),
                                   uint32_t(b.shape[0]), uint32_t(b.shape[1]),
                                   gen_r, top_c, sc,
                                   static_cast<const uint32_t*>(sb.ptr),
                                   n_threads, flat, off, gen_rank);
            }
            return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()),
                                  py::array_t<uint64_t>(off.size(), off.data()));
          },
          py::arg("terms"), py::arg("gen_r"), py::arg("top_c"),
          py::arg("scoring") = "idf", py::arg("sigs") = py::none(),
          py::arg("n_threads") = 0, py::arg("gen_rank") = 0)
      .def(
          "build_external",
          [](InvertedIndex& self, const std::string& sig_path, uint64_t n,
             uint32_t k_b, uint32_t m, const std::string& tmp_dir, uint32_t cap,
             uint64_t bucket_bytes, uint64_t skip_bytes,
             const std::string& out_path, const std::string& depth_path) {
            py::gil_scoped_release rel;
            self.build_external(sig_path, n, k_b, m, tmp_dir, cap, bucket_bytes,
                                skip_bytes, out_path, depth_path);
          },
          py::arg("sig_path"), py::arg("n"), py::arg("k_b"), py::arg("m"),
          py::arg("tmp_dir"), py::arg("cap") = 0,
          py::arg("bucket_bytes") = uint64_t(1) << 30,
          py::arg("skip_bytes") = 0, py::arg("out_path") = "",
          py::arg("depth_path") = "")
      .def("save", &InvertedIndex::save, py::arg("path"))
      .def("load", &InvertedIndex::load, py::arg("path"))
      .def("load_mmap", &InvertedIndex::load_mmap, py::arg("path"))
      .def("build_strata", &InvertedIndex::build_strata, py::arg("bits"))
      .def(
          "batch_merge_strat",
          [](const InvertedIndex& self, arr<uint32_t> terms, uint32_t top_c,
             const std::string& scoring, unsigned n_threads, uint32_t slack) {
            auto b = terms.request();
            if (b.ndim != 2) throw std::invalid_argument("terms must be nq x k_s");
            misifu::Scoring sc = scoring == "idf" ? misifu::Scoring::Idf
                                                  : misifu::Scoring::Count;
            std::vector<uint32_t> flat;
            std::vector<uint64_t> off;
            {
              py::gil_scoped_release rel;
              self.batch_merge_strat(static_cast<const uint32_t*>(b.ptr),
                                     uint32_t(b.shape[0]), uint32_t(b.shape[1]),
                                     top_c, sc, n_threads, flat, off, slack);
            }
            return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()),
                                  py::array_t<uint64_t>(off.size(), off.data()));
          },
          py::arg("terms"), py::arg("top_c"), py::arg("scoring") = "idf",
          py::arg("n_threads") = 0, py::arg("slack") = 4)
      .def("list_prefix",
           [](const InvertedIndex& self, uint32_t s, uint32_t L) {
             auto v = self.list_prefix(s, L);
             return py::array_t<uint32_t>(v.size(), v.data());
           },
           py::arg("term"), py::arg("L"))
      .def("list_lengths",
           [](const InvertedIndex& self) {
             auto l = self.list_lengths();
             return py::array_t<uint64_t>(l.size(), l.data());
           })
      .def_property_readonly("db_size", &InvertedIndex::db_size)
      .def_property_readonly("vocab_size", &InvertedIndex::vocab_size)
      .def_property_readonly("k_build", &InvertedIndex::k_build)
      .def_property_readonly("postings_size", &InvertedIndex::postings_size);

  auto store = [](const arr<uint8_t>& blob, const arr<int64_t>& off) {
    const int64_t n = int64_t(off.size()) - 1;
    const int64_t* o = off.data();
    if (off.ndim() != 1 || n < 0 || o[0] != 0 || o[n] != int64_t(blob.size()))
      throw std::invalid_argument("offsets must run from 0 to len(blob)");
    for (int64_t i = 0; i < n; ++i)
      if (o[i + 1] < o[i]) throw std::invalid_argument("offsets must not decrease");
    return misifu::StringStore{blob.data(), o};
  };
  mod.def(
      "knn_strings",
      [store](arr<uint8_t> xblob, arr<int64_t> xoff, arr<uint8_t> qblob,
              arr<int64_t> qoff, uint32_t k, unsigned n_threads) {
        const auto X = store(xblob, xoff), Q = store(qblob, qoff);
        const uint64_t n = xoff.size() - 1, nq = qoff.size() - 1;
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto* ip = ids.mutable_data();
        auto* dp = dist.mutable_data();
        {
          py::gil_scoped_release rel;
          misifu::knn_strings(X, n, Q, nq, k, ip, dp, n_threads);
        }
        return py::make_tuple(ids, dist);
      },
      py::arg("xblob"), py::arg("xoff"), py::arg("qblob"), py::arg("qoff"),
      py::arg("k"), py::arg("n_threads") = 0,
      "Exact k-NN of byte strings under the edit distance; ties by smaller id.");
  mod.def(
      "verify_topk_strings",
      [store](arr<uint8_t> xblob, arr<int64_t> xoff, arr<uint8_t> qblob,
              arr<int64_t> qoff, arr<uint32_t> cand_flat, arr<uint64_t> cand_off,
              uint32_t k, unsigned n_threads) {
        const auto X = store(xblob, xoff), Q = store(qblob, qoff);
        const uint64_t n = xoff.size() - 1, nq = qoff.size() - 1;
        if (cand_off.ndim() != 1 || uint64_t(cand_off.size()) != nq + 1 ||
            cand_off.data()[nq] > uint64_t(cand_flat.size()))
          throw std::invalid_argument("cand_off must have nq+1 entries within cand_flat");
        const uint32_t* cf = cand_flat.data();
        for (uint64_t i = 0; i < uint64_t(cand_flat.size()); ++i)
          if (cf[i] >= n) throw std::invalid_argument("candidate id out of range");
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto* ip = ids.mutable_data();
        auto* dp = dist.mutable_data();
        const uint64_t* co = cand_off.data();
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_strings(X, Q, nq, cf, co, k, ip, dp, n_threads);
        }
        return py::make_tuple(ids, dist);
      },
      py::arg("xblob"), py::arg("xoff"), py::arg("qblob"), py::arg("qoff"),
      py::arg("cand_flat"), py::arg("cand_off"), py::arg("k"),
      py::arg("n_threads") = 0,
      "verify_topk for byte strings under the edit distance.");

  mod.def(
      "verify_topk",
      [](arr<float> X, arr<float> Q, arr<uint32_t> cand_flat,
         arr<uint64_t> cand_off, uint32_t k, unsigned n_threads) {
        auto xb = X.request(), qb = Q.request();
        auto cb = cand_flat.request(), ob = cand_off.request();
        if (xb.ndim != 2 || qb.ndim != 2 || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("X and Q must be 2-d with equal dim");
        uint64_t nq = qb.shape[0];
        if (ob.ndim != 1 || uint64_t(ob.shape[0]) != nq + 1)
          throw std::invalid_argument("cand_off must have nq+1 entries");
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk(static_cast<const float*>(xb.ptr),
                              uint32_t(xb.shape[1]),
                              static_cast<const float*>(qb.ptr), nq,
                              static_cast<const uint32_t*>(cb.ptr),
                              static_cast<const uint64_t*>(ob.ptr), k, ids_ptr,
                              dist_ptr, n_threads);
        }
        return py::make_tuple(ids, dist);
      },
      py::arg("X"), py::arg("Q"), py::arg("cand_flat"), py::arg("cand_off"),
      py::arg("k"), py::arg("n_threads") = 0,
      "Threaded exact top-k among per-query candidate slices");

  mod.def(
      "verify_topk_lists",
      [](arr<float> X, arr<float> Q, arr<uint32_t> postings,
         arr<uint64_t> starts, arr<uint32_t> terms, uint32_t k,
         unsigned n_threads) {
        auto xb = X.request(), qb = Q.request();
        auto pb = postings.request(), sb = starts.request(),
             tb = terms.request();
        if (xb.ndim != 2 || qb.ndim != 2 || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("X and Q must be 2-d with equal dim");
        if (tb.ndim != 2) throw std::invalid_argument("terms must be [nq, ks]");
        uint64_t nq = qb.shape[0];
        if (uint64_t(tb.shape[0]) != nq)
          throw std::invalid_argument("terms rows must equal #queries");
        uint32_t ks = uint32_t(tb.shape[1]);
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto evals = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* ev_ptr = static_cast<uint64_t*>(evals.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_lists(static_cast<const float*>(xb.ptr),
                                    uint32_t(xb.shape[1]),
                                    uint64_t(xb.shape[0]),
                                    static_cast<const float*>(qb.ptr), nq,
                                    static_cast<const uint32_t*>(pb.ptr),
                                    static_cast<const uint64_t*>(sb.ptr),
                                    static_cast<const uint32_t*>(tb.ptr), ks,
                                    k, ids_ptr, dist_ptr, ev_ptr, n_threads);
        }
        return py::make_tuple(ids, dist, evals);
      },
      py::arg("X"), py::arg("Q"), py::arg("postings"), py::arg("starts"),
      py::arg("terms"), py::arg("k"), py::arg("n_threads") = 0,
      "Fused scan-serve: walk routed posting lists from the CSR, dedupe "
      "(epoch stamps), exact top-k -- gather+unique+verify in one pass");

  mod.def(
      "verify_topk_lists_sq",
      [](arr<uint8_t> C, float lo, float scale, arr<float> X, arr<float> Q,
         arr<uint32_t> postings, arr<uint64_t> starts, arr<uint32_t> terms,
         uint32_t k, uint32_t R, unsigned n_threads) {
        auto cb = C.request(), xb = X.request(), qb = Q.request();
        auto pb = postings.request(), sb = starts.request(),
             tb = terms.request();
        if (cb.ndim != 2 || xb.ndim != 2 || qb.ndim != 2 ||
            cb.shape[1] != xb.shape[1] || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("C, X, Q must be 2-d with equal dim");
        if (cb.shape[0] != xb.shape[0])
          throw std::invalid_argument("C and X must have equal rows");
        uint64_t nq = qb.shape[0];
        uint32_t ks = uint32_t(tb.shape[1]);
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto evals = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* ev_ptr = static_cast<uint64_t*>(evals.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_lists_sq(
              static_cast<const uint8_t*>(cb.ptr), lo, scale,
              static_cast<const float*>(xb.ptr), uint32_t(xb.shape[1]),
              uint64_t(xb.shape[0]), static_cast<const float*>(qb.ptr), nq,
              static_cast<const uint32_t*>(pb.ptr),
              static_cast<const uint64_t*>(sb.ptr),
              static_cast<const uint32_t*>(tb.ptr), ks, k, R, ids_ptr,
              dist_ptr, ev_ptr, n_threads);
        }
        return py::make_tuple(ids, dist, evals);
      },
      py::arg("C"), py::arg("lo"), py::arg("scale"), py::arg("X"),
      py::arg("Q"), py::arg("postings"), py::arg("starts"), py::arg("terms"),
      py::arg("k"), py::arg("R") = 100, py::arg("n_threads") = 0,
      "SQ8-screened fused scan-serve: u8 global-affine screen keeps top-R, "
      "full-precision refine returns exact top-k of the survivors");

  mod.def(
      "verify_topk_lists_sq_lm",
      [](arr<uint8_t> CL, float lo, float scale, arr<float> X, arr<float> Q,
         arr<uint32_t> postings, arr<uint64_t> starts, arr<uint32_t> terms,
         uint32_t k, uint32_t R, unsigned n_threads) {
        auto cb = CL.request(), xb = X.request(), qb = Q.request();
        auto pb = postings.request(), sb = starts.request(),
             tb = terms.request();
        if (cb.ndim != 2 || xb.ndim != 2 || qb.ndim != 2 ||
            cb.shape[1] != xb.shape[1] || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("CL, X, Q must be 2-d with equal dim");
        if (uint64_t(cb.shape[0]) != uint64_t(pb.shape[0]))
          throw std::invalid_argument("CL rows must equal #postings");
        uint64_t nq = qb.shape[0];
        uint32_t ks = uint32_t(tb.shape[1]);
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto evals = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* ev_ptr = static_cast<uint64_t*>(evals.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_lists_sq_lm(
              static_cast<const uint8_t*>(cb.ptr), lo, scale,
              static_cast<const float*>(xb.ptr), uint32_t(xb.shape[1]),
              uint64_t(xb.shape[0]), static_cast<const float*>(qb.ptr), nq,
              static_cast<const uint32_t*>(pb.ptr),
              static_cast<const uint64_t*>(sb.ptr),
              static_cast<const uint32_t*>(tb.ptr), ks, k, R, ids_ptr,
              dist_ptr, ev_ptr, n_threads);
        }
        return py::make_tuple(ids, dist, evals);
      },
      py::arg("CL"), py::arg("lo"), py::arg("scale"), py::arg("X"),
      py::arg("Q"), py::arg("postings"), py::arg("starts"), py::arg("terms"),
      py::arg("k"), py::arg("R") = 100, py::arg("n_threads") = 0,
      "List-major SQ8 streaming scan-serve: CL[i] is the u8 code of "
      "postings[i]; each touched list is screened as a sequential stream, "
      "keep top-R (deduped at heap entry), f32 refine returns the exact top-k");

  mod.def(
      "pack_sq4",
      [](arr<uint8_t> C) {
        auto cb = C.request();
        if (cb.ndim != 2) throw std::invalid_argument("C must be 2-d");
        const uint64_t n = cb.shape[0];
        const uint32_t dim = uint32_t(cb.shape[1]);
        const uint32_t bpr = misifu::sq4_bytes(dim);
        auto out = py::array_t<uint8_t>({n, uint64_t(bpr)});
        misifu::pack_sq4(static_cast<const uint8_t*>(cb.ptr), dim, n,
                         static_cast<uint8_t*>(out.request().ptr));
        return out;
      },
      py::arg("C"),
      "Pack u8 codes (values 0..15, n x dim) into the 4-bit list-major "
      "record layout of verify_topk_lists_sq4_lm (n x sq4_bytes(dim))");
  mod.def("sq4_bytes", &misifu::sq4_bytes, py::arg("dim"));

  mod.def(
      "verify_topk_lists_sq4_lm",
      [](arr<uint8_t> CL4, arr<float> lo, arr<float> scale, arr<float> X,
         arr<float> Q, arr<uint32_t> postings, arr<uint64_t> starts,
         arr<uint32_t> terms, uint32_t k, uint32_t R, unsigned n_threads) {
        auto cb = CL4.request(), xb = X.request(), qb = Q.request();
        auto lb = lo.request(), scb = scale.request();
        auto pb = postings.request(), sb = starts.request(),
             tb = terms.request();
        if (xb.ndim != 2 || qb.ndim != 2 || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("X, Q must be 2-d with equal dim");
        const uint32_t dim = uint32_t(xb.shape[1]);
        if (cb.ndim != 2 || uint32_t(cb.shape[1]) != misifu::sq4_bytes(dim))
          throw std::invalid_argument("CL4 must be n_rec x sq4_bytes(dim)");
        if (uint64_t(cb.shape[0]) != uint64_t(pb.shape[0]))
          throw std::invalid_argument("CL4 rows must equal #postings");
        if (lb.shape[0] != dim || scb.shape[0] != dim)
          throw std::invalid_argument("lo, scale must have dim entries");
        uint64_t nq = qb.shape[0];
        uint32_t ks = uint32_t(tb.shape[1]);
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto evals = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* ev_ptr = static_cast<uint64_t*>(evals.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_lists_sq4_lm(
              static_cast<const uint8_t*>(cb.ptr),
              static_cast<const float*>(lb.ptr),
              static_cast<const float*>(scb.ptr),
              static_cast<const float*>(xb.ptr), dim, uint64_t(xb.shape[0]),
              static_cast<const float*>(qb.ptr), nq,
              static_cast<const uint32_t*>(pb.ptr),
              static_cast<const uint64_t*>(sb.ptr),
              static_cast<const uint32_t*>(tb.ptr), ks, k, R, ids_ptr,
              dist_ptr, ev_ptr, n_threads);
        }
        return py::make_tuple(ids, dist, evals);
      },
      py::arg("CL4"), py::arg("lo"), py::arg("scale"), py::arg("X"),
      py::arg("Q"), py::arg("postings"), py::arg("starts"), py::arg("terms"),
      py::arg("k"), py::arg("R") = 100, py::arg("n_threads") = 0,
      "List-major packed 4-bit streaming scan-serve (per-dimension affine "
      "codes, pack_sq4 layout): symmetric integer SSD screen keep top-R, "
      "f32 refine returns the exact top-k");

  mod.def(
      "pack_stream",
      [](arr<float> X, uint32_t code_dim, arr<uint32_t> postings, arr<float> lo,
         arr<float> scale, float step2, bool want_bias, unsigned n_threads) {
        auto xb = X.request(), pb = postings.request();
        auto lb = lo.request(), sb = scale.request();
        if (xb.ndim != 2) throw std::invalid_argument("X must be 2-d");
        const uint32_t xdim = uint32_t(xb.shape[1]);
        const uint32_t cd = code_dim ? code_dim : xdim;
        if (cd > xdim) throw std::invalid_argument("code_dim exceeds X's dim");
        if (lb.shape[0] != cd || sb.shape[0] != cd)
          throw std::invalid_argument("lo, scale must have code_dim entries");
        const uint64_t nrec = uint64_t(pb.shape[0]);
        auto out = py::array_t<uint8_t>({nrec, uint64_t(misifu::sq4_bytes(cd))});
        auto bias = py::array_t<uint32_t>(want_bias ? nrec : 0);
        // resolve every buffer BEFORE dropping the GIL: request() touches
        // Python objects
        auto* out_ptr = static_cast<uint8_t*>(out.request().ptr);
        auto* bias_ptr = want_bias ? static_cast<uint32_t*>(bias.request().ptr)
                                   : nullptr;
        const auto* x_ptr = static_cast<const float*>(xb.ptr);
        const auto* p_ptr = static_cast<const uint32_t*>(pb.ptr);
        const auto* lo_ptr = static_cast<const float*>(lb.ptr);
        const auto* sc_ptr = static_cast<const float*>(sb.ptr);
        {
          py::gil_scoped_release nogil;
          misifu::pack_stream(x_ptr, xdim, cd, p_ptr, nrec, lo_ptr, sc_ptr,
                              step2, out_ptr, bias_ptr, n_threads);
        }
        return py::make_tuple(out, bias);
      },
      py::arg("X"), py::arg("code_dim"), py::arg("postings"), py::arg("lo"),
      py::arg("scale"), py::arg("step2") = 1.0f, py::arg("bias") = false,
      py::arg("n_threads") = 0,
      "Build the list-major 4-bit stream for `postings` in one parallel pass "
      "(gather, quantize, pack), optionally with the per-record MIPS bias "
      "X[id][code_dim]^2 / step2. Returns (codes, bias).");

  mod.def(
      "verify_topk_lists_sq4_lm_segs",
      [](arr<uint8_t> CL4, arr<float> lo, arr<float> scale, arr<float> X,
         arr<float> Q, arr<uint32_t> postings, arr<uint64_t> segs,
         uint32_t k, uint32_t R, unsigned n_threads,
         std::optional<arr<uint32_t>> bias, uint32_t code_dim,
         std::optional<arr<uint8_t>> C8, float lo8, float scale8,
         uint32_t R2, uint64_t max_cand) {
        auto cb = CL4.request(), xb = X.request(), qb = Q.request();
        auto lb = lo.request(), scb = scale.request();
        auto pb = postings.request(), gb = segs.request();
        if (xb.ndim != 2 || qb.ndim != 2 || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("X, Q must be 2-d with equal dim");
        const uint32_t xdim = uint32_t(xb.shape[1]);
        // code_dim < xdim: the trailing coordinates of X are exact-only
        // (the sphere augmentation of a MIPS reduction), carried in the
        // screen by `bias` instead of being quantized.
        const uint32_t dim = code_dim ? code_dim : xdim;
        if (dim > xdim) throw std::invalid_argument("code_dim exceeds X's dim");
        if (cb.ndim != 2 || uint32_t(cb.shape[1]) != misifu::sq4_bytes(dim))
          throw std::invalid_argument("CL4 must be n_rec x sq4_bytes(code_dim)");
        if (uint64_t(cb.shape[0]) != uint64_t(pb.shape[0]))
          throw std::invalid_argument("CL4 rows must equal #postings");
        if (lb.shape[0] != dim || scb.shape[0] != dim)
          throw std::invalid_argument("lo, scale must have code_dim entries");
        const uint32_t* bias_ptr = nullptr;
        if (bias) {
          auto bb = bias->request();
          if (uint64_t(bb.shape[0]) != uint64_t(pb.shape[0]))
            throw std::invalid_argument("bias must have one entry per posting");
          bias_ptr = static_cast<const uint32_t*>(bb.ptr);
        }
        // object-major 8-bit codes for the optional middle stage; resolved
        // here, with the GIL still held (a .request() inside the release
        // below is a segfault waiting to happen)
        const uint8_t* c8_ptr = nullptr;
        if (C8) {
          auto c8b = C8->request();
          if (c8b.ndim != 2 || uint32_t(c8b.shape[1]) != dim)
            throw std::invalid_argument("C8 must be n_objects x code_dim");
          if (uint64_t(c8b.shape[0]) != uint64_t(xb.shape[0]))
            throw std::invalid_argument("C8 must have one row per object");
          c8_ptr = static_cast<const uint8_t*>(c8b.ptr);
        }
        uint64_t nq = qb.shape[0];
        if (gb.ndim != 3 || uint64_t(gb.shape[0]) != nq || gb.shape[2] != 2)
          throw std::invalid_argument("segs must be nq x ks x 2");
        uint32_t ks = uint32_t(gb.shape[1]);
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto evals = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* ev_ptr = static_cast<uint64_t*>(evals.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_lists_sq4_lm_segs(
              static_cast<const uint8_t*>(cb.ptr),
              static_cast<const float*>(lb.ptr),
              static_cast<const float*>(scb.ptr),
              static_cast<const float*>(xb.ptr), dim, uint64_t(xb.shape[0]),
              static_cast<const float*>(qb.ptr), nq,
              static_cast<const uint32_t*>(pb.ptr),
              static_cast<const uint64_t*>(gb.ptr), ks, k, R, ids_ptr,
              dist_ptr, ev_ptr, n_threads, bias_ptr, xdim, c8_ptr, lo8,
              scale8, R2, max_cand);
        }
        return py::make_tuple(ids, dist, evals);
      },
      py::arg("CL4"), py::arg("lo"), py::arg("scale"), py::arg("X"),
      py::arg("Q"), py::arg("postings"), py::arg("segs"), py::arg("k"),
      py::arg("R") = 100, py::arg("n_threads") = 0,
      py::arg("bias") = py::none(), py::arg("code_dim") = 0,
      py::arg("C8") = py::none(), py::arg("lo8") = 0.f,
      py::arg("scale8") = 1.f, py::arg("R2") = 0,
      py::arg("max_cand") = 0,
      "Segment form of verify_topk_lists_sq4_lm: segs[q, t] = (start, end) "
      "record range of the t-th segment of query q (rank prefixes of "
      "rank-ordered lists; empty segments allowed). Optional `bias` adds a "
      "per-record constant to the screen's integer SSD and `code_dim` codes "
      "only the leading dimensions of X (the rest stay exact, for the "
      "query-independent term of a MIPS sphere augmentation). Optional `C8` "
      "(n_objects x code_dim, global affine lo8/scale8) interposes an 8-bit "
      "re-rank between the screen and the exact refine, cutting the f32 "
      "gathers from R to R2 -- worth it when C8 is on faster storage than X.");

  mod.def(
      "serve_stream_sq4_segs",
      [](const std::string& cl_path, uint64_t cl_hdr,
         const std::string& obj_path, uint64_t obj_hdr,
         const std::string& x_path, uint64_t x_hdr, arr<float> lo,
         arr<float> scale, uint32_t dim, arr<float> Q, arr<uint64_t> segs,
         uint32_t k, uint32_t R, uint64_t max_seg, uint64_t n_objects,
         unsigned n_threads, uint64_t max_cand) {
        auto qb = Q.request(), gb = segs.request();
        auto lb = lo.request(), scb = scale.request();
        if (qb.ndim != 2 || uint32_t(qb.shape[1]) != dim)
          throw std::invalid_argument("Q must be [nq, dim]");
        if (lb.shape[0] != dim || scb.shape[0] != dim)
          throw std::invalid_argument("lo, scale must have dim entries");
        uint64_t nq = qb.shape[0];
        if (gb.ndim != 3 || uint64_t(gb.shape[0]) != nq || gb.shape[2] != 2)
          throw std::invalid_argument("segs must be nq x ks x 2");
        uint32_t ks = uint32_t(gb.shape[1]);
        int fdc = open(cl_path.c_str(), O_RDONLY);
        int fdo = open(obj_path.c_str(), O_RDONLY);
        int fdx = open(x_path.c_str(), O_RDONLY);
        if (fdc < 0 || fdo < 0 || fdx < 0) {
          if (fdc >= 0) close(fdc);
          if (fdo >= 0) close(fdo);
          if (fdx >= 0) close(fdx);
          throw std::runtime_error("open failed");
        }
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto io = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* io_ptr = static_cast<uint64_t*>(io.request().ptr);
        const auto* q_ptr = static_cast<const float*>(qb.ptr);
        const auto* g_ptr = static_cast<const uint64_t*>(gb.ptr);
        const auto* l_ptr = static_cast<const float*>(lb.ptr);
        const auto* s_ptr = static_cast<const float*>(scb.ptr);
        {
          py::gil_scoped_release rel;
          misifu::serve_stream_sq4_segs(fdc, cl_hdr, fdo, obj_hdr, fdx, x_hdr,
                                        l_ptr, s_ptr, dim, q_ptr, nq, g_ptr,
                                        ks, k, R, max_seg, n_objects, ids_ptr,
                                        dist_ptr, io_ptr, n_threads, max_cand);
        }
        close(fdc);
        close(fdo);
        close(fdx);
        return py::make_tuple(ids, dist, io);
      },
      py::arg("cl_path"), py::arg("cl_hdr"), py::arg("obj_path"),
      py::arg("obj_hdr"), py::arg("x_path"), py::arg("x_hdr"), py::arg("lo"),
      py::arg("scale"), py::arg("dim"), py::arg("Q"), py::arg("segs"),
      py::arg("k"), py::arg("R") = 100, py::arg("max_seg") = 0,
      py::arg("n_objects") = 0, py::arg("n_threads") = 0,
      py::arg("max_cand") = 0,
      "Explicit-pread serving over the SAME rank-ordered SQ4 list-major "
      "stream verify_topk_lists_sq4_lm_segs maps: counted preads of each "
      "segment's codes and ids into thread-local buffers, int screen keep-R, "
      "f32 refine by pread in id order. Returns (ids, dist, io_bytes per "
      "query).");

  mod.def(
      "serve_blocks_sq",
      [](const std::string& blocks_path, arr<uint64_t> starts,
         uint64_t max_list, const std::string& x_path, uint64_t x_hdr,
         float lo, float scale, uint32_t dim, arr<float> Q,
         arr<uint32_t> terms, uint32_t k, uint32_t R, uint64_t n_objects,
         unsigned n_threads, uint64_t max_cand) {
        auto qb = Q.request(), tb = terms.request(), sb = starts.request();
        if (qb.ndim != 2 || uint32_t(qb.shape[1]) != dim)
          throw std::invalid_argument("Q must be [nq, dim]");
        uint64_t nq = qb.shape[0];
        uint32_t ks = uint32_t(tb.shape[1]);
        int fdb = open(blocks_path.c_str(), O_RDONLY);
        if (fdb < 0) throw std::runtime_error("cannot open " + blocks_path);
        int fdx = open(x_path.c_str(), O_RDONLY);
        if (fdx < 0) {
          close(fdb);
          throw std::runtime_error("cannot open " + x_path);
        }
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto io = py::array_t<uint64_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* io_ptr = static_cast<uint64_t*>(io.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::serve_blocks_sq(fdb,
                                  static_cast<const uint64_t*>(sb.ptr),
                                  max_list, fdx, x_hdr, lo, scale, dim,
                                  static_cast<const float*>(qb.ptr), nq,
                                  static_cast<const uint32_t*>(tb.ptr), ks,
                                  k, R, ids_ptr, dist_ptr, io_ptr,
                                  n_objects, n_threads, max_cand);
        }
        close(fdb);
        close(fdx);
        return py::make_tuple(ids, dist, io);
      },
      py::arg("blocks_path"), py::arg("starts"), py::arg("max_list"),
      py::arg("x_path"), py::arg("x_hdr"), py::arg("lo"), py::arg("scale"),
      py::arg("dim"), py::arg("Q"), py::arg("terms"), py::arg("k"),
      py::arg("R") = 100, py::arg("n_objects") = 0, py::arg("n_threads") = 0,
      py::arg("max_cand") = 0,
      "Disk serving over posting-ordered SQ8 leaf blocks: sequential "
      "pread per touched list, int screen keep-R, f32 refine preads; "
      "returns (ids, dist, io_bytes per query). max_cand > 0 sizes the "
      "dedupe scratch by candidates per query instead of by n.");

  mod.def(
      "verify_topk_pruned",
      [](arr<float> X, arr<float> Q, arr<uint32_t> cand_flat, arr<float> cand_lb,
         arr<uint64_t> cand_off, uint32_t k, unsigned n_threads) {
        auto xb = X.request(), qb = Q.request();
        auto cb = cand_flat.request(), lbb = cand_lb.request(),
             ob = cand_off.request();
        if (xb.ndim != 2 || qb.ndim != 2 || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("X and Q must be 2-d with equal dim");
        if (lbb.shape[0] != cb.shape[0])
          throw std::invalid_argument("cand_lb must align with cand_flat");
        uint64_t nq = qb.shape[0];
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto evals = py::array_t<uint32_t>(nq);
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        auto* ev_ptr = static_cast<uint32_t*>(evals.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::verify_topk_pruned(static_cast<const float*>(xb.ptr),
                                     uint32_t(xb.shape[1]),
                                     static_cast<const float*>(qb.ptr), nq,
                                     static_cast<const uint32_t*>(cb.ptr),
                                     static_cast<const float*>(lbb.ptr),
                                     static_cast<const uint64_t*>(ob.ptr), k,
                                     ids_ptr, dist_ptr, ev_ptr, n_threads);
        }
        return py::make_tuple(ids, dist, evals);
      },
      py::arg("X"), py::arg("Q"), py::arg("cand_flat"), py::arg("cand_lb"),
      py::arg("cand_off"), py::arg("k"), py::arg("n_threads") = 0,
      "LB-pruned exact top-k among per-query candidate slices");

  mod.def(
      "knn",
      [](arr<float> base, arr<float> queries, uint32_t k, unsigned n_threads) {
        auto bb = base.request(), qb = queries.request();
        if (bb.ndim != 2 || qb.ndim != 2 || bb.shape[1] != qb.shape[1])
          throw std::invalid_argument("base and queries must be 2-d with equal dim");
        uint64_t nb = bb.shape[0], nq = qb.shape[0];
        uint32_t dim = uint32_t(bb.shape[1]);
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::knn_l2(static_cast<const float*>(bb.ptr), nb,
                         static_cast<const float*>(qb.ptr), nq, dim, k,
                         ids_ptr, dist_ptr, n_threads);
        }
        return py::make_tuple(ids, dist);
      },
      py::arg("base"), py::arg("queries"), py::arg("k"), py::arg("n_threads") = 0,
      "Exact kNN (squared L2) of queries among base rows; ground truth / brute inner");
  mod.def(
      "invert_routing",
      [](arr<uint32_t> terms, uint32_t m, unsigned n_threads) {
        auto tb = terms.request();
        if (tb.ndim != 2) throw std::invalid_argument("terms must be nq x ks");
        const uint64_t nq = tb.shape[0];
        const uint32_t ks = uint32_t(tb.shape[1]);
        auto off = py::array_t<uint64_t>(uint64_t(m) + 1);
        auto lq = py::array_t<uint32_t>(nq * ks);
        auto* off_ptr = static_cast<uint64_t*>(off.request().ptr);
        auto* lq_ptr = static_cast<uint32_t*>(lq.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::invert_routing(static_cast<const uint32_t*>(tb.ptr), nq, ks, m,
                                 off_ptr, lq_ptr, n_threads);
        }
        return py::make_tuple(off, lq);
      },
      py::arg("terms"), py::arg("m"), py::arg("n_threads") = 0,
      "Invert a batch's routing: terms[nq, ks] (sample-point ids per query) "
      "-> CSR (list_off[m + 1], list_q[nq * ks]): the queries that selected "
      "each list, ascending. Input of verify_topk_lists_sq4_batch.");
  mod.def(
      "invert_routing_csr",
      [](arr<uint32_t> terms_flat, arr<uint64_t> q_off, uint32_t m, unsigned n_threads) {
        auto tb = terms_flat.request(), ob = q_off.request();
        if (tb.ndim != 1 || ob.ndim != 1 || ob.shape[0] < 1)
          throw std::invalid_argument("terms_flat must be 1-d, q_off 1-d with nq + 1 entries");
        const uint64_t nq = uint64_t(ob.shape[0]) - 1;
        const auto* off_in = static_cast<const uint64_t*>(ob.ptr);
        if (off_in[0] != 0 || off_in[nq] != uint64_t(tb.shape[0]))
          throw std::invalid_argument("q_off must start at 0 and end at len(terms_flat)");
        auto off = py::array_t<uint64_t>(uint64_t(m) + 1);
        auto lq = py::array_t<uint32_t>(uint64_t(tb.shape[0]));
        auto* off_ptr = static_cast<uint64_t*>(off.request().ptr);
        auto* lq_ptr = static_cast<uint32_t*>(lq.request().ptr);
        {
          py::gil_scoped_release rel;
          misifu::invert_routing_csr(static_cast<const uint32_t*>(tb.ptr), off_in, nq, m,
                                     off_ptr, lq_ptr, n_threads);
        }
        return py::make_tuple(off, lq);
      },
      py::arg("terms_flat"), py::arg("q_off"), py::arg("m"), py::arg("n_threads") = 0,
      "invert_routing for a ragged routing (a depth per query): query q's "
      "list ids are terms_flat[q_off[q]:q_off[q + 1]]. Same CSR output; no "
      "dummy list, no padding cost.");

  mod.def(
      "verify_topk_lists_sq4_batch",
      [](arr<uint8_t> CL4, arr<float> lo, arr<float> scale, arr<float> X,
         arr<float> Q, arr<uint32_t> postings, arr<uint64_t> list_segs,
         arr<uint64_t> list_off, arr<uint32_t> list_q, uint32_t k, uint32_t R,
         uint32_t heap_factor, unsigned n_threads,
         std::optional<arr<uint8_t>> C8, float lo8, float scale8, uint32_t R2) {
        auto cb = CL4.request(), xb = X.request(), qb = Q.request();
        auto lb = lo.request(), scb = scale.request();
        auto pb = postings.request(), sb = list_segs.request();
        auto ob = list_off.request(), lqb = list_q.request();
        if (xb.ndim != 2 || qb.ndim != 2 || xb.shape[1] != qb.shape[1])
          throw std::invalid_argument("X, Q must be 2-d with equal dim");
        const uint32_t dim = uint32_t(xb.shape[1]);
        if (lb.shape[0] != dim || scb.shape[0] != dim)
          throw std::invalid_argument("lo, scale must have dim entries");
        if (sb.ndim != 2 || sb.shape[1] != 2) throw std::invalid_argument("list_segs must be m x 2");
        const uint32_t m = uint32_t(sb.shape[0]);
        if (uint64_t(ob.shape[0]) != uint64_t(m) + 1) throw std::invalid_argument("list_off must have m + 1 entries");
        const uint64_t nq = qb.shape[0];
        if (cb.ndim != 2 || uint32_t(cb.shape[1]) != misifu::sq4_bytes(dim))
          throw std::invalid_argument("CL4 must be records x sq4_bytes(dim)");
        const uint8_t* c8_ptr = nullptr;
        if (C8) {
          auto c8b = C8->request();
          if (c8b.ndim != 2 || uint32_t(c8b.shape[1]) != dim || uint64_t(c8b.shape[0]) != uint64_t(xb.shape[0]))
            throw std::invalid_argument("C8 must be n x dim");
          c8_ptr = static_cast<const uint8_t*>(c8b.ptr);
        }
        auto ids = py::array_t<uint32_t>({nq, uint64_t(k)});
        auto dist = py::array_t<float>({nq, uint64_t(k)});
        auto* ids_ptr = static_cast<uint32_t*>(ids.request().ptr);
        auto* dist_ptr = static_cast<float*>(dist.request().ptr);
        uint64_t screened;
        {
          py::gil_scoped_release rel;
          screened = misifu::verify_topk_lists_sq4_batch(
              static_cast<const uint8_t*>(cb.ptr), static_cast<const float*>(lb.ptr),
              static_cast<const float*>(scb.ptr), static_cast<const float*>(xb.ptr), dim,
              static_cast<const float*>(qb.ptr), nq, static_cast<const uint32_t*>(pb.ptr),
              static_cast<const uint64_t*>(sb.ptr), static_cast<const uint64_t*>(ob.ptr),
              static_cast<const uint32_t*>(lqb.ptr), m, k, R, heap_factor,
              ids_ptr, dist_ptr, n_threads, c8_ptr, lo8, scale8, R2);
        }
        return py::make_tuple(ids, dist, screened);
      },
      py::arg("CL4"), py::arg("lo"), py::arg("scale"), py::arg("X"), py::arg("Q"),
      py::arg("postings"), py::arg("list_segs"), py::arg("list_off"), py::arg("list_q"),
      py::arg("k"), py::arg("R") = 100, py::arg("heap_factor") = 8, py::arg("n_threads") = 0,
      py::arg("C8") = py::none(), py::arg("lo8") = 0.f, py::arg("scale8") = 1.f, py::arg("R2") = 0,
      "Bulk form of verify_topk_lists_sq4_lm_segs: the batch's lists are "
      "scanned once each (lists outer, id order) against every query that "
      "selected them (list_off / list_q from invert_routing; list_segs[t] = "
      "the record range of list t). Per-query keep heaps of R * heap_factor "
      "records collapse to the R best distinct objects before the exact "
      "refine; heap_factor = b reproduces the per-query kernel exactly. "
      "Returns (ids, dist, records screened).");

  // ---- coverage lists + rescoring (rescore.hpp) ----
  const auto hsp = [](auto X, uint64_t n_all, auto S, uint64_t m, uint64_t first, arr<uint32_t> ids, unsigned T) {
    if (ids.ndim() != 2) throw std::invalid_argument("ids must be n x K");
    const uint64_t n = ids.shape(0), K = ids.shape(1);
    if (K > 65535 || first + n > n_all) throw std::invalid_argument("K too large or rows out of range");
    for (uint64_t i = 0; i < n * K; ++i) if (ids.data()[i] >= m) throw std::invalid_argument("sample position out of range");
    auto out = py::array_t<uint32_t>({n, K}); auto deg = py::array_t<uint16_t>(n);
    auto* op = out.mutable_data(); auto* gp = deg.mutable_data();
    std::fill(op, op + n * K, 0u);
    { py::gil_scoped_release rel; misifu::hsp_select(X, first, S, ids.data(), n, uint32_t(K), op, gp, T); }
    return py::make_tuple(out, deg);
  };
  mod.def("hsp_select", [hsp](arr<float> X, arr<float> S, uint64_t first, arr<uint32_t> ids, unsigned T) {
    if (S.ndim() != 2 || X.ndim() != 2 || X.shape(1) != S.shape(1)) throw std::invalid_argument("X and S must be 2-d with equal dim");
    return hsp(misifu::VecSet{X.data(), uint32_t(X.shape(1))}, X.shape(0), misifu::VecSet{S.data(), uint32_t(S.shape(1))}, S.shape(0), first, ids, T);
  }, py::arg("X"), py::arg("S"), py::arg("first"), py::arg("ids"), py::arg("n_threads") = 0,
     "HSP subset of the sample points ids[i] of object first + i. Returns (n x K picks, zero padded; degree).");
  mod.def("hsp_select_strings", [hsp](arr<uint8_t> xb, arr<int64_t> xo, arr<uint8_t> sb, arr<int64_t> so, uint64_t first, arr<uint32_t> ids, unsigned T) {
    return hsp(misifu::StrSet{{xb.data(), xo.data()}}, xo.size() - 1, misifu::StrSet{{sb.data(), so.data()}}, so.size() - 1, first, ids, T);
  }, py::arg("xblob"), py::arg("xoff"), py::arg("sblob"), py::arg("soff"), py::arg("first"), py::arg("ids"), py::arg("n_threads") = 0);
  mod.def("batch_rescore", [](const InvertedIndex& ix, arr<uint64_t> foff, arr<uint32_t> fwd, arr<uint32_t> terms, uint32_t k_s,
                              uint32_t C, uint64_t C1, bool rescore, bool normalize, unsigned T) {
    if (terms.ndim() != 2 || foff.ndim() != 1 || uint64_t(foff.size()) != ix.db_size() + 1 || foff.data()[ix.db_size()] != uint64_t(fwd.size()))
      throw std::invalid_argument("terms must be nq x kr, and foff/fwd the signatures of all n objects");
    std::vector<uint32_t> flat; std::vector<uint64_t> off; double ns[3];
    { py::gil_scoped_release rel;
      misifu::batch_rescore(ix, ix.offsets_data(), ix.ids_data(), foff.data(), fwd.data(), terms.data(), terms.shape(0),
                            uint32_t(terms.shape(1)), {k_s, C, C1, rescore, normalize}, T, flat, off, ns); }
    return py::make_tuple(py::array_t<uint32_t>(flat.size(), flat.data()), py::array_t<uint64_t>(off.size(), off.data()),
                          py::make_tuple(ns[0], ns[1], ns[2]));
  }, py::arg("index"), py::arg("foff"), py::arg("fwd"), py::arg("terms"), py::arg("k_s"), py::arg("C"), py::arg("C1") = 0,
     py::arg("rescore") = true, py::arg("normalize") = true, py::arg("n_threads") = 0);
  mod.def("verify_topk_lanes", [](arr<float> X, arr<float> Q, arr<uint32_t> cf, arr<uint64_t> co, uint32_t k, unsigned T) {
    if (X.ndim() != 2 || Q.ndim() != 2 || X.shape(1) != Q.shape(1) || co.size() != Q.shape(0) + 1) throw std::invalid_argument("bad shapes");
    const uint64_t nq = Q.shape(0);
    auto ids = py::array_t<uint32_t>({nq, uint64_t(k)}); auto d = py::array_t<float>({nq, uint64_t(k)});
    auto* ip = ids.mutable_data(); auto* dp = d.mutable_data();
    { py::gil_scoped_release rel; misifu::verify_topk_lanes(X.data(), uint32_t(X.shape(1)), Q.data(), nq, cf.data(), co.data(), k, ip, dp, T); }
    return py::make_tuple(ids, d);
  }, py::arg("X"), py::arg("Q"), py::arg("cand_flat"), py::arg("cand_off"), py::arg("k"), py::arg("n_threads") = 0);
}
