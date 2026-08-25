#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "misifu/brute.hpp"
#include "misifu/inverted_index.hpp"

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
             unsigned n_threads) {
            auto b = sig.request();
            if (b.ndim != 2) throw std::invalid_argument("signatures must be n x k_b");
            uint64_t n = b.shape[0];
            uint32_t k_b = uint32_t(b.shape[1]);
            py::gil_scoped_release rel;
            self.build(static_cast<const uint32_t*>(b.ptr), n, k_b, m, cap, n_threads);
          },
          py::arg("signatures"), py::arg("m"), py::arg("cap") = 0,
          py::arg("n_threads") = 0)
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
             const std::string& out_path) {
            py::gil_scoped_release rel;
            self.build_external(sig_path, n, k_b, m, tmp_dir, cap, bucket_bytes,
                                skip_bytes, out_path);
          },
          py::arg("sig_path"), py::arg("n"), py::arg("k_b"), py::arg("m"),
          py::arg("tmp_dir"), py::arg("cap") = 0,
          py::arg("bucket_bytes") = uint64_t(1) << 30,
          py::arg("skip_bytes") = 0, py::arg("out_path") = "")
      .def("save", &InvertedIndex::save, py::arg("path"))
      .def("load", &InvertedIndex::load, py::arg("path"))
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
}
