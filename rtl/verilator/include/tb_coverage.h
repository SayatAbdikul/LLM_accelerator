// Coverage dump support for the native benches (`make coverage`).
//
// Model-independent on purpose: testbench.h pulls in Vtaccel_top.h, so the
// benches of other tops (test_decode, test_fetch, ...) include only this file.
//
// Why this exists. A Verilated model built with --coverage registers a pointer
// to each of its counters with the context's coverage registry when it is
// constructed, and nothing removes those entries when it is destroyed. The
// benches construct and destroy one model per test, so
//   * dumping at process exit writes nothing useful (the models are gone), and
//   * any later write() walks dangling pointers into the destroyed models.
// The data therefore has to be written, and the registry cleared, while the
// model is still alive: immediately before it is destroyed.
//
// How to use it at a model teardown site (all of it compiles to nothing when
// the build has no coverage, VM_COVERAGE=0):
//   * owning pointer:   tbcov::ModelPtr<Vfoo> dut = tbcov::make_model<Vfoo>();
//   * model as a member or local:   Vfoo dut;
//                                   tbcov::ModelScope cov_scope;  // AFTER dut
//   * new/delete:       tbcov::model_created();  ...
//                       tbcov::model_destroying(); delete dut;
//
// Do NOT implement this as a user-declared destructor of a harness that is
// returned by value: that suppresses the implicit move constructor (the copy
// constructor is already deleted by the unique_ptr member), so
// test_addr_raw_hazard's `make_harness()` stops compiling, and a defaulted
// move would flush from the moved-from temporary and drop the live model's
// coverage. ModelPtr ties the flush to the deletion of the model itself.
//
// Output: ONE file per process, $TACCEL_COV_DIR/cov_<pid>.dat, written at
// exit. The counts of every model lifetime are summed in memory (a bench such
// as `test_sfu --ln-vectors` builds 513 models, and one raw dump of taccel_top
// is several MB). Verilator has no API to read the counters back, so each
// flush writes a scratch file, folds its `C '<point>' <count>` lines into the
// totals and deletes it. Merge the per-process files with
// `verilator_coverage --write`. If TACCEL_COV_DIR is unset the data is
// discarded (said once on stderr) but the registry is still cleared.
//
// Limitation: the registry is per context and all benches use the default
// context, so clearing it for one model also unregisters any other model that
// is alive at that moment; what such a survivor covers afterwards is not
// recorded. That is reported once on stderr if it ever happens.

#pragma once

#include "verilated.h"

#include <memory>

#if VM_COVERAGE
#include "verilated_cov.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#endif

namespace tbcov {

#if VM_COVERAGE
inline int& live_models() {
    static int n = 0;
    return n;
}

// Sums the counts of all model lifetimes of this process; writes them once,
// in its destructor (static storage: runs at normal exit and at std::exit).
class Accumulator {
public:
    static Accumulator& get() {
        static Accumulator a;
        return a;
    }
    // Set by the destructor: a model that is flushed even later (one with
    // static storage duration) must not touch the destroyed map.
    static bool& finished() {
        static bool f = false;
        return f;
    }

    void flush(VerilatedCovContext* covp) {
        if (m_dir.empty()) {
            if (!m_warned) std::fprintf(stderr, "tb_coverage: TACCEL_COV_DIR is not set; coverage data discarded\n");
            m_warned = true;
            return;
        }
        const std::string scratch = m_stem + ".tmp";
        covp->write(scratch);  // fatal inside Verilator if the directory is not writable
        add_file(scratch);
        std::remove(scratch.c_str());
    }

    ~Accumulator() {
        finished() = true;
        if (m_dir.empty() || m_flushes == 0) return;
        const std::string name = m_stem + ".dat";
        std::ofstream os{name};
        os << "# SystemC::Coverage-3\n";
        for (const auto& kv : m_counts) os << kv.first << ' ' << kv.second << '\n';
        os.close();
        if (!os) std::fprintf(stderr, "tb_coverage: ERROR: cannot write %s\n", name.c_str());
    }

private:
    Accumulator() {
        const char* const dir = std::getenv("TACCEL_COV_DIR");
        if (dir && *dir) {
            m_dir = dir;
            m_stem = m_dir + "/cov_" + std::to_string(static_cast<long>(getpid()));
        }
    }

    // Every data line is  C '<keys>' <count>  ; the quoted part is the point.
    void add_file(const std::string& name) {
        std::ifstream is{name};
        std::string line;
        while (std::getline(is, line)) {
            if (line.compare(0, 3, "C '") != 0) continue;
            const std::string::size_type end = line.rfind("' ");
            if (end == std::string::npos) continue;
            m_counts[line.substr(0, end + 1)] += std::strtoull(line.c_str() + end + 2, nullptr, 10);
        }
        ++m_flushes;
    }

    std::string m_dir;
    std::string m_stem;
    std::map<std::string, uint64_t> m_counts;  // ordered: deterministic output
    unsigned long m_flushes = 0;
    bool m_warned = false;
};
#endif

// Call once a model has been constructed.
inline void model_created() {
#if VM_COVERAGE
    ++live_models();
#endif
}

// Call immediately BEFORE a model is destroyed (it must still be alive).
inline void model_destroying() {
#if VM_COVERAGE
    static bool warned_live = false;
    int& live = live_models();
    if (live > 1 && !warned_live) {
        warned_live = true;
        std::fprintf(stderr,
                     "tb_coverage: WARNING: %d models alive at a coverage flush; what the "
                     "surviving models cover from here on is NOT recorded\n", live);
    }
    if (live > 0) --live;
    VerilatedCovContext* const covp = Verilated::threadContextp()->coveragep();
    if (!Accumulator::finished()) {
        Accumulator::get().flush(covp);
    } else {
        // Static-storage model torn down after the totals were written.
        static unsigned long late = 0;
        const char* const dir = std::getenv("TACCEL_COV_DIR");
        if (dir && *dir) {
            covp->write(std::string(dir) + "/cov_" + std::to_string(static_cast<long>(getpid()))
                        + "_late" + std::to_string(late++) + ".dat");
        }
    }
    covp->clear();
#endif
}

// Deleter that flushes coverage before the model goes away. Stateless, so a
// ModelPtr is exactly as movable as a plain std::unique_ptr.
template <class Model>
struct ModelDelete {
    void operator()(Model* p) const {
        model_destroying();
        delete p;
    }
};

template <class Model>
using ModelPtr = std::unique_ptr<Model, ModelDelete<Model>>;

template <class Model>
inline ModelPtr<Model> make_model() {
    ModelPtr<Model> p(new Model);
    model_created();
    return p;
}

// For a model held by value: declare a ModelScope right AFTER it, so that the
// scope is destroyed (and coverage flushed) first.
struct ModelScope {
    ModelScope() { model_created(); }
    ~ModelScope() { model_destroying(); }
    ModelScope(const ModelScope&) = delete;
    ModelScope& operator=(const ModelScope&) = delete;
};

} // namespace tbcov
