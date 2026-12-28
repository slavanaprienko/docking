// Chime. Agreement between individual contacts in independent searches.
// A ligand atom belongs to its symmetry orbit. Repeats in one pose count
// only once, at the strength of the strongest equivalent contact.
#include "../tributary/native/chemistry.hpp"
#include <array>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <unordered_map>

namespace py = pybind11;
namespace chime {
using namespace rill;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Key = std::uint64_t;
constexpr int B = 8;
const vector<std::string> classes = {"atom",     "residue", "element",  "patch",
                                     "hydrogen", "oil",     "backbone", "rim"};
const vector<std::string> stats = {"present", "repeat", "other",    "best",    "least",
                                   "favored", "shared", "specific", "missing", "surprise"};

vector<std::string> names() {
    vector<std::string> result;
    for (const auto &c : classes)
        for (const auto &s : stats)
            result.push_back("chime." + c + "." + s);
    return result;
}

struct Tally {
    std::array<double, B> count{}, emphasis{};
};
struct Atom {
    Vec p;
    int group, kind;
};

double switch_off(double distance, double start, double end) {
    double u = clip((end - distance) / (end - start), 0., 1.);
    return u * u * (3. - 2. * u);
}

using Events = vector<std::pair<Key, double>>;

Events contacts(const vector<Atom> &rec, const vector<Atom> &lig) {
    std::unordered_map<Key, double> presence;
    auto add = [&](int family, int i, int j, double w) {
        if (w <= 0.)
            return;
        Key code = (Key(family) << 48) | (Key(i) << 32) | Key(j);
        auto &old = presence[code];
        old = std::max(w, old);
    };
    for (auto &q : lig) {
        auto &a = info[q.kind];
        for (int j = 0; j < int(rec.size()); ++j) {
            const auto &r = rec[j];
            double squared = (q.p - r.p).norm2();
            if (squared >= 36.)
                continue;
            const auto &b = info[r.kind];
            double d = std::sqrt(squared);
            bool hb = (a.donor && b.acceptor) || (a.acceptor && b.donor);
            double gap = d - (hb ? 2.90 : a.radius + b.radius);
            double viable = 1. - switch_off(gap, -.95, -.40);
            double w = viable * switch_off(gap, .15, 1.10);
            add(0, q.group, j, w);
            add(1, q.group, r.group / 2, w);
            add(2, q.kind, j, w);
            add(3, q.kind, r.group / 2, w);
            if (hb)
                add(4, q.group, j, viable * switch_off(d, 2.95, 3.60));
            if (a.nonpolar && b.nonpolar)
                add(5, q.group, r.group / 2, w);
            if (r.group % 2 == 1)
                add(6, q.group, j, w);
            add(7, q.group, r.group / 2, viable * switch_off(gap, .80, 2.15));
        }
    }
    Events events(presence.begin(), presence.end());
    std::sort(events.begin(), events.end());
    return events;
}

Array measure(const Array &protein, const Array &ligand, const Array &xyz, const Ids &orbit,
              const Ids &branch, const vector<double> &importance) {
    require(protein.ndim() == 2 && protein.shape(1) == 8 && protein.shape(0) > 0 &&
                protein.shape(0) < 1000000,
            "Bad receptor");
    require(ligand.ndim() == 2 && ligand.shape(1) == 4 && ligand.shape(0) >= 3 &&
                ligand.shape(0) <= 160,
            "Bad query");
    int n = int(ligand.shape(0));
    require(xyz.ndim() == 3 && xyz.shape(1) == n && xyz.shape(2) == 3 && xyz.shape(0) >= 2 &&
                xyz.shape(0) <= 10000,
            "Bad poses");
    int m = int(xyz.shape(0));
    require(int(orbit.size()) == n && int(branch.size()) == m && int(importance.size()) == m,
            "Bad search labels");
    std::array<double, B> count{}, sum{};
    int searches = 0;
    for (int i = 0; i < m; ++i) {
        require(branch[i] >= 0 && branch[i] < B && importance[i] > 0. && importance[i] < 1e6,
                "Invalid search");
        searches = std::max(searches, branch[i] + 1);
        count[branch[i]] += 1.;
        sum[branch[i]] += importance[i];
    }
    require(searches >= 2 && *std::min_element(count.begin(), count.begin() + searches) >= 1.,
            "Expected two or more nonempty searches");
    auto p = protein.unchecked<2>();
    auto l = ligand.unchecked<2>();
    auto x = xyz.unchecked<3>();
    vector<Atom> rec, lig;
    for (int i = 0; i < int(p.shape(0)); ++i) {
        for (int a = 0; a < 8; ++a)
            require(std::abs(p(i, a)) < 1.e6, "Bad receptor");
        int k = int(p(i, 3)), res = int(p(i, 6));
        require(k >= 0 && k < Count && k == p(i, 3) && res >= 0 && res == p(i, 6),
                "Invalid protein type");
        rec.push_back({{p(i, 0), p(i, 1), p(i, 2)}, res * 2 + int(p(i, 5) != 0.), k});
    }
    for (int i = 0; i < n; ++i) {
        require(orbit[i] >= 0 && orbit[i] < n && l(i, 3) >= 0. && l(i, 3) < Count &&
                    l(i, 3) == int(l(i, 3)),
                "Invalid ligand type");
        lig.push_back({{}, orbit[i], int(l(i, 3))});
    }
    std::unordered_map<Key, Tally> tables;
    vector<Events> events;
    for (int t = 0; t < m; ++t) {
        for (int j = 0; j < n; ++j) {
            lig[j].p = {x(t, j, 0), x(t, j, 1), x(t, j, 2)};
            require(lig[j].p.norm2() < 1.e12, "Invalid pose");
        }
        events.push_back(contacts(rec, lig));
        for (auto [key, w] : events.back()) {
            auto &r = tables[key];
            r.count[branch[t]] += w;
            r.emphasis[branch[t]] += w * importance[t];
        }
    }
    Array out({m, int(stats.size() * classes.size())});
    auto y = out.mutable_unchecked<2>();
    std::fill(out.mutable_data(), out.mutable_data() + out.size(), 0.);
    for (int t = 0; t < m; ++t) {
        int source = branch[t];
        for (auto [key, w] : events[t]) {
            const auto &r = tables.at(key);
            double within = (r.count[source] - w) / std::max(1., count[source] - 1.);
            double mean = 0., good = 0., high = 0., low = 1.;
            for (int j = 0; j < searches; ++j)
                if (j != source) {
                    double rate = r.count[j] / count[j];
                    mean += rate / (searches - 1);
                    good += r.emphasis[j] / sum[j] / (searches - 1);
                    high = std::max(high, rate);
                    low = std::min(low, rate);
                }
            int k = int(key >> 48) * int(stats.size());
            y(t, k) += w;
            y(t, k + 1) += w * within;
            y(t, k + 2) += w * mean;
            y(t, k + 3) += w * high;
            y(t, k + 4) += w * low;
            y(t, k + 5) += w * good;
            y(t, k + 6) += w * std::sqrt(std::max(0., mean * within));
            y(t, k + 7) += w * std::abs(within - mean);
            y(t, k + 8) += w * switch_off(mean, .0, .05);
            y(t, k + 9) += w * std::log(.025 + mean);
        }
    }
    return out;
}
} // namespace chime
PYBIND11_MODULE(_chime, m) {
    m.doc() = "Independent support for local contacts in one input";
    m.def("names", &chime::names);
    m.def("measure", &chime::measure);
}
