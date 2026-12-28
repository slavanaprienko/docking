// Training audit only. Compile a second, separate module with access to the
// production Pocket definition. Python constructs Pocket in the original
// _rill module. No evaluation or search behavior in that binary is modified.
#include "module.cpp"

namespace rill {
namespace {
constexpr double eps = 1.e-6;

// Value of a displaced pair minus the linear continuation of the table
// segment at the base point. Work in squared-distance table units.
double departure(const vector<float>& samples, double origin, double endpoint, int& crossings) {
    const int last = int(Tables::step * cutoff * cutoff);
    const int i = int(origin), j = int(endpoint);
    if (i == j || (i >= last && j >= last)) return 0.;
    ++crossings;
    auto segment = [&](int k) -> double {
        if (k >= last) return 0.;
        double slope = samples[k+1] - samples[k];
        return samples[k] + (endpoint-k) * slope;
    };
    return segment(j) - segment(i);
}

double change(const Pocket& pocket, const State& center, const State& left,
              const State& right, int& crossings) {
    const auto& site = pocket.site;
    double change = 0.;
    for (size_t a=0; a<center.xyz.size(); ++a) {
        auto p = center.xyz[a];
        const auto& tables = Tables::get().radial[pocket.mol.types[a]];
        for (int index : site.nearby(p)) {
            const Atom& rec = site.protein[index];
            const auto& f = tables[rec.kind];
            double origin = (p-rec.xyz).norm2() * Tables::step;
            if (origin > cutoff*cutoff*Tables::step + 1.) continue;
            double l = (left.xyz[a]-rec.xyz).norm2() * Tables::step;
            double r = (right.xyz[a]-rec.xyz).norm2() * Tables::step;
            change += departure(f,origin,r,crossings) - departure(f,origin,l,crossings);
        }
    }
    return change/(2.*eps);
}

py::tuple measure(const Pocket& p) {
    const auto& mol = p.mol;
    Objective objective(p.site,nullptr,mol,false);
    State q{mol.initial,Values(mol.hinges.size(),0.)};
    q.place(Rotation(Vec{-.16,.29,.07}),mean(q.xyz),p.site.center+Vec{.218,.423,.096});
    for (int i=0;i<int(q.angle.size());++i) q.turn(mol,i,.314);
    Values g, discard, raw, difference;
    Ids counts;
    objective.evaluate(q,g);
    for (size_t i=0;i<g.size();++i) {
        Values basis(g.size());
        basis[i]=1.;
        State l=q, r=q;
        objective.step(l,basis,-eps);
        objective.step(r,basis,eps);
        double high=objective.evaluate(r,discard);
        double low=objective.evaluate(l,discard);
        int hits=0;
        raw.push_back((high-low)/(2.*eps)-g[i]);
        difference.push_back(change(p,q,l,r,hits));
        counts.push_back(hits);
    }
    return py::make_tuple(raw,difference,counts);
}
}
}

PYBIND11_MODULE(_slopes, m) {
    m.def("measure",&rill::measure);
}
