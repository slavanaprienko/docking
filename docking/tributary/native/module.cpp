#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "search.hpp"
#include "contacts.hpp"

namespace py = pybind11;
namespace rill {
using Matrix = py::array_t<double,py::array::c_style|py::array::forcecast>;
void check(const Matrix& a,int columns) {
    require(a.ndim()==2 && a.shape(0)>0 && a.shape(1)==columns,"Incorrect matrix dimensions");
    for(py::ssize_t i=0;i<a.size();++i)
        require(std::isfinite(a.data()[i]) && std::abs(a.data()[i])<1.e6,"Invalid input value");
}
Vec vec(const double* row) { return {row[0],row[1],row[2]}; }
int atom_type(double v) {
    require(v==std::floor(v) && v>=0 && v<Count,"Invalid atom type");
    return int(v);
}

struct Pocket {
    Site site;
    Molecule mol;
    static Site make_site(const Matrix& box,const Matrix& protein) {
        check(box,3); check(protein,8);
        require(box.shape(0)==2,"Invalid box");
        for(int i=3;i<6;++i) require(box.data()[i]>0 && box.data()[i]<=60,"Invalid box size");
        vector<Atom> atoms;
        for(int i=0;i<protein.shape(0);++i) {
            auto p=protein.data(i);
            require(p[4]>=0 && p[4]<=20 && (p[5]==0 || p[5]==1),"Invalid residue");
            require(p[6]>=0 && p[6]<protein.shape(0),"Invalid residue index");
            atoms.push_back({vec(p),atom_type(p[3]),int(p[4]),int(p[5]),int(p[6]),int(p[7])});
        }
        return {vec(box.data()),vec(box.data(1))*.5,std::move(atoms)};
    }
    Pocket(const Matrix& box,const Matrix& protein,const Matrix& ligand,Graph edges,const Graph& branches,Graph symmetry):
        site(make_site(box,protein)) {
        check(ligand,4);
        for(int i=0;i<ligand.shape(0);++i) {
            auto p=ligand.data(i);
            mol.initial.push_back(vec(p));
            mol.types.push_back(atom_type(p[3]));
        }
        mol.edges=std::move(edges);
        mol.symmetry=std::move(symmetry);
        mol.finalize(branches);
    }

    py::dict search(std::uint64_t seed,int breadth,int rounds,int limit,double spacing) const {
        require(breadth>0 && breadth<=4096 && rounds>=0 && rounds<=100 && limit>0 && limit<=1024,
                "Invalid search budget");
        require(spacing>=.35 && spacing<=1.,"Invalid grid spacing");
        vector<State> poses;
        int attempts=0;
        {
            py::gil_scoped_release release;
            Search searcher(site,mol,seed,spacing);
            poses=searcher.run(breadth,rounds,limit);
            attempts=searcher.attempts;
        }
        int n=int(poses.size()),m=int(mol.types.size());
        Matrix xyz({n,m,3}), energy({n,2}), angles({n,int(mol.hinges.size())});
        for(int i=0;i<n;++i) {
            auto& q=poses[i];
            for(int j=0;j<m;++j) {
                auto p=xyz.mutable_data(i,j);
                p[0]=q.xyz[j].x; p[1]=q.xyz[j].y; p[2]=q.xyz[j].z;
            }
            energy.mutable_at(i,0)=q.energy; energy.mutable_at(i,1)=q.internal;
            for(int j=0;j<int(q.angle.size());++j) angles.mutable_at(i,j)=q.angle[j];
        }
        py::dict d;
        d["xyz"]=xyz;
        d["energy"]=energy;
        d["angles"]=angles;
        d["attempts"]=attempts;
        return d;
    }
    py::tuple measurements(const Matrix& xyz,const Matrix& energy,const Matrix& angles) const {
        check(energy,2);
        int n=int(energy.shape(0)),m=int(mol.types.size()), cols=int(layout().names.size());
        require(n<=1024 && xyz.ndim()==3 && xyz.shape(0)==n && xyz.shape(1)==m && xyz.shape(2)==3,
                "Expected one 3D coordinate per atom and pose");
        require(angles.ndim()==2 && angles.shape(0)==n && angles.shape(1)==int(mol.hinges.size()),
                "Wrong torsion dimensions");
        Matrix x({n,cols}), d({n,n});
        vector<State> pool(n);
        for(int i=0;i<n;++i) {
            auto& q=pool[i];
            q.energy=energy.at(i,0); q.internal=energy.at(i,1);
            for(int j=0;j<m;++j) {
                Vec v=vec(xyz.data(i,j));
                require(v.norm2()<1.e13,"Invalid coordinate");
                q.xyz.push_back(v);
            }
            for(int t=0;t<angles.shape(1);++t) q.angle.push_back(angles.at(i,t));
            auto v=describe(mol,site,q);
            std::copy(v.begin(),v.end(),x.mutable_data(i));
            d.mutable_at(i,i)=0.;
            for(int j=0;j<i;++j) {
                double rms=std::sqrt(distance2(q.xyz,pool[j].xyz,mol.symmetry));
                d.mutable_at(i,j)=d.mutable_at(j,i)=rms;
            }
        }
        return py::make_tuple(x,d);
    }

    // Expose an independent finite-difference test of rigid and torsional
    // gradients at several nonstationary points, without a target pose.
    py::tuple gradients(bool tabulated) const {
        Grid grid(site,mol,.6);
        Objective f(site,tabulated ? &grid : nullptr,mol,false);
        State q{mol.initial,Values(mol.hinges.size(),0.)};
        q.place(Rotation(Vec{-.16,.29,.07}),mean(q.xyz),site.center+Vec{.218,.423,.096});
        for(int i=0;i<int(q.angle.size());++i) q.turn(mol,i,.314);
        Values g,approx,discard;
        f.evaluate(q,g);
        constexpr double eps=1.e-6;
        for(size_t i=0;i<g.size();++i) {
            Values unit(g.size());
            unit[i]=1.;
            State l=q,r=q;
            f.step(l,unit,-eps); f.step(r,unit,eps);
            approx.push_back((f.evaluate(r,discard)-f.evaluate(l,discard))/(2*eps));
        }
        return py::make_tuple(g,approx);
    }
};
} // namespace rill

PYBIND11_MODULE(_rill,m) {
    using namespace rill;
    m.def("feature_names",[](){return layout().names;});
    py::class_<Pocket>(m,"Pocket")
        .def(py::init<const Matrix&,const Matrix&,const Matrix&,Graph,const Graph&,Graph>())
        .def("search",&Pocket::search,py::arg("seed")=17,py::arg("breadth")=128,
              py::arg("rounds")=4,py::arg("limit")=96,py::arg("spacing")=.58)
        .def("measurements",&Pocket::measurements)
        .def("gradients",&Pocket::gradients);
}
