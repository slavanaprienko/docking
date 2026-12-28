// Approximate a *union* of spherical caps on the ligand. It is the same
// surface before and after contact, with protein-occluded points removed.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../../docking/tributary/native/field.hpp"

namespace py = pybind11;
using namespace rill;
namespace {
using Matrix=py::array_t<double,py::array::forcecast|py::array::c_style>;
using Mask=std::uint64_t;
constexpr int count=64;
constexpr int category[]={0,1,2,3,3,5,4,6,7,8,9,9,9,9,9,3,9};
struct Directions {
    std::array<Vec,count> u;
    Directions(const Points& points) {
        // Construct an intrinsic frame from the ligand, so a rigid-body
        // transformation of the complex rotates the quadrature with it.
        Vec axis{},second{};
        for(auto p:points) if((p-points[0]).norm2()>axis.norm2()) axis=p-points[0];
        axis=axis.unit();
        for(auto p:points) {
            Vec t=(p-points[0]).cross(axis);
            if(t.norm2()>second.norm2()) second=t;
        }
        if(second.norm2()<1.e-9)
            second=axis.cross(std::abs(axis.z)>.9 ? Vec{1,0,0} : Vec{0,0,1});
        second=second.unit();
        Vec third=axis.cross(second);
        for(int k=0;k<count;++k) {
            double z=1-(2.*k+1.)/count;
            double a=pi*(3.-std::sqrt(5.))*k,r=std::sqrt(1-z*z);
            u[k]=axis*z+second*(r*std::cos(a))+third*(r*std::sin(a));
        }
    }

    Mask occluded(Vec v,double ra,double rb) const {
        // A solvent-center point x+ra*u falls inside |x+v-(x+ra*u)|<rb.
        double d2=v.norm2();
        if(d2>=sq(ra+rb)) return 0;
        double cap=(d2+sq(ra)-sq(rb))/(2*ra);
        Mask hidden=0;
        for(int k=0;k<count;++k)
            hidden|=Mask(u[k].dot(v)>cap)<<k;
        return hidden;
    }
};

inline double area(Mask bits,double radius) {
    return 4*pi*sq(radius)*__builtin_popcountll(bits)/count;
}
void analyze(const Site& site,const Ids& kinds,const Points& x,double* out) {
    Directions quadrature(x);
    std::fill(out,out+60,0.);
    for(int i=0;i<int(x.size());++i) {
        auto k=kinds[i];
        double r=info[k].radius;
        double* dest=out+category[k]*6;
        auto& nb=site.nearby(x[i]);
        for(int t=0;t<3;++t) {
            double p=t==0 ? 0. : (t==1 ? .38 : 1.4);
            Mask exposed=~Mask(0);
            for(int j=0;j<int(x.size()) && exposed;++j) if(j!=i)
                exposed &= ~quadrature.occluded(x[j]-x[i],r+p,info[kinds[j]].radius+p);
            if(!exposed) continue;
            Mask all=0,pol=0,nonpol=0;
            for(int j:nb) {
                auto& b=site.protein[j];
                auto m=quadrature.occluded(b.xyz-x[i],r+p,info[b.kind].radius+p);
                all|=m;
                if(polar(b.kind) || b.kind==M) pol|=m;
                if(info[b.kind].nonpolar) nonpol|=m;
            }
            dest[t]+=area(exposed&all,r+p);
            if(t==1) {
                dest[3]+=area(exposed&pol,r+p);
                dest[4]+=area(exposed&nonpol,r+p);
            }
            if(t==2) dest[5]+=area(exposed&~all,r+p);
        }
    }
}

Matrix calculate(const Matrix& box,const Matrix& protein,const Matrix& ligand,const Matrix& xyz) {
    require(box.ndim()==2 && box.shape(0)==2 && box.shape(1)==3,"Invalid box");
    require(protein.ndim()==2 && protein.shape(1)==8 && ligand.ndim()==2 && ligand.shape(1)==4,"Invalid arrays");
    require(xyz.ndim()==3 && xyz.shape(1)==ligand.shape(0) && xyz.shape(2)==3 && xyz.shape(1)>=3,"Invalid coordinates");
    for(auto a:{&box,&protein,&ligand,&xyz}) for(py::ssize_t i=0;i<a->size();++i)
        require(std::isfinite(a->data()[i]) && std::abs(a->data()[i])<1.e6,"Invalid value");
    auto point=[](const double* p){return Vec{p[0],p[1],p[2]};};
    auto type=[](const double* p){require(p[3]>=0 && p[3]<Count,"Invalid type");return int(p[3]);};
    for(int j=0;j<3;++j) require(box.at(1,j)>0 && box.at(1,j)<=60,"Invalid site size");
    vector<Atom> atoms;
    for(int j=0;j<protein.shape(0);++j) {
        auto p=protein.data(j);
        atoms.push_back({point(p),type(p),0,0,j,0});
    }
    Site site{point(box.data()),point(box.data(1))*.5,std::move(atoms)};
    Ids kinds;
    for(int j=0;j<ligand.shape(0);++j) kinds.push_back(type(ligand.data(j)));
    Matrix out({int(xyz.shape(0)),60});
    Points pose(kinds.size());
    for(int i=0;i<xyz.shape(0);++i) {
        for(int j=0;j<xyz.shape(1);++j) pose[j]=point(xyz.data(i,j));
        analyze(site,kinds,pose,out.mutable_data(i));
    }
    return out;
}
} // namespace
PYBIND11_MODULE(_facet,m) { m.def("measure",calculate); }

