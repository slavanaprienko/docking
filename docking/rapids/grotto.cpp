// Energetic and geometric measurements local to a single ligand atom.
// The atom order, chemical types and site bounds come from Rill.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../tributary/native/contacts.hpp"

namespace py = pybind11;
namespace {
using namespace rill;
using Array=py::array_t<double,py::array::forcecast|py::array::c_style>;

void check(const Array& a,int width) {
    require(a.ndim()==2 && a.shape(0)>0 && a.shape(1)==width, "Invalid molecule array");
    for(py::ssize_t j=0;j<a.size();++j)
        require(std::abs(a.data()[j])<1.e6, "Invalid molecule entry");
}
Vec point(const double* p) {
    Vec v{p[0],p[1],p[2]};
    require(v.norm2()<1.e12, "Invalid point");
    return v;
}
int kind(const double* p) {
    require(p[3]>=0 && p[3]<Count && std::floor(p[3])==p[3], "Invalid atom type");
    return int(p[3]);
}

constexpr int bins[Count]={0,1,2,3,3,4,5,6,7,8,9,9,9,9,10,4,9};
const Names site_names={"centroid","centroid2","central","surface_radius","nearest",
    "burial","enclosure","anisotropy","opposed","deep","radial_interior",
    "repulsion","pressure","max_overlap","contact","dispersion","wet","nonpolar",
    "matched","best_hbond","hb_short","hb_long","hb_nonpolar","hb_directional",
    "hb_sequestered","hb_available","hb_best_available","ionic","repellent",
    "cation_face","ring_parallel","ring_edge","axial_halogen","metal","bridge",
    "field","electrostatic","electrostatic_strength","matched_dipole","aligned",
    "backbone","backbone_polar","polar_shell","wall_pressure","enclosed_polar",
    "backbone_overlap","polar_gap","dry_polar","other_contact","repulsive_force",
    "dispersion_force","tension","unaligned_force","shell_face","shell_edge",
    "shelter","loose_min","available_polar","solvent_facing","best_nonpolar"};
constexpr int radial=4;
Names names() {
    Names labels=site_names;
    for(auto b:{"C","ar","Cp","NH","His","N+","O","OH","O-","S","metal"})
        for(auto k:{"inner","contact","outer","shell"})
            labels.push_back(string("around.")+b+"."+k);
    return labels;
}

struct Local {
    int degree=0;
    Vec outward{},normal{};
    double bonded=0., packed=0.;
};

Local environment(const Points& v) {
    Local a;
    a.degree=int(v.size());
    Vec sum{};
    double best=0.;
    for(int i=0;i<a.degree;++i) {
        sum+=v[i].unit();
        for(int j=0;j<i;++j) {
            Vec n=v[i].cross(v[j]);
            if(n.norm2()>best) {a.normal=n.unit(); best=n.norm2();}
        }
    }
    a.outward=sum.unit();
    return a;
}

double angular(const Local& a, int k, Vec t) {
    if(!a.degree) return 1.;
    double z=t.dot(a.outward);
    if(a.degree==1) {
        // Terminal donor H and acceptor lone pairs fan out around the bond.
        double optimal=(k==O || k==Om || k==Na) ? .56 : .42;
        return .15+.85*bell(z,optimal,.53);
    }
    return clip((z+.05)/.96,0.,1.);
}

vector<Local> receptor(const Site& s) {
    vector<Local> locals;
    for(auto& b:s.protein) {
        Points v;
        for(int j:s.nearby(b.xyz)) {
            auto& c=s.protein[j];
            Vec diff=b.xyz-c.xyz;
            double d2=diff.norm2();
            bool peptide=b.backbone && c.backbone && (b.kind==NH || c.kind==NH) && d2<2.4;
            if(b.kind!=M && c.kind!=M && (b.id==c.id || peptide) && d2>.5 && d2<sq(1.95))
                v.push_back(diff);
        }
        auto l=environment(v);
        locals.push_back(l);
    }
    for(int i=0;i<int(s.protein.size());++i) {
        auto& b=s.protein[i]; auto& l=locals[i];
        for(int j:s.nearby(b.xyz)) {
            auto& c=s.protein[j];
            if(c.id==b.id) continue;
            Vec diff=c.xyz-b.xyz;
            double d2=diff.norm2();
            if(d2<sq(1.99) || d2>sq(6.4)) continue;
            double d=std::sqrt(d2);
            l.packed+=bell(d,4.1,1.7);
            if(hydrogen(b.kind,c.kind) && d<3.8) {
                Vec t=diff*(1./d);
                double w=bell(d,2.90,.50)*angular(l,b.kind,t)*angular(locals[j],c.kind,t*(-1));
                l.bonded=std::max(l.bonded,w);
            }
        }
    }
    return locals;
}

// A fixed score for local electrostatics. The coefficients are qualitative
// charge classes, with a cancelling carbonyl dipole on peptide units.
double q(int k,bool bb) {
    if(bb && k==Cp) return .33;
    if(bb && k==O) return -.39;
    if(bb && k==NH) return .06;
    if(k==Cp) return .12;
    return info[k].q;
}

void describe_atom(const Site& site,const vector<Local>& env,
                   const Points& x, const Ids& labels, const Graph& edges, int i,Vec centroid, double* f) {
    int a=labels[i];
    const auto& la=info[a];
    Vec p=x[i], relative=p-site.center;
    double radius=relative.norm();
    Points bonds;
    for(int j:edges[i]) bonds.push_back(p-x[j]);
    Local local=environment(bonds);
    f[0]=radius; f[1]=sq(radius); f[2]=bell(radius,0.,3.6);
    f[3]=(p-centroid).norm(); f[4]=3.0;
    Vec shell{},outward_force{},attractive_force{},field{};
    double volume=0.,hydro=0.,hb=0.,watt=0.,best=0.;
    for(int j:site.nearby(p)) {
        auto& r=site.protein[j]; const Local& el=env[j];
        Vec delta=r.xyz-p;
        double d2=delta.norm2();
        if(d2>=sq(7.45)) continue;
        double d=std::sqrt(std::max(.01,d2));
        int b=r.kind;
        const auto& rb=info[b];
        Vec t=delta*(1./d);
        double gap=d-opt(a,b), overlap=positive(-gap-.08);
        double tight=bell(gap,.13,.58), broad=bell(gap,.58,1.05);
        double wet=bell(gap,1.65,1.20);
        double area=cap(d,la.radius,rb.radius);
        double qb=q(b,r.backbone), qa=q(a,false);
        double screened=std::exp(-.48*(d-3.));
        double fa=angular(local,a,t), fb=angular(el,b,t*(-1.));
        double geometry=fa*fb;
        double hydrogen_pair=hydrogen(a,b) ? bell(d,2.88,.41) : 0.;
        double match=hydrogen_pair*geometry;
        double available=match*(1.-el.bonded);
        double face=std::abs(t.dot(local.normal)),face_b=std::abs(t.dot(el.normal));
        double lipophilic=(la.nonpolar && rb.nonpolar) ? broad : 0.;
        f[4]=std::min(f[4],gap);
        volume+=area; shell+=t*area;
        f[9]+=wet; f[10]+=area*relative.unit().dot(t);
        f[11]+=sq(overlap); f[12]+=overlap;
        f[13]=std::max(f[13],overlap); f[14]+=tight; f[15]+=broad; f[16]+=wet*polar(b);
        f[17]+=lipophilic; hydro+=lipophilic;
        hb+=match; f[19]=std::max(f[19],match);
        f[20]+=match*positive(2.9-d); f[21]+=match*positive(d-2.9);
        f[22]+=tight*polar(a)*rb.nonpolar; f[23]+=match;
        f[24]+=match*el.bonded; f[25]+=available;
        f[26]=std::max(f[26],available);
        f[27]+=positive(-qa*qb)*screened; f[28]+=positive(qa*qb)*screened;
        f[29]+=broad*((a==Ar && b==Np)*face+(a==Np && b==Ar)*face_b);
        if(a==Ar && b==Ar) {
            f[30]+=broad*face*face_b*std::abs(local.normal.dot(el.normal));
            f[31]+=broad*std::abs(face-face_b);
        }
        if(a==X && rb.acceptor)
            f[32]+=tight*sq(positive(local.outward.dot(t)))*fb;
        if(b==M && la.acceptor) f[33]+=bell(d,2.25,.42)*fa;
        if(polar(b) && polar(a))
            f[34]+=bell(d,4.8,.6)*geometry*(1.-el.bonded);
        f[35]+=qb*screened; f[36]+=qa*qb*screened;
        field+=t*(qb*screened);
        f[39]+=broad*geometry;
        f[40]+=tight*r.backbone;
        f[41]+=match*r.backbone;
        f[42]+=broad*polar(b);
        f[43]+=area*std::min(24.,el.packed);
        f[44]+=area*polar(b)*el.packed;
        f[45]+=overlap*r.backbone;
        f[48]+=broad*(!polar(a) && !la.nonpolar);
        outward_force+=t*overlap;
        attractive_force+=t*(.13*tight+.09*lipophilic+match);
        f[53]+=area*face;
        if(a==Ar) f[54]+=area*(1.-face);
        f[55]+=area*el.outward.dot(t);
        watt+=tight*fb;
        f[57]+=polar(b)*broad*(1.-el.bonded);
        f[58]+=area*positive(t.dot(local.outward));
        best=std::max(best,lipophilic);
        double* part=f+site_names.size()+radial*bins[b];
        part[0]+=bell(gap,-.18,.30); part[1]+=tight; part[2]+=broad; part[3]+=wet;
    }
    f[5]=1.-std::exp(-volume);
    f[6]=volume; f[7]=shell.norm();
    f[8]=volume-shell.norm();
    f[18]=1.-std::exp(-hb);
    f[37]=field.norm();
    f[38]=local.outward.dot(field);
    f[46]=polar(a)*positive(.65-f[19])*f[5]; f[47]=polar(a)*std::exp(-f[42])*f[5];
    f[49]=outward_force.norm(); f[50]=attractive_force.norm();
    f[51]=(attractive_force-outward_force*4.).norm();
    f[52]=local.outward.dot(attractive_force);
    f[56]=watt/(1.+hydro);
    f[59]=best;
}

Array atom_channels(const Array& box,const Array& protein,const Array& ligand,
                    const Graph& edges,const Array& coordinates) {
    check(box,3);check(protein,8);check(ligand,4);
    int atoms=int(ligand.shape(0));
    require(atoms>=3 && atoms<=160 && protein.shape(0)<=100000, "Wrong molecule size");
    require(box.shape(0)==2 && int(edges.size())==atoms,"Wrong box or adjacency");
    for(int j=0;j<3;++j) require(box.data(1)[j]>0 && box.data(1)[j]<=60,"Invalid box length");
    require(coordinates.ndim()==3 && coordinates.shape(1)==atoms && coordinates.shape(2)==3
        && coordinates.shape(0)>0 && coordinates.shape(0)<=1024,"Wrong coordinate shape");
    int n=int(coordinates.shape(0));
    require(n*atoms<=64000,"Too many positions in one call");
    vector<Atom> rec;
    for(int j=0;j<protein.shape(0);++j) {
        auto p=protein.data(j);
        require(p[6]>=0 && p[6]<protein.shape(0) && p[4]>=0 && p[4]<=20 &&
                (p[5]==0 || p[5]==1) && (p[7]==0 || p[7]==1),"Invalid receptor atom");
        rec.push_back({point(p),kind(p),int(p[4]),int(p[5]),int(p[6]),int(p[7])});
    }
    Site s{point(box.data()),point(box.data(1))*.5,std::move(rec)};
    vector<Local> env=receptor(s);
    Ids labels;
    for(int i=0;i<atoms;++i) {
        labels.push_back(kind(ligand.data(i)));
        for(int j:edges[i]) require(j>=0 && j<atoms && j!=i,"Invalid bond");
    }
    Array out({n,atoms,int(site_names.size()+11*radial)});
    std::fill_n(out.mutable_data(),out.size(),0.);
    Points coords(atoms);
    for(int j=0;j<n;++j) {
        for(int i=0;i<atoms;++i) coords[i]=point(coordinates.data(j,i));
        auto centroid=mean(coords);
        for(int i=0;i<atoms;++i)
            describe_atom(s,env,coords,labels,edges,i,centroid,out.mutable_data(j,i));
    }
    return out;
}
} // namespace
PYBIND11_MODULE(_grotto,m) {
    m.def("names",&names);
    m.def("atom_channels",&atom_channels);
}

