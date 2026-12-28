#pragma once
#include "geometry.hpp"

namespace rill {
// Specification of atom types used by both the field and the independent
// contact analysis. The charge categories are qualitative, in units of |e|.
enum Type { C, Ar, Cp, N, NH, Na, Np, O, OH, Om, S, P, X, F, M, NHx, So, Count };
struct TypeInfo { double radius, q; bool donor, acceptor, nonpolar; };
constexpr TypeInfo info[Count] = {
    {1.87,0,0,0,1}, {1.84,0,0,0,1}, {1.82,0,0,0,0}, {1.70,0,0,0,0},
    {1.70,.12,1,0,0}, {1.67,-.12,0,1,0}, {1.72,1,1,0,0}, {1.55,-.18,0,1,0},
    {1.56,-.05,1,1,0}, {1.56,-.65,0,1,0}, {1.90,0,0,0,1}, {1.96,.18,0,0,0},
    {1.89,0,0,0,1}, {1.58,0,0,0,1}, {1.25,1,0,0,0}, {1.7,.05,1,1,0},
    {1.86,.14,0,0,0}
};

inline bool polar(int k) { return info[k].donor || info[k].acceptor; }
inline bool hydrogen(int a, int b) {
    return (info[a].donor && info[b].acceptor) || (info[a].acceptor && info[b].donor);
}
inline double opt(int a,int b) {
    if (b==M) return info[a].acceptor ? 2.23 : 3.04;
    if (hydrogen(a,b)) return 2.88;
    return info[a].radius+info[b].radius;
}

struct Atom {
    Vec xyz;
    int kind, residue, backbone, id, cofactor;
    Vec direction{};
    int degree=0;
};

struct Hinge {
    int a,b,period;
    double phase,scale;
    Ids moving;
    void turn(Points& p,double angle) const {
        Vec origin=p[b];
        auto spin=Rotation((origin-p[a]).unit(),angle);
        for(int i:moving) if(i!=b) p[i]=origin+spin(p[i]-origin);
    }
};
struct Pair { int a,b; double limit; };

struct Molecule {
    Points initial;
    Ids types;
    Graph edges, symmetry;
    vector<Hinge> hinges;
    vector<Pair> pairs;
    double spin_scale;

    void finalize(const Graph& branches) {
        int n=static_cast<int>(initial.size());
        require(n>=3 && n<=160 && edges.size()==initial.size() && !symmetry.empty(),"Invalid query");
        auto index=[n](int i){ require(i>=0 && i<n,"Invalid atom index"); };
        for (auto& e:edges) for(int i:e) index(i);
        for (auto& m:symmetry) {
            require(m.size()==initial.size(),"Incorrect symmetry width");
            Ids seen(n,0);
            for(int i:m) { index(i); require(!seen[i]++,"Invalid permutation"); }
        }
        double rg2=0;
        const Vec center=mean(initial);
        for(auto p:initial) rg2+=(p-center).norm2();
        spin_scale=1./std::max(1.1,std::sqrt(rg2/n));

        vector<vector<bool>> variable(n,vector<bool>(n,false));
        for(auto& h:branches) {
            require(h.size()>=7,"Invalid hinge");
            for(size_t k=0;k<h.size();++k) if(k!=4) index(h[k]);
            const int a=h[0], b=h[1], period=h[4];
            auto axis=(initial[b]-initial[a]).unit();
            require(axis.norm2()>.99 && (period==2 || period==3 || period==6),"Invalid hinge axis");
            double inertia=0;
            Ids moved(h.begin()+5,h.end());
            vector<bool> mark(n,false);
            for(int i:moved) {
                require(!mark[i] && i!=a,"Repeated or invalid rotation member");
                mark[i]=true;
                inertia+=axis.cross(initial[i]-initial[b]).norm2();
            }
            for(int i:moved) if(i!=b) for(int j=0;j<n;++j) if(!mark[j] && j!=a)
                variable[i][j]=variable[j][i]=true;
            double phi=dihedral(initial[h[2]],initial[a],initial[b],initial[h[3]]);
            hinges.push_back({a,b,period,phi,1./std::max(1.,std::sqrt(inertia/n)),std::move(moved)});
        }
        // Separation by three bonds is governed by the torsional potential.
        for(int i=0;i<n;++i) {
            vector<int> dist(n,n);
            dist[i]=0;
            Ids queue{i};
            for(size_t q=0;q<queue.size();++q) {
                int a=queue[q];
                for(int j:edges[a]) if(dist[j]>dist[a]+1) {
                    dist[j]=dist[a]+1;
                    queue.push_back(j);
                }
            }
            for(int j=0;j<i;++j) if(variable[i][j] && dist[j]>=3) {
                double radius=opt(types[i],types[j]);
                pairs.push_back({i,j,radius*(dist[j]==3 ? .77 : .94)});
            }
        }
    }
};

struct State {
    Points xyz;
    Values angle;
    double energy=0,internal=0;
    void turn(const Molecule& m,int k,double delta) {
        m.hinges[k].turn(xyz,delta);
        angle[k]+=delta;
    }
    void place(const Rotation& spin, Vec from, Vec target) {
        for(Vec& p:xyz) p=target+spin(p-from);
    }
};

inline Vec outward(const Points& xyz,int a,const Ids& edges) {
    Vec dir{};
    for(int b:edges) dir+=(xyz[a]-xyz[b]).unit();
    return dir.unit();
}
} // namespace rill
