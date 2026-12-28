#pragma once
#include "chemistry.hpp"

namespace rill {
// A smooth, short-ranged radial field for search. Distances in angstroms.
// Values are ranking units, not binding free energies.
constexpr double cutoff=7.5;
struct Radial {
    double d0, dispersion, hydro, polar_bonus, ionic, unsatisfied;
    Radial(int a,int b) {
        d0=opt(a,b);
        dispersion=.11;
        hydro=(info[a].nonpolar && info[b].nonpolar) ? .14 : 0;
        polar_bonus=hydrogen(a,b) ? 1.05 : 0;
        if(b==M && info[a].acceptor) polar_bonus=1.6;
        ionic=info[a].q*info[b].q;
        unsatisfied=(polar(a) && info[b].nonpolar) || (polar(b) && info[a].nonpolar) ? .043 : 0;
    }
    double operator()(double d) const {
        double g=d-d0;
        double v=4.0*sq(positive(-g-.10))
               -dispersion*std::exp(-.95*sq(g-.16))
               -hydro*std::exp(-.52*sq(g-.38))
               -polar_bonus*std::exp(-3.8*sq(g-.06))
               +ionic*1.55*std::exp(-.64*(d-3.0))
               +unsatisfied*std::exp(-.6*sq(g-.05));
        double t=clip((cutoff-d)/1.5,0.,1.);
        return v*t*t*(3-2*t);
    }
};

// Uniform in squared distance. Both interpolation and force use the same
// table, including at the start and end of the switching interval.
struct Tables {
    static constexpr int step=32;
    static constexpr int bins=static_cast<int>(cutoff*cutoff*step)+2;
    std::array<std::array<vector<float>,Count>,Count> radial;
    Tables() {
        for(int a=0;a<Count;++a) for(int b=0;b<Count;++b) {
            auto f=Radial(a,b);
            auto& row=radial[a][b];
            row.resize(bins);
            for(int i=0;i<bins;++i) row[i]=static_cast<float>(f(std::sqrt(double(i)/step)));
        }
    }
    static const Tables& get() {
        static const Tables tab;
        return tab;
    }
};

// Local atom lists for direct final refinement and contact features.
struct Site {
    Vec center,half,lo;
    vector<Atom> protein;
    int sx,sy,sz;
    vector<Ids> cells;
    static constexpr double width=3.0;
    Site(Vec box_center, Vec box_half, vector<Atom> atoms):
        center(box_center),half(box_half),lo(center-half-Vec{7,7,7}),protein(std::move(atoms)) {
        auto n=[](double h){ return int(std::ceil((2*h+14)/width)); };
        sx=n(half.x); sy=n(half.y); sz=n(half.z);
        cells.resize(size_t(sx)*sy*sz);
        // Pre-expand by the distance from the cell center to the farthest
        // corner. Exact distance checks still apply inside the query loop.
        for(int i=0;i<int(protein.size());++i) {
            Vec s=(protein[i].xyz-lo)*(1./width);
            const int ix=int(std::floor(s.x)),iy=int(std::floor(s.y)),iz=int(std::floor(s.z));
            constexpr int reach=3;
            for(int z=std::max(0,iz-reach);z<=std::min(sz-1,iz+reach);++z)
                for(int y=std::max(0,iy-reach);y<=std::min(sy-1,iy+reach);++y)
                    for(int x=std::max(0,ix-reach);x<=std::min(sx-1,ix+reach);++x) {
                        double r2=sq(positive(std::abs(s.x-x-.5)-.5))
                                 +sq(positive(std::abs(s.y-y-.5)-.5))
                                 +sq(positive(std::abs(s.z-z-.5)-.5));
                        if(r2<sq(cutoff/width)) cells[(z*sy+y)*sx+x].push_back(i);
                    }
        }
        for(auto& a:protein) {
            if (a.kind==M) continue;
            for(int j:nearby(a.xyz)) {
                const auto& b=protein[j];
                Vec v=a.xyz-b.xyz;
                if(a.id==b.id && v.norm2()>.5 && v.norm2()<sq(1.98)) {
                    a.direction+=v.unit(); ++a.degree;
                }
            }
            a.direction=a.direction.unit();
        }
    }
    const Ids& nearby(Vec p) const {
        Vec s=(p-lo)*(1./width);
        static const Ids none{};
        if(s.x<0 || s.y<0 || s.z<0 || s.x>=sx || s.y>=sy || s.z>=sz) return none;
        return cells[(int(s.z)*sy+int(s.y))*sx+int(s.x)];
    }
    double direct(int kind,Vec p,Vec& force) const {
        const auto& potential=Tables::get().radial[kind];
        double val=0;
        for (int i:nearby(p)) {
            const auto& atom=protein[i];
            Vec delta=p-atom.xyz;
            double d2=delta.norm2();
            if(d2>=sq(cutoff)) continue;
            const float* tab=potential[atom.kind].data();
            double bin=d2*Tables::step;
            int j=int(bin);
            double m=tab[j+1]-tab[j];
            val+=tab[j]+(bin-j)*m;
            force+=delta*(2*Tables::step*m);
        }
        return val;
    }
};

// Tabulate only the types actually present in this ligand. Ordered contiguous
// channels let each voxel reuse a single distance calculation for all types.
struct Grid {
    Vec lo;
    int sx,sy,sz;
    double spacing;
    std::array<int,Count> column{};
    Ids kinds;
    vector<float> values;
    vector<Points> minima;
    Grid(const Site& site,const Molecule& ligand,double dx):spacing(dx) {
        column.fill(-1);
        for(int k:ligand.types) if(column[k]<0) {
            column[k]=int(kinds.size());
            kinds.push_back(k);
        }
        auto n=[dx](double half){return 1+2*int(std::ceil((half+3.0)/dx));};
        sx=n(site.half.x); sy=n(site.half.y); sz=n(site.half.z);
        lo=site.center-Vec{double(sx-1),double(sy-1),double(sz-1)}*(dx*.5);
        const int stride=int(kinds.size());
        values.assign(size_t(sx)*sy*sz*stride,0.f);
        vector<float> tab(size_t(Count)*Tables::bins*stride);
        for(int t=0;t<Count;++t) for(int k=0;k<stride;++k) {
            auto& source=Tables::get().radial[kinds[k]][t];
            for(int i=0;i<Tables::bins;++i) tab[(t*Tables::bins+i)*stride+k]=source[i];
        }
        for(auto& p:site.protein) {
            Vec v=(p.xyz-lo)*(1./dx);
            double r=cutoff/dx;
            auto row=&tab[size_t(p.kind)*Tables::bins*stride];
            int x0=std::max(0,int(std::ceil(v.x-r))), x1=std::min(sx-1,int(v.x+r));
            for(int z=std::max(0,int(std::ceil(v.z-r)));z<=std::min(sz-1,int(v.z+r));++z)
                for(int y=std::max(0,int(std::ceil(v.y-r)));y<=std::min(sy-1,int(v.y+r));++y) {
                    const double yz=sq(y-v.y)+sq(z-v.z);
                    if(yz>sq(r)) continue;
                    int offset=(z*sy+y)*sx;
                    for(int x=x0;x<=x1;++x) {
                        double d2=(yz+sq(x-v.x))*sq(dx);
                        if(d2>=sq(cutoff)) continue;
                        const float* add=row+int(d2*Tables::step+.5)*stride;
                        float* dest=values.data()+size_t(offset+x)*stride;
                        for(int k=0;k<stride;++k) dest[k]+=add[k];
                    }
                }
        }
        find_minima(site);
    }
    void find_minima(const Site& site) {
        int stride=int(kinds.size());
        for(int k=0;k<stride;++k) {
            vector<std::pair<double,int>> candidates;
            for(int z=1;z<sz-1;++z) for(int y=1;y<sy-1;++y) for(int x=1;x<sx-1;++x) {
                int idx=(z*sy+y)*sx+x;
                auto p=values.data()+idx*stride+k;
                if(*p>-.28f || *p>p[-stride] || *p>p[stride] || *p>p[-sx*stride]
                   || *p>p[sx*stride] || *p>p[-sx*sy*stride] || *p>p[sx*sy*stride]) continue;
                Vec t=lo+Vec{double(x),double(y),double(z)}*spacing-site.center;
                double r2=t.norm2();
                if((t-t.clamp(site.half)).norm2()<1e-9) candidates.emplace_back(*p+.011*r2,idx);
            }
            std::sort(candidates.begin(),candidates.end());
            Points keep;
            for(auto item:candidates) {
                int i=item.second;
                Vec t=lo+Vec{double(i%sx),double((i/sx)%sy),double(i/(sx*sy))}*spacing;
                bool good=true;
                for(Vec v:keep) if((t-v).norm2()<sq(1.6)) { good=false; break; }
                if(good) keep.push_back(t);
                if(keep.size()>=56) break;
            }
            minima.push_back(std::move(keep));
        }
    }
    double sample(int kind,Vec p,Vec& grad) const {
        Vec r=(p-lo)*(1./spacing);
        int x=int(clip(r.x,0,sx-2)),y=int(clip(r.y,0,sy-2)),z=int(clip(r.z,0,sz-2));
        double u=clip(r.x-x,0,1),v=clip(r.y-y,0,1),w=clip(r.z-z,0,1);
        int s=int(kinds.size()), b=sx*s, c=sy*b;
        auto q=values.data()+((z*sy+y)*sx+x)*s+column[kind];
        auto lerp=[](double a,double d,double t){return a+(d-a)*t;};
        double a0=lerp(q[0],q[s],u),a1=lerp(q[b],q[b+s],u);
        double a2=lerp(q[c],q[c+s],u),a3=lerp(q[c+b],q[c+b+s],u);
        double h0=lerp(a0,a1,v),h1=lerp(a2,a3,v);
        grad={lerp(lerp(q[s]-q[0],q[b+s]-q[b],v),lerp(q[c+s]-q[c],q[c+b+s]-q[c+b],v),w),
              lerp(a1-a0,a3-a2,w),h1-h0};
        grad=grad*(1./spacing);
        return lerp(h0,h1,w);
    }
};
} // namespace rill
