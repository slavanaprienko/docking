#pragma once
#include "field.hpp"

namespace rill {
// Riemannian steps use a fresh tangent basis at the current pose. A vector
// consists of translation, axis-angle rotation and one angle per free bond.
// The preconditioner measures angles in approximate angstroms of displacement.
struct Objective {
    const Site& site;
    const Grid* grid;
    const Molecule& mol;
    Points gradient;
    bool soft;

    Objective(const Site& s,const Grid* g,const Molecule& m,bool gentle):
        site(s),grid(g),mol(m),gradient(m.initial.size()),soft(gentle) {}

    double evaluate(State& pose,Values& out) {
        const auto& p=pose.xyz;
        out.assign(6+mol.hinges.size(),0.);
        const Vec center=mean(p);
        Vec delta=center-site.center;
        Vec excess=delta-delta.clamp(site.half);
        double external=.012*delta.norm2()+2.*excess.norm2();
        // Keep all sites inside the interpolation domain during grid search.
        const Vec span=site.half+Vec{2.95,2.95,2.95};
        Vec distributed=(delta*.024+excess*4.)*(1./p.size());
        for(size_t i=0;i<p.size();++i) {
            Vec t=p[i]-site.center, c=t.clamp(span), diff=t-c;
            Vec g{};
            auto k=mol.types[i];
            double value=grid ? grid->sample(k,site.center+c,g) : site.direct(k,p[i],g);
            if(grid) {
                if(diff.x) g.x=0;
                if(diff.y) g.y=0;
                if(diff.z) g.z=0;
            }
            if(soft && value>0) {
                double u=std::sqrt(1.+value*2);
                value=u-1.;
                g=g*(1./u);
            }
            external+=value+2.*diff.norm2();
            gradient[i]=g+diff*4.+distributed;
        }
        double strain=0;
        for(auto pair:mol.pairs) {
            Vec d=p[pair.a]-p[pair.b];
            if(d.norm2()>=sq(pair.limit)) continue;
            double r=std::max(d.norm(),.01);
            double strength=soft ? 2.5 : 6.;
            strain+=strength*sq(r-pair.limit);
            Vec g=d*(2*strength*(r-pair.limit)/r);
            gradient[pair.a]+=g;
            gradient[pair.b]-=g;
        }
        Vec total{}, torque{};
        for(size_t i=0;i<p.size();++i) {
            total+=gradient[i];
            torque+=(p[i]-center).cross(gradient[i]);
        }
        out[0]=total.x; out[1]=total.y; out[2]=total.z;
        out[3]=torque.x*mol.spin_scale; out[4]=torque.y*mol.spin_scale; out[5]=torque.z*mol.spin_scale;
        for(size_t t=0;t<mol.hinges.size();++t) {
            auto& h=mol.hinges[t];
            Vec axis=(p[h.b]-p[h.a]).unit();
            Vec moment{};
            for(int j:h.moving) moment+=(p[j]-p[h.b]).cross(gradient[j]);
            double strength=h.period==6 ? .042 : .22;
            // Share the preference between the supplied conformer and ideal
            // periodic angles. Aryl-sp3 angles have only a weak reference term.
            double period=h.period, u=period*pose.angle[t], v=u+period*h.phase;
            double sign=h.period==3 ? -1. : 1.;
            double iso=h.period==6 ? 0. : .45;
            strain+=strength*(1-(1-iso)*std::cos(u)-iso*sign*std::cos(v));
            double deriv=strength*period*((1-iso)*std::sin(u)+iso*sign*std::sin(v));
            out[6+t]=(axis.dot(moment)+deriv)*h.scale;
        }
        pose.internal=strain;
        return pose.energy=external+strain;
    }
    void step(State& q,const Values& dir,double length) const {
        Vec shift{dir[0],dir[1],dir[2]},rotate{dir[3],dir[4],dir[5]};
        Vec c=mean(q.xyz);
        q.place(Rotation(rotate*(length*mol.spin_scale)),c,c+shift*length);
        for(size_t t=0;t<mol.hinges.size();++t)
            q.turn(mol,int(t),length*mol.hinges[t].scale*dir[t+6]);
    }
};

inline double dot(const Values& x,const Values& y) {
    return std::inner_product(x.begin(),x.end(),y.begin(),0.);
}
inline void axpy(Values& y,double a,const Values& x) {
    for(size_t i=0;i<x.size();++i) y[i]+=a*x[i];
}

struct Update { Values s,y; double inv,alpha; };

// Limited memory BFGS with an Armijo backtrack. Reject curvature from kinks
// on grid boundaries and never replace a pose by a worse trial.
inline int minimize(Objective& objective,State& pose,int iters) {
    constexpr int memory=7;
    std::array<Update,memory> hist;
    Values g,gn,d;
    State trial;
    double f=objective.evaluate(pose,g),scale=.055;
    int recorded=0,step=0;
    for(;step<iters;++step) {
        if(dot(g,g)<1e-5) break;
        d=g;
        const int oldest=std::max(0,recorded-memory);
        for(int j=recorded-1;j>=oldest;--j) {
            auto& h=hist[j%memory];
            h.alpha=dot(h.s,d)*h.inv;
            axpy(d,-h.alpha,h.y);
        }
        for(auto& x:d) x*=scale;
        for(int j=oldest;j<recorded;++j) {
            auto& h=hist[j%memory];
            axpy(d,h.alpha-dot(h.y,d)*h.inv,h.s);
        }
        for(auto& x:d) x=-x;
        double slope=dot(d,g);
        if(!(slope<0)) break;
        double length=std::min(1.,2.25/std::sqrt(dot(d,d)));
        int back=0;
        for(;back<9;++back) {
            trial=pose;
            objective.step(trial,d,length);
            double fn=objective.evaluate(trial,gn);
            if(fn<=f+1e-4*length*slope) break;
            length*=.5;
        }
        if(back==9) break;
        std::swap(trial,pose);
        double decrease=f-pose.energy;
        f=pose.energy;
        if(decrease<1e-6) break;
        std::swap(g,gn);
        // gn is the old gradient. Transport the global rigid axes identically
        // and the torsions in their own intrinsic coordinates.
        for(size_t k=0;k<d.size();++k) { d[k]*=length; gn[k]=g[k]-gn[k]; }
        double sy=dot(d,gn), yy=dot(gn,gn);
        if(sy>1e-8 && yy>1e-10) {
            auto& h=hist[recorded%memory];
            h.s=d; h.y=gn; h.inv=1./sy;
            scale=clip(sy/yy,.0003,.9);
            ++recorded;
        }
    }
    return step;
}
} // namespace rill
