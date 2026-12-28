#pragma once
#include "minimize.hpp"

namespace rill {
inline bool lower(const State& a,const State& b) { return a.energy<b.energy; }

// Keep independent basins alive as the walk descends. The centroid bound is
// exact for any atom permutation. No fitted model participates in sampling.
inline vector<State> thin(vector<State> states,const Molecule& mol,int n,double radius) {
    vector<State> keep;
    Points centers;
    std::stable_sort(states.begin(),states.end(),lower);
    for(auto& p:states) {
        Vec c=mean(p.xyz);
        bool novel=true;
        for(size_t j=0;j<keep.size();++j) {
            if((c-centers[j]).norm2()>=sq(radius)) continue;
            if(distance2(p.xyz,keep[j].xyz,mol.symmetry,sq(radius))<sq(radius)) {
                novel=false; break;
            }
        }
        if(novel) {
            centers.push_back(c);
            keep.push_back(std::move(p));
            if(int(keep.size())==n) break;
        }
    }
    return keep;
}

struct Search {
    const Site& site;
    const Molecule& mol;
    Stream rng;
    Grid grid;
    Objective soft, hard, direct;
    Ids anchors;
    int attempts=0;
    Search(const Site& s,const Molecule& m,std::uint64_t seed,double spacing):
        site(s),mol(m),rng{seed},grid(s,m,spacing),soft(s,&grid,m,true),hard(s,&grid,m,false),
        direct(s,nullptr,m,false) {
        for(int i=0;i<int(mol.types.size());++i) {
            int k=mol.types[i];
            if(!grid.minima[grid.column[k]].empty()) {
                anchors.push_back(i);
                if(polar(k)) { anchors.push_back(i); anchors.push_back(i); }
            }
        }
    }

    void rotate_bond(State& q,int i) {
        auto& h=mol.hinges[i];
        int period=h.period;
        double angle=2*pi*(1+rng.index(period-1))/period;
        // Some linkers have an appreciable gauche shift or a nonplanar biaryl.
        q.turn(mol,i,angle+rng.between(-.27,.27));
    }

    void place(State& q,int mode) {
        Rotation spin=rng.uniform_rotation();
        if(mode>=2 && !anchors.empty()) {
            int i=anchors[rng.index(int(anchors.size()))];
            auto& sites=grid.minima[grid.column[mol.types[i]]];
            Vec a=sites[std::min(int(sites.size()-1),int(sq(rng.unit())*sites.size()))];
            Vec entry=q.xyz[i];
            q.place(spin,entry,a);
            if(mode>=3 && anchors.size()>1) {
                // Align a second atom with a compatible field minimum, leaving
                // the twist random. Avoid constraining adjacent bond angles.
                int j=anchors[rng.index(int(anchors.size()))];
                Vec v=q.xyz[j]-a;
                if(v.norm()<2.6) return;
                auto& other=grid.minima[grid.column[mol.types[j]]];
                Vec target{};
                double best=2.;
                for(auto b:other) {
                    double error=std::abs((b-a).norm()-v.norm())+.35*rng.unit();
                    if(error<best) { target=b-a; best=error; }
                }
                if(target.norm2()>1.) {
                    Vec axis=v.cross(target);
                    if(axis.norm2()>1e-10)
                        q.place(Rotation(axis.unit(),std::atan2(axis.norm(),v.dot(target))),a,a);
                }
            }
        } else {
            Vec delta=mode==0 ? rng.ball(3.5) : rng.ball(.95).product(site.half);
            q.place(spin,mean(q.xyz),site.center+delta);
        }
    }

    State start(int i) {
        State q{mol.initial,Values(mol.hinges.size(),0.)};
        const double rate=(i%4)*.27;
        for(size_t k=0;k<mol.hinges.size();++k) if(rng.unit()<rate) rotate_bond(q,int(k));
        place(q,rng.index(5));
        return q;
    }
    void mutate(State& q) {
        int choice=rng.index(10);
        Vec c=mean(q.xyz);
        if(choice<2 || mol.hinges.empty()) {
            if(choice==0) place(q,rng.index(5));
            else {
                double a=choice<=2 ? pi : .85;
                q.place(Rotation(rng.ball(a)),c,c+rng.ball(1.9));
            }
        } else {
            int count=1+int(choice>=6 && mol.hinges.size()>=3)+int(choice>=9 && mol.hinges.size()>=6);
            while(count-->0) rotate_bond(q,rng.index(int(mol.hinges.size())));
            if(choice>=7) q.place(Rotation(rng.ball(.63)),c,c+rng.ball(1.2));
        }
    }

    vector<State> run(int breadth,int rounds,int limit) {
        vector<State> candidates;
        for(int i=0;i<breadth*2;++i) {
            State q=start(i);
            minimize(soft,q,19);
            candidates.push_back(std::move(q));
            ++attempts;
        }
        auto basin=thin(std::move(candidates),mol,breadth,1.3);
        for(auto& q:basin) minimize(hard,q,33);
        basin=thin(std::move(basin),mol,breadth,.88);

        for(int r=0;r<rounds;++r) {
            vector<State> pool=basin;
            for(int i=0;i<breadth;++i) {
                bool restart=(i%9==8);
                State q=restart ? start(i+r) : basin[std::min(int(basin.size())-1,
                    int(sq(rng.unit())*basin.size()))];
                if(!restart) mutate(q);
                minimize(soft,q,12);
                minimize(hard,q,23);
                pool.push_back(std::move(q));
                ++attempts;
            }
            // Early iterations preserve distant orientations. Later ones
            // resolve smaller changes to torsional states within each basin.
            double radius=.62+.56*(rounds-r-1)/rounds;
            basin=thin(std::move(pool),mol,breadth,radius);
        }
        int shortlist=std::min(int(basin.size()),limit*2);
        basin.resize(shortlist);
        for(auto& q:basin) minimize(direct,q,33);
        return thin(std::move(basin),mol,limit,.38);
    }
};
} // namespace rill
