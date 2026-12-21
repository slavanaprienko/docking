#include "rigid_api.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

constexpr double cutoff = 7.15;
constexpr double cell_width = cutoff;
constexpr std::size_t radial = 0, identity = 48, pack = 69, polar = 87, competition = 99, ionic = 109;
constexpr std::size_t channels = 117, extensions = 13;
constexpr std::size_t rec_stride = 30, lig_stride = 7, geom_stride = 6;

struct Vec {
    double x, y, z;
    explicit Vec(const double *v) : x(v[0]), y(v[1]), z(v[2]) {}
    Vec(double a = 0, double b = 0, double c = 0) : x(a), y(b), z(c) {}
    Vec operator-(const Vec &v) const { return {x-v.x, y-v.y, z-v.z}; }
    Vec operator-() const { return {-x,-y,-z}; }
    Vec operator*(double f) const { return {x*f, y*f, z*f}; }
    Vec &operator+=(const Vec &v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    double dot(const Vec &v) const { return x*v.x+y*v.y+z*v.z; }
    double squared() const { return dot(*this); }
};

double sq(double x) { return x*x; }
double ramp(double v, double lo, double hi) { return std::clamp((v-lo)/(hi-lo), 0., 1.); }
double bell(double v, double center, double width) { return std::exp(-.5 * sq((v-center)/width)); }
double h_range(double r) { return ramp(r,2.1,2.66)*ramp(r,4.05,3.05); }

struct Bin {
    std::int64_t x, y, z;
    bool operator==(const Bin &) const = default;
};
struct BinHash {
    std::size_t operator()(const Bin &c) const
    {
        return std::uint64_t(c.x)*0x9e3779b185ebca87ULL ^ std::uint64_t(c.y)*0xc2b2ae3d27d4eb4fULL
             ^ std::uint64_t(c.z)*0x165667b19e3779f9ULL;
    }
};
Bin bin(Vec p)
{
    return {std::int64_t(std::floor(p.x/cell_width)), std::int64_t(std::floor(p.y/cell_width)),
            std::int64_t(std::floor(p.z/cell_width))};
}

enum R : unsigned {
    r_axis=0, r_normal=3, r_hydrogen=6, r_degree=15, r_lone_pair=16, r_radius, r_charge, r_donor,
    r_acceptor, r_backbone, r_metal, r_hydrophobic, r_used_d, r_used_a, r_burial, r_kind, r_residue, r_bits
};
enum L : unsigned { l_degree, l_lone_pair, l_radius, l_charge, l_donor, l_acceptor, l_hydrophobic };

struct Directions { double d, a; };
Directions orientation(Vec toward, Vec axis, double degree, double lp, Vec normal, const double *h)
{
    if (!h && axis.squared() <= .25*.25)
        return {.40,.40};
    const bool known = axis.squared() > .25*.25;
    const double exterior = toward.dot(axis);
    double donor = known ? ramp(exterior, -.25, degree == 1 ? .32 : .75) : .40;
    if (h) {
        const Vec a(h), b(h+3), c(h+6);
        if (a.squared() > .25 || b.squared() > .25 || c.squared() > .25)
            donor = ramp(std::max({a.dot(toward), b.dot(toward), c.dot(toward)}), .35, .92);
    }
    if (!known)
        return {donor, .40};
    const double acceptor = lp == 2
        ? ramp(exterior, -.05, .73) * (1. - .75*ramp(std::abs(toward.dot(normal)), .22, .80))
        : lp == 1 ? bell(exterior,.58,.41)*ramp(exterior,-.28,.13) : ramp(exterior,-.28,.68);
    return {donor, acceptor};
}

struct Record {
    std::size_t atom, rec;
    double available_d, available_a;
    double orient_rec_d, orient_rec_a, cover;
};

struct ResidueStats {
    double min = cutoff, shell = 0, hydrophobic = 0, metal = 0, max_overlap = 0,
        donor = 0, acceptor = 0, polar = 0, bb_shell = 0, sc_shell = 0;
};

struct Kernel {
    const std::size_t nrec, natom, nresidue;
    const double *const rec_xyz, *const rec_meta, *const ligand;
    std::unordered_map<Bin, std::vector<std::size_t>, BinHash> grid;
    std::vector<std::array<double,channels>> out;
    std::vector<float> best_to_don, best_to_acc;
    std::vector<Record> pending;
    std::vector<std::size_t> touched;
    std::vector<unsigned> seen;
    std::vector<ResidueStats> per_residue;
    unsigned stamp = 0;

    Kernel(std::size_t nr, const double *rx, const double *rm, std::size_t nres,
           std::size_t nl, const double *l, bool extend)
        : nrec(nr), natom(nl), nresidue(nres), rec_xyz(rx), rec_meta(rm), ligand(l), out(nl),
          best_to_don(nr), best_to_acc(nr), seen(extend ? nres : 0), per_residue(extend ? nres : 0)
    {
        for (std::size_t i=0; i<nrec; ++i)
            grid[bin(Vec(rec_xyz+3*i))].push_back(i);
    }

    template<class Visit> void nearby(Vec p, Visit visit) const
    {
        const Bin c=bin(p);
        for (int i=-1; i<2; ++i)
            for (int j=-1; j<2; ++j)
                for (int k=-1; k<2; ++k) {
                    const auto it=grid.find({c.x+i,c.y+j,c.z+k});
                    if (it == grid.end())
                        continue;
                    for (auto index : it->second) {
                        const Vec delta=Vec(rec_xyz+3*index)-p;
                        const double d2=delta.squared();
                        if (d2<=cutoff*cutoff)
                            visit(index, delta, std::sqrt(d2));
                    }
                }
    }

    void atom(std::size_t i, const double *xyz, const double *geom, float *ext)
    {
        const auto *l=ligand+i*lig_stride;
        const Vec point(xyz+3*i), axis(geom+i*geom_stride), normal(geom+i*geom_stride+3);
        auto &o=out[i];
        o.fill(0.);
        o[pack]=o[pack+1]=o[pack+17]=static_cast<float>(cutoff);
        Vec sum_dir;
        std::array<double,6> second{};
        double mass=0, bound=0;
        if (ext) {
            touched.clear();
            if (++stamp==0) {
                std::fill(seen.begin(),seen.end(),0);
                ++stamp;
            }
        }
        nearby(point,[&](std::size_t j, Vec delta, double r) {
            const auto *c=rec_meta+j*rec_stride;
            const Vec u=delta*(1./std::max(r,1.e-8));
            const double taper=ramp(r,cutoff,6.15), shell=ramp(r,6.10,3.45), axial=u.dot(axis);
            mass+=shell;
            sum_dir+=u*shell;
            second[0]+=shell*u.x*u.x; second[1]+=shell*u.y*u.y; second[2]+=shell*u.z*u.z;
            second[3]+=shell*u.x*u.y; second[4]+=shell*u.x*u.z; second[5]+=shell*u.y*u.z;
            const std::array<double,4> g = {bell(r,2.85,.40)*taper, bell(r,3.75,.54)*taper,
                                             bell(r,4.90,.73)*taper, bell(r,6.30,.79)*taper};
            auto mask=static_cast<std::uint32_t>(c[r_bits]);
            while (mask) {
                const auto type=std::countr_zero(mask);
                for (std::size_t k=0; k<g.size(); ++k)
                    o[radial+4*type+k]+=g[k];
                mask &= mask-1;
            }
            o[identity+static_cast<std::size_t>(c[r_kind])]+=shell*ramp(r,2.15,3.);
            const bool rp=c[r_donor] || c[r_acceptor];
            double placed_d=0, placed_a=0;
            if (rp && r<4.55) {
                const auto ld=orientation(u,axis,l[l_degree],l[l_lone_pair],normal,nullptr);
                const auto rd=orientation(-u,Vec(c+r_axis),c[r_degree],c[r_lone_pair],
                                          Vec(c+r_normal),c+r_hydrogen);
                const bool gd=l[l_donor] && c[r_acceptor];
                const bool ga=l[l_acceptor] && c[r_donor];
                const double envelope=h_range(r);
                placed_d=gd*envelope*ld.d*rd.a;
                placed_a=ga*envelope*ld.a*rd.d;
                const std::size_t bb=c[r_backbone] ? 0 : 3;
                o[polar+bb]+=gd*envelope;
                o[polar+bb+1]+=placed_d;
                o[polar+bb+2]=std::max(o[polar+bb+2],placed_d);
                o[polar+6+bb]+=ga*envelope;
                o[polar+7+bb]+=placed_a;
                o[polar+8+bb]=std::max(o[polar+8+bb],placed_a);
                const double avail_d=(1.f-static_cast<float>(c[r_used_d]))*c[r_burial];
                const double avail_a=(1.f-static_cast<float>(c[r_used_a]))*c[r_burial];
                const double open_a=placed_d*avail_a, open_d=placed_a*avail_d;
                const double open=std::max(open_a,open_d);
                const double used=std::max(placed_d*c[r_used_a], placed_a*c[r_used_d]);
                o[competition]=std::max(o[competition],open);
                o[competition+1]+=open;
                o[competition+2]=std::max(o[competition+2],used);
                o[competition+3]+=used;
                o[competition+6]+=open_d;
                o[competition+7]+=open_a;
                bound=std::max(bound,std::max(placed_d,placed_a));
                const double cover=ramp(r,4.50,2.85);
                if (cover > 0. && (avail_d > 0. || avail_a > 0.))
                    pending.push_back({i,j,avail_d*c[r_donor],avail_a*c[r_acceptor],rd.d,rd.a,cover});
                best_to_don[j]=std::max(best_to_don[j],static_cast<float>(placed_a));
                best_to_acc[j]=std::max(best_to_acc[j],static_cast<float>(placed_d));
                if (((l[l_donor] && c[r_donor]) || (l[l_acceptor] && c[r_acceptor])) && !(gd || ga))
                    o[ionic+7]+=envelope;
            }
            const double hydro=c[r_hydrophobic]*bell(r,4.05,.75);
            const double overlap=std::max(0.,l[l_radius]+c[r_radius]-r);
            const double attenuated=std::max(0.,overlap-(c[r_metal] ? .96 : .48));
            const double metal=c[r_metal]*l[l_acceptor]*bell(r,2.24,.43);
            o[pack]=std::min(o[pack],r);
            if (rp)
                o[pack+1]=std::min(o[pack+1],r);
            o[pack+2]+=ramp(r,4.45,3.35);
            o[pack+7]+=shell*ramp(axial,.10,.87);
            o[pack+8]+=shell*ramp(-axial,.10,.87);
            o[pack+9]+=shell*ramp(std::abs(axial),.85,.15);
            o[pack+10]+=hydro;
            o[pack+11]+=hydro*l[l_hydrophobic];
            o[pack+12]=std::max(o[pack+12],overlap);
            o[pack+13]+=sq(attenuated);
            o[pack+14]+=attenuated>.50;
            o[pack+15]=std::max(o[pack+15],metal);
            if (c[r_backbone])
                o[pack+17]=std::min(o[pack+17],r);
            const double q=c[r_charge], product=q*l[l_charge];
            const double contact=bell(r,3.35,.95)*taper;
            const double potential=q*std::exp(-r/3.8)/std::max(r,2.);
            const double opposite=contact*(product<0)*std::abs(q);
            o[ionic]+=contact*(q>0)*q;
            o[ionic+1]+=contact*(q<0)*(-q);
            o[ionic+2]+=potential;
            o[ionic+3]+=potential*axial;
            o[ionic+4]=std::max(o[ionic+4],opposite);
            o[ionic+5]+=opposite;
            o[ionic+6]+=contact*(product>0)*std::abs(q);
            if (ext) {
                const auto id=static_cast<std::size_t>(c[r_residue]);
                if (seen[id]!=stamp) {
                    seen[id]=stamp;
                    touched.push_back(id);
                    per_residue[id]=ResidueStats{};
                }
                auto &s=per_residue[id];
                s.min=std::min(s.min,r);
                s.shell+=shell;
                s.hydrophobic+=hydro;
                s.metal=std::max(s.metal,metal);
                s.max_overlap=std::max(s.max_overlap,overlap);
                s.polar=std::max({s.polar,placed_a,placed_d});
                if (c[r_backbone])
                    s.bb_shell+=shell;
                else {
                    s.sc_shell+=shell;
                    s.donor=std::max(s.donor,placed_d);
                    s.acceptor=std::max(s.acceptor,placed_a);
                }
            }
        });
        const double normalizer=std::max(mass,1.e-8);
        const double anisotropy=std::sqrt(sum_dir.squared())/normalizer;
        const double burial=ramp(mass,2.3,8.)*ramp(1.-anisotropy,.14,.69);
        const double moment=(sq(second[0])+sq(second[1])+sq(second[2])+
                             2*(sq(second[3])+sq(second[4])+sq(second[5])))/sq(normalizer);
        o[pack+3]=mass;
        o[pack+4]=anisotropy;
        o[pack+5]=burial;
        o[pack+6]=moment;
        const float satisfied=static_cast<float>(std::max(bound,o[pack+15]));
        o[pack+16]=(l[l_donor] || l[l_acceptor]) * burial * (1.f-satisfied);
        if (ext)
            residue_stats(ext);
    }

    void residue_stats(float *ext) const
    {
        std::array<double,extensions> x{};
        double closest=cutoff, next=cutoff, total=0., squares=0.;
        for (auto id : touched) {
            const auto &s=per_residue[id];
            x[0]+=s.min<=3.5;
            x[1]+=s.min<=5.;
            if (s.min<closest) {
                next=closest;
                closest=s.min;
            } else {
                next=std::min(next,s.min);
            }
            x[3]=std::max(x[3],s.shell);
            total+=s.shell;
            squares+=sq(s.shell);
            x[5]+=s.donor;
            x[6]+=s.acceptor;
            x[7]+=s.polar;
            x[8]+=s.metal;
            x[9]=std::max(x[9],s.hydrophobic);
            x[10]=std::max(x[10],s.max_overlap);
            x[11]=std::max(x[11],s.bb_shell);
            x[12]=std::max(x[12],s.sc_shell);
        }
        x[2]=next;
        x[4]=squares>0. ? sq(total)/squares : 0.;
        std::copy(x.begin(),x.end(),ext);
    }

    void run(std::size_t poses, const double *xyz, const double *geom, float *dest, float *ext)
    {
        for (std::size_t p=0; p<poses; ++p) {
            pending.clear();
            std::fill(best_to_don.begin(),best_to_don.end(),0.f);
            std::fill(best_to_acc.begin(),best_to_acc.end(),0.f);
            for (std::size_t i=0; i<natom; ++i)
                atom(i,xyz+p*natom*3,geom+p*natom*geom_stride,ext ? ext+(p*natom+i)*extensions : nullptr);
            for (const auto &r : pending) {
                auto &o=out[r.atom];
                const double d=r.cover*r.orient_rec_d*r.available_d*(1.f-best_to_don[r.rec]);
                const double a=r.cover*r.orient_rec_a*r.available_a*(1.f-best_to_acc[r.rec]);
                const double both=std::max(d,a);
                o[competition+4]=std::max(o[competition+4],both);
                o[competition+5]+=both;
                o[competition+8]+=d;
                o[competition+9]+=a;
            }
            for (std::size_t i=0; i<natom; ++i)
                std::copy(out[i].begin(),out[i].end(),dest+(p*natom+i)*channels);
        }
    }
};

}  // namespace

FD_RIGID_API int fixed_dock_contest_contacts(
    std::size_t nrec, const double *rxyz, const double *rmeta, std::size_t nresidue,
    std::size_t natom, const double *lmeta, std::size_t poses, const double *xyz, const double *geometry,
    float *out, float *ext)
{
    try {
        Kernel(nrec,rxyz,rmeta,nresidue,natom,lmeta,ext!=nullptr).run(poses,xyz,geometry,out,ext);
        return 0;
    } catch (...) {
        return 1;
    }
}
