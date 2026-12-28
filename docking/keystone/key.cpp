// Directional polar contacts and local side-chain response in the receptor frame.
// Charge, length and angular defaults are fixed. The exported observables are
// fitted later. No coordinates from another example enter this extension.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "../tributary/native/chemistry.hpp"
#include <string>

namespace py=pybind11;
namespace key {
using namespace rill;
using Array=py::array_t<double,py::array::c_style|py::array::forcecast>;
inline double gauss(double z) {return std::exp(-.5*z*z);}
inline double ramp(double x){x=clip(x,0.,1.);return x*x*(3-2*x);}
inline double saturate(double x){return 1.-std::exp(-x);}
inline bool carbon(int k){return k==C||k==Ar||k==Cp;}

struct Site {
    Vec p, out{}, inplane{};
    int k, res, group;
    bool main, het;
    bool donor, acceptor;
    int attached=0, hydrogens=0;
    double charge, old=0, depth=0;
    Site(Vec point,int type,int residue,int id,bool backbone=false,bool hetero=false)
        :p(point),k(type),res(residue),group(id),main(backbone),het(hetero),
          donor(info[type].donor),acceptor(info[type].acceptor),charge(info[type].q) {}
    void orient(const vector<Site>& atoms,const Ids& edge,const Graph& links,int index){
        attached=int(edge.size());
        if(!donor&&!acceptor)return;
        Vec sum{};
        for(int j:edge)sum+=(p-atoms[j].p).unit();
        out=sum.unit();
        if(attached==1){
            int parent=edge[0];
            for(int a:links[parent]) if(a!=index){
                Vec u=atoms[a].p-atoms[parent].p;
                u=u-out*out.dot(u);
                if(u.norm2()>.01){inplane=u.unit();break;}
            }
        }
    }
    // At a terminal donor use both trigonal hydrogens or the envelope of a
    // freely rotating X-H bond. A divalent aromatic N uses its bisector.
    double direction(Vec u,bool donating) const {
        if(out.norm2()<.25)return .65;
        const double c=clip(out.dot(u),-1.,1.);
        if(attached==1){
            const double a=std::abs(inplane.dot(u));
            if(donating){
                if((k==NH || (k==Np && (hydrogens==2||res==1))) && inplane.norm2()>.25)
                    return std::exp(10.*std::min(0.,.50*c+.8660254038*a-1.));
                return gauss((c-.35)/.32);
            }
            if(k==O || k==Om){
                double trig=.5*c+.8660254038*a;
                return gauss((c-.58)/.54)*(.46+.54*std::exp(3.2*std::min(0.,trig-1.)));
            }
            if(k==Na)return std::exp(4*(c-1.));
            return gauss((c-.42)/.52);
        }
        if(!donating && k==O)return ramp((c+.24)/.95);
        return std::exp((donating?9.:4.)*(c-1.));
    }
};
struct Bond {
    double radial=0, d=0, a=0, strength=0;
    bool ligandDonor=false;
    Bond(const Site& l,const Site& r, Vec u,double distance) {
        if(distance>4.3 || distance<1.2)return;
        const bool ld=l.donor && r.acceptor;
        const bool rd=r.donor && l.acceptor;
        if(!ld&&!rd)return;
        double length=(l.k==O||l.k==OH||l.k==Om) &&
                      (r.k==O||r.k==OH||r.k==Om) ? 2.72 : 2.92;
        radial=gauss((distance-length)/(distance<length?.28:.37));
        auto assign=[&](double hd,double ha,bool toProtein){
            double power=radial*hd*ha;
            if(power>strength) {
                d=hd;a=ha;strength=power;ligandDonor=toProtein;
            }
        };
        if(ld)assign(l.direction(u,true),r.direction(u*(-1),false),true);
        if(rd)assign(r.direction(u*(-1),true),l.direction(u,false),false);
    }
};
struct Contact {
    double attraction=0, overlap=0, hydrogen=0, salt=0, buried=0;
    double energy() const {
        return 5.5*overlap-.12*attraction-1.85*hydrogen-.56*salt+.07*buried;
    }
};
struct State {
    vector<Site> atoms;
    double displacement=0, internal=0, lost=0, rot=0, prior=0;
};
struct Residue{
    vector<State> states;
    Vec center{};
    double radius=0.;
};
struct Pocket {
    vector<Site> r;
    Graph edges,groups;
    vector<Residue> pocket;

    explicit Pocket(const Array& protein) {
        require(protein.ndim()==2 && protein.shape(1)==8 &&
                protein.shape(0)>0 && protein.shape(0)<200000,"Bad protein shape");
        auto x=protein.unchecked<2>();
        for(int i=0;i<int(x.shape(0));++i){
            for(int j=0;j<8;++j)require(std::isfinite(x(i,j))&&std::abs(x(i,j))<1.e6,"Bad protein value");
            int k=int(x(i,3)),id=int(x(i,6));
            require(0<=id && id<int(x.shape(0)) && k>=0 && k<Count,"Bad protein category");
            r.emplace_back(Vec{x(i,0),x(i,1),x(i,2)},k,int(x(i,4)),id,x(i,5)!=0,x(i,7)!=0);
            if(int(groups.size())<=id)groups.resize(id+1);
            groups[id].push_back(i);
        }
        edges.resize(r.size());
        // PDB input carries no bond list. Connect only atoms inside a residue
        // or peptide C-N neighbors. Exclude potential metal coordination.
        for(int i=0;i<int(r.size());++i)for(int j=0;j<i;++j){
            auto& a=r[i]; auto& b=r[j];
            const Vec diff=a.p-b.p;
            const double d2=diff.norm2();
            if(d2>64.)continue;
            if(a.group!=b.group){
                double v=ramp((64.-d2)/44.);
                a.depth+=v; b.depth+=v;
            }
            if(a.k==M||b.k==M)continue;
            bool peptide=(a.main&&b.main&&((a.k==Cp&&(b.k==NH||b.k==N))||
                         (b.k==Cp&&(a.k==NH||a.k==N))));
            double hi=(a.k==S||b.k==S)?2.02:1.88;
            if(d2>.65&&((peptide&&d2<2.6)||(a.group==b.group&&d2<hi*hi))){
                edges[i].push_back(j); edges[j].push_back(i);
            }
        }
        for(int i=0;i<int(r.size());++i){
            r[i].orient(r,edges[i],edges,i);
            r[i].depth=ramp((r[i].depth-5.)/59.);
        }
        for(const auto& members:groups)if(!members.empty())build(members);
    }

    void build(const Ids& ids){
        Residue res;
        for(int i:ids)res.center+=r[i].p;
        res.center=res.center*(1./ids.size());
        int ca=-1,cb=-1;
        Ids side;
        double radius=0;
        for(int i:ids){
            auto& atom=r[i];
            radius=std::max(radius,(atom.p-res.center).norm());
            if(atom.main && atom.k==C)ca=i;
            if(!atom.main)side.push_back(i);
        }
        if(ca>=0)for(int a:edges[ca])if(r[a].group==r[ca].group && !r[a].main && carbon(r[a].k))cb=a;
        bool mobile=ca>=0 && cb>=0 && side.size()>1 && r[ca].res!=14 && !r[ca].het;
        Ids others;
        for(int j=0;j<int(r.size());++j)if(r[j].group!=r[ids[0]].group&&
                (r[j].p-res.center).norm2()<sq(radius+8.)){
            if(mobile && r[j].k==S)for(int i:side)if(r[i].k==S&&
                 (r[j].p-r[i].p).norm2()<5.2) mobile=false;
            others.push_back(j);
        }
        vector<double> angles={0.};
        if(mobile)angles={0.,-9.,9.,-22.,22.};
        double baseRep=0.,baseHb=0.;
        for(double degrees:angles){
            State s;
            Vec pivot=mobile?r[cb].p:Vec{};
            Rotation spin(mobile?(pivot-r[ca].p).unit():Vec{1,0,0},degrees*pi/180.);
            double disp=0.,rep=0.,hb=0.;
            for(int i:ids){
                Site a=r[i];
                if(!a.main && mobile && degrees!=0.){
                    a.p=pivot+spin(a.p-pivot);
                    a.out=spin(a.out);a.inplane=spin(a.inplane);
                }
                res.radius=std::max(res.radius,(a.p-res.center).norm());
                disp+=(a.p-r[i].p).norm2();
                double occupied=0.;
                if(!a.main||a.donor||a.acceptor){
                    for(int j:others){
                        const auto& b=r[j];
                        Vec delta=b.p-a.p;
                        if(delta.norm2()>19.)continue;
                        double distance=std::max(1.e-6,delta.norm());
                        if(!a.main && mobile)
                            rep+=sq(positive(opt(a.k,b.k)*.87-distance));
                        if((a.donor&&b.acceptor)||(b.donor&&a.acceptor))
                            occupied+=Bond(a,b,delta*(1./distance),distance).strength;
                    }
                }
                a.old=std::min(1.,occupied);
                if(!a.main)hb+=a.old;
                s.atoms.push_back(a);
            }
            if(degrees==0.){baseRep=rep;baseHb=hb;}
            s.rot=std::abs(degrees)/22.;
            s.displacement=std::sqrt(disp/std::max<size_t>(1,side.size()));
            s.lost=baseHb-hb;
            s.internal=5.*(rep-baseRep)+1.6*s.lost;
            s.prior=.5*sq(degrees/12.)+.45*sq(s.displacement)+clip(s.internal,-1.,24.);
            res.states.push_back(s);
        }
        pocket.push_back(res);
    }
};


// Fixed columns. Caller always specifies which physical comparisons enter a fit.
enum Term {
    Radial, DonorAxial, AcceptorAxial, Directed, Strong, Broken,
    Main, FromLigand, Terminal, Charged, Acid, Basic, BackboneN, BackboneO,
    Ring, Internal, Free, Deep, Open, Lateral, Width, Mismatch,
    ProteinUnique, ProteinRedundant, ProteinBurial, ProteinUnhappy, ProteinShared,
    ProteinHidden, ProteinCompetition, ProteinLoss, LigandUnique, LigandRedundant,
    LigandBurial, LigandUnhappy, LigandDeep, LigandExposed, LigandIonic,
    LigandWeak, LigandWorst, LigandCovered, Dry, Amphiphile, Bridges, BridgeCost,
    Dipole, Electrostatic, IonField, BadField, SameSign, Opposite, ChargeDeep, ChargeEdge,
    SmoothAttraction, Repulsion, SideRep, MainRep, Nonpolar, Metal,
    Rigid, Unbound, Bound, Adjustment, Rms, Rotation, Cost, HbCost, NovelHb,
    Gain, Relief, Flexible, FlexMain, Lost, Clash, Excess, Disruption, Weakest,
    Best, Worst, BoundHb, MeanHb, Variation, Heterogeneous, Robust, Shifted,
    Residues, Stable, Mobile, SaltGain, HydrophobicGain, TopHb, Several, Disagree,
    Num
};
const char* names[]={
    "radial","donor_axial","acceptor_axial","directed","strong","broken",
    "main","from_ligand","terminal","ionic_hb","acid","basic","backbone_n","backbone_o",
    "aromatic","old_network","free_site","deep","open","lateral","wide","mismatch",
    "protein_unique","protein_redundant","protein_burial","protein_unhappy","protein_shared",
    "protein_hidden","protein_competition","protein_loss","ligand_unique","ligand_redundant",
    "ligand_burial","ligand_unhappy","ligand_deep","ligand_exposed","ligand_ionic",
    "ligand_weak","ligand_worst","ligand_covered","dry","amphiphile","bridges","bridge_cost",
    "dipole","electrostatic","ion_field","bad_field","same_sign","opposite","charge_deep","charge_edge",
    "dispersion","repulsion","side_repulsion","backbone_repulsion","nonpolar","metal",
    "rigid","unbound","bound","adjustment","displacement","rotation","cost","hb_cost","new_hb",
    "gain","relief","flexible","main","lost","clash","excess","disruption","weakest",
    "best","worst","bound_hb","mean_hb","variation","heterogeneous","robust","shifted",
    "residues","stable","mobile","salt_gain","nonpolar_gain","top_hb","multiple","disagree"
};
static_assert(sizeof(names)/sizeof(*names)==Num);
using Features=std::array<double,Num>;
struct Balance {
    double occupied=0, top=0, cover=0, buried=0, bridge=0;
};

double partial(const Site& a){
    if(a.k==Cp && a.main)return .40;
    if(a.k==NH && a.main)return .04;
    if(a.k==O)return -.40;
    if(a.k==OH)return -.18;
    if(a.k==Om)return -.64;
    if(a.k==Np)return a.res==1?.38:.78;
    if(a.k==Cp)return .28;
    if(a.k==NH)return -.05;
    if(a.k==NHx)return -.07;
    if(a.k==M)return 1.3;
    return 0.;
}
Contact interaction(const vector<Site>& ligand,const State& state, Features* output,
                    vector<Balance>& totals) {
    Contact value;
    for(const Site& b:state.atoms){
        double occ=0.,top=0.,hydrophobe=0.,burial=0.,overlap=0.,salt=0.;
        const bool polarB=b.donor||b.acceptor;
        for(int i=0;i<int(ligand.size());++i){
            const auto& a=ligand[i];
            Vec diff=b.p-a.p;
            double d2=diff.norm2();
            if(d2>49.)continue;
            double d=std::sqrt(std::max(d2,1.e-10));
            Vec unit=diff*(1./d);
            const bool polarA=a.donor||a.acceptor;
            const bool compatible=(a.donor&&b.acceptor)||(a.acceptor&&b.donor);
            double req=compatible?2.87:opt(a.k,b.k);
            double clash=positive(.94*req-d);
            overlap+=sq(clash);
            double packing=gauss((d-req)/.79);
            bool apolar=info[a.k].nonpolar && info[b.k].nonpolar;
            hydrophobe+=packing*(apolar?1.:.29);
            double cover=ramp((6.-d)/2.6);
            burial+=cover;
            double ion=a.charge*b.charge;
            salt-=ion*gauss((d-3.1)/1.45);
            Bond h(a,b,unit,d);
            occ+=h.strength;
            top=std::max(top,h.strength);
            if(!output)continue;
            auto& v=*output;
            auto& lig=totals[i];
            lig.cover+=cover;
            lig.buried+=b.depth*cover;
            lig.occupied+=h.strength;
            lig.top=std::max(lig.top,h.strength);
            v[SmoothAttraction]+=packing;
            v[Repulsion]+=sq(clash);
            v[b.main?MainRep:SideRep]+=sq(clash);
            if(apolar)v[Nonpolar]+=packing;
            if(b.k==M&&a.acceptor)v[Metal]+=gauss((d-2.22)/.46);
            if(h.radial>0.){
                const double s=h.strength;
                v[Radial]+=h.radial;
                v[DonorAxial]+=h.d*h.radial; v[AcceptorAxial]+=h.a*h.radial;
                v[Directed]+=s;v[Strong]+=s*s;
                v[Broken]+=positive(h.radial-s);
                v[Main]+=s*b.main; v[FromLigand]+=s*h.ligandDonor;
                v[Terminal]+=s*(a.attached==1);
                v[Charged]+=s*(std::abs(a.charge)>.42||std::abs(b.charge)>.42);
                v[Acid]+=s*(b.k==Om);v[Basic]+=s*(b.k==Np);
                v[BackboneN]+=s*(b.main&&b.donor);
                v[BackboneO]+=s*(b.main&&b.acceptor);
                v[Ring]+=s*(a.attached==2);
                v[Internal]+=s*b.old;v[Free]+=s*(1.-b.old);
                v[Deep]+=s*b.depth;v[Open]+=s*(1.-b.depth);
                v[Lateral]+=h.radial*std::sqrt(std::max(0.,h.a*h.d));
                v[Width]+=s*sq(d-2.9);
            }else if(!compatible&&polarA&&polarB)v[Mismatch]+=gauss((d-2.94)/.58);
            if(polarA && polarB && d>3.5 && d<6.1){
                double bridge=gauss((d-4.67)/.60)*
                    ramp(.64+a.out.dot(unit))*ramp(.64-b.out.dot(unit));
                lig.bridge+=bridge;
                v[BridgeCost]+=bridge*b.old;
            }
            if(polarA&&info[b.k].nonpolar)v[Amphiphile]+=packing;
            double field=-partial(b)*a.charge*ramp((7.-d)/3.)/std::max(d2,2.);
            v[Electrostatic]+=field;
            v[Dipole]+=field/std::max(d,1.);
            if(std::abs(b.charge)>.42)v[IonField]+=field;
            v[BadField]+=positive(-field);
            v[SameSign]+=positive(ion)*cover;
            v[Opposite]+=positive(-ion)*cover;
            v[ChargeDeep]+=field*b.depth;
            v[ChargeEdge]+=field*(1.-b.depth);
        }
        const double covered=saturate(burial/2.8);
        value.attraction+=hydrophobe; value.overlap+=overlap; value.salt+=salt;
        value.hydrogen+=top*(1.-.47*b.old)+.23*(occ-top);
        value.buried+=polarB*covered*(1.-top)*(1.-b.old);
        if(output && polarB){
            auto& v=*output;
            v[ProteinUnique]+=top;
            v[ProteinRedundant]+=occ-top;
            v[ProteinBurial]+=covered;
            v[ProteinUnhappy]+=covered*(1.-top)*(1.-b.old);
            v[ProteinShared]+=top*b.old;
            v[ProteinHidden]+=b.depth*covered*(1.-top)*(1.-b.old);
            v[ProteinCompetition]+=positive(occ+b.old-1.);
            v[ProteinLoss]+=positive(top-b.old);
        }
    }
    return value;
}

// Independent side-chain partitions, each compared to the unbound partition.
// The ligand never determines the list of side-chain configurations or priors.
void responsive(const vector<Site>& l, const Residue& residue,Features& v,vector<Balance>& total){
    const int n=int(residue.states.size());
    std::array<double,5> prior{},posterior{};
    std::array<Contact,5> contacts{};
    double freeZ=0.,boundZ=0.;
    double best=0.,worst=0.,peak=0.;
    for(int i=0;i<n;++i){
        const auto& s=residue.states[i];
        auto& c=contacts[i];
        c=interaction(l,s,i==0?&v:nullptr,total);
        const double cost=c.energy()-contacts[0].energy();
        best=std::min(best,cost+s.prior);
        worst=std::max(worst,cost-s.prior);
        peak=std::max(peak,c.hydrogen);
        prior[i]=std::exp(-s.prior);
        posterior[i]=std::exp(-s.prior-clip(cost,-32.,48.));
        freeZ+=prior[i];boundZ+=posterior[i];
    }
    const auto& ref=contacts[0];
    v[Rigid]+=ref.energy();
    const double shift=-std::log(boundZ/freeZ);
    v[Adjustment]+=shift;
    v[Flexible]+=ref.energy()+shift;
    v[Excess]+=positive(shift);
    v[Best]+=best;
    v[Worst]+=worst;
    v[TopHb]=std::max(v[TopHb],ref.hydrogen);
    v[Several]+=sq(ref.hydrogen);
    v[NovelHb]+=positive(peak-ref.hydrogen);
    v[Residues]+=saturate(ref.attraction*.35+ref.hydrogen);
    if(n==1)v[FlexMain]+=ref.hydrogen;
    double first=0.,second=0.,hb=0.;
    for(int i=0;i<n;++i){
        const auto& s=residue.states[i];
        const auto& c=contacts[i];
        const double w=posterior[i]/boundZ,u=prior[i]/freeZ;
        v[Unbound]+=u*c.energy();
        v[Bound]+=w*c.energy();
        v[Rms]+=(w-u)*s.displacement;
        v[Rotation]+=(w-u)*s.rot;
        v[Cost]+=(w-u)*s.internal;
        v[HbCost]+=(w-u)*s.lost;
        v[Disruption]+=(w-u)*positive(s.lost);
        v[Gain]+=w*positive(c.hydrogen-ref.hydrogen);
        v[Lost]+=w*positive(ref.hydrogen-c.hydrogen);
        v[Relief]+=w*positive(ref.overlap-c.overlap);
        v[Clash]+=w*positive(c.overlap-ref.overlap);
        v[SaltGain]+=w*(c.salt-ref.salt);
        v[HydrophobicGain]+=w*(c.attraction-ref.attraction);
        v[BoundHb]+=w*c.hydrogen;
        v[MeanHb]+=u*c.hydrogen;
        v[Robust]+=u*std::min(ref.hydrogen,c.hydrogen);
        v[Shifted]+=std::abs(w-u);
        v[Stable]+=w*(s.rot==0.)*c.hydrogen;
        v[Mobile]+=w*(s.rot!=0.)*c.hydrogen;
        first+=u*c.energy();second+=u*sq(c.energy());hb+=u*c.hydrogen;
    }
    v[Weakest]=std::max(v[Weakest],positive(shift));
    v[Variation]+=std::sqrt(positive(second-first*first));
    v[Heterogeneous]+=std::abs(hb-ref.hydrogen);
    v[Disagree]+=std::abs(first-ref.energy());
}

Features describe(const Pocket& protein, const vector<Site>& ligand) {
    Features v{};
    vector<Balance> a(ligand.size());
    for(const auto& res:protein.pocket){
        bool nearby=false;
        for(const auto& atom:ligand)if((atom.p-res.center).norm2()<=sq(res.radius+7.)){
            nearby=true;break;
        }
        if(nearby)responsive(ligand,res,v,a);
    }
    for(int i=0;i<int(a.size());++i){
        const auto& e=a[i];
        const auto& l=ligand[i];
        const double buried=saturate(e.cover/5.);
        const double deep=e.buried/(.001+e.cover);
        if(l.donor||l.acceptor){
            double unsat=buried*(1.-e.top);
            v[LigandUnique]+=e.top;
            v[LigandRedundant]+=e.occupied-e.top;
            v[LigandBurial]+=buried;
            v[LigandUnhappy]+=unsat;
            v[LigandDeep]+=e.top*deep;
            v[LigandExposed]+=(1.-e.top)*(1.-buried);
            v[LigandIonic]+=unsat*std::abs(l.charge);
            v[LigandWeak]+=e.top*(1.-e.top);
            v[LigandWorst]=std::max(v[LigandWorst],unsat);
            v[LigandCovered]+=saturate(2.5*e.occupied);
            v[Bridges]+=(1.-e.top)*saturate(e.bridge);
        }
        if(info[l.k].nonpolar)v[Dry]+=buried*deep;
    }
    return v;
}

Array measure(const Array& protein,const Array& ligand,const Graph& edges,const Array& coords){
    require(ligand.ndim()==2&&ligand.shape(1)==5&&ligand.shape(0)>0&&ligand.shape(0)<=160,
            "Invalid typed ligand");
    const int n=int(ligand.shape(0));
    require(int(edges.size())==n && coords.ndim()==3 && coords.shape(1)==n &&
            coords.shape(0)>0 && coords.shape(0)<10000 && coords.shape(2)==3,"Invalid pose input");
    for(const auto& a:edges)for(int j:a)require(j>=0&&j<n,"Invalid graph");
    Pocket pocket(protein);
    const int m=int(coords.shape(0));
    Array result({m,int(Num)});
    auto a=ligand.unchecked<2>(); auto x=coords.unchecked<3>();
    auto y=result.mutable_unchecked<2>();
    vector<Site> sites;
    for(int i=0;i<n;++i){
        for(int j=0;j<5;++j)require(std::isfinite(a(i,j))&&std::abs(a(i,j))<100,"Invalid ligand field");
        const int k=int(a(i,0)); require(k>=0&&k<Count,"Invalid ligand type");
        sites.emplace_back(Vec{},k,-1,i);
        auto& v=sites.back();v.hydrogens=int(a(i,1));v.donor=a(i,2)!=0;
        v.acceptor=a(i,3)!=0;v.charge=a(i,4);
    }
    for(int t=0;t<m;++t){
        for(int i=0;i<n;++i){
            auto& s=sites[i];
            s.p={x(t,i,0),x(t,i,1),x(t,i,2)};
            require(s.p.norm2()<1.e12,"Nonfinite ligand coordinate");
            s.inplane={};s.out={};
        }
        for(int i=0;i<n;++i)sites[i].orient(sites,edges[i],edges,i);
        auto data=describe(pocket,sites);
        for(int j=0;j<Num;++j)y(t,j)=data[j];
    }
    return result;
}
vector<std::string> labels(){
    vector<std::string> out;
    for(int i=0;i<Num;++i){
        std::string block=i<Rigid?"polar.":"response.";
        out.push_back(block+names[i]);
    }
    return out;
}

} // namespace key
PYBIND11_MODULE(_key,m){
    m.doc()="Independent side-chain partition sums and directional polar measurements";
    m.def("names",&key::labels);
    m.def("measure",&key::measure);
}
