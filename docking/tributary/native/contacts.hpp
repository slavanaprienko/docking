#pragma once
#include "chemistry.hpp"
#include "field.hpp"
#include <string>

namespace rill {
using std::string;
using Names=vector<string>;

// Each term is a sum, extremum or smooth coverage count over a single pose.
// Every coefficient maps to one named observable. No fit is used here.
struct Layout {
    Names names;
    int add(const string& prefix, std::initializer_list<string> parts) {
        int start=int(names.size());
        for(auto& p:parts) names.push_back(prefix+"."+p);
        return start;
    }
    // Categories are broader than the field's types to keep rare pairs pooled.
    static constexpr int bin[Count]={0,1,2,3,3,4,5,6,7,8,9,9,10,10,9,3,9};
    static constexpr int prot_bin[Count]={0,1,2,3,3,4,5,6,7,8,9,9,9,9,10,4,9};
    int base,physics,internal,serial,lig_rest,lig_local;
    int rad[11][11],atom[11],shell[21],torsion[3];
    Layout() {
        base=add("pose",{"energy","external","strain","box_offset","offset_sq","offset_max",
                         "radius","end_to_end","center_atom_mean","outer","inner","wall"});
        physics=add("contact",{"compression","compression_sq","severe","strongest_clash",
            "vdw","lipophilic","hb","hb_direction","donor","acceptor","metal","metal_angular",
            "opposite_charge","same_charge","screened","polar_nonpolar","like_polar","aromatic",
            "halogen_polar","halogen_axial","cofactor_clash","backbone_hb","sidechain_hb",
            "burial","interface","facing","concave","bad_angle","tight","distant","backbone",
            "sidechain","receptor_polar","receptor_hydrophobic","receptor_charged","hb_short",
            "hb_ideal","hb_long","apolar_tight","apolar_broad","neutral_polar","buried_hb",
            "cation_pi","pi_edge","ionic_hb","contact_density","steric_variance"});
        internal=add("intra",{"compression","clash","max_clash","attraction","hbond","charge",
                              "folded","long_range","polar_approach","repulsion","worst_torsion"});
        serial=add("site",{"n_contact","n_buried","n_hbond","n_unpaired","contacted_residues",
                           "residue_concentration","contacted_atoms","proximity_max","proximity_min",
                           "depth_max","depth_min","depth_sd","mean_polar_depth","mean_apolar_depth",
                           "weakest_atom","exposed_polar","exposed_carbon","best_atom",
                           "n_partners","mean_gap","worst_gap","weakest_polar","ligand_exposed"});
        lig_rest=add("packing",{"home","dense","void","wet","polar_frustration","isolated_polar",
                                 "positive_shell","negative_shell","charged_solvation","neutral_solvation"});
        lig_local=add("geometry",{"hb_donor_angle","hb_acceptor_angle","unmatched_protein",
                                   "cavity_balance","surface_agreement","lateral",
                                   "repulsion_backbone","repulsion_sidechain","polar_axis"});
        const char* types[]={"C","ar","Cp","NH","Na","N+","O","OH","O-","SP","X"};
        const char* ptypes[]={"C","ar","Cp","NH","His","N+","O","OH","O-","S","metal"};
        for(int a=0;a<11;++a) {
            for(int b=0;b<11;++b)
                rad[a][b]=add(string("pair.")+types[a]+"-"+ptypes[b],{"near","fit","shell"});
            atom[a]=add(string("atom.")+types[a],{"buried","contacts","pressure","distance","facing",
                 "dispersion","matched","exposed","dense","concave","polar_shell","overlap"});
        }
        const char* res[]={"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU",
                          "LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","other"};
        for(int b=0;b<21;++b) shell[b]=add(string("residue.")+res[b],
            {"tight","loose","backbone","polar","hb","hydrophobic","clash"});
        for(int p=0;p<3;++p) torsion[p]=add(string("torsion.")+std::to_string((p==0)?2:(p==1?3:6)),
            {"shift","large","periodic","torsion_1","torsion_2","torsion_3","torsion_4"});
    }
};

inline const Layout& layout() {
    static const Layout l;
    return l;
}
inline double bell(double x,double center,double scale) {
    return std::exp(-sq((x-center)/scale));
}
inline double facing(double projection,int degree) {
    // A single bond leaves an azimuthal cone of possible hydrogen/lone-pair directions.
    return degree==1 ? clip(.6+projection,.0,1.) : clip(.25+projection,.0,1.);
}

// Smooth fraction of a solvent sphere around atom a hidden by sphere b.
// The sum is used as a coverage index, not an exact exposed area.
inline double cap(double d,double a,double b) {
    double r=a+1.4, t=b+1.4;
    return clip((sq(t)-sq(r-d))/(4*r*d),0.,1.);
}

inline Values describe(const Molecule& mol,const Site& site,const State& pose) {
    auto& l=layout();
    Values v(l.names.size(),0.);
    double* base=&v[l.base],*w=&v[l.physics],*in=&v[l.internal],*s=&v[l.serial],
          *pk=&v[l.lig_rest],*geo=&v[l.lig_local];
    auto& xyz=pose.xyz;
    Vec centroid=mean(xyz);
    Vec delta=centroid-site.center;
    base[0]=pose.energy; base[1]=pose.energy-pose.internal; base[2]=pose.internal;
    base[3]=delta.norm(); base[4]=delta.norm2();
    base[5]=std::max({std::abs(delta.x)/site.half.x,std::abs(delta.y)/site.half.y,std::abs(delta.z)/site.half.z});
    Values res_coverage(site.protein.size()+1,0.), rec_coverage(site.protein.size(),0.);
    s[8]=s[10]=s[14]=s[21]=1.e4;
    double depth_sum=0,depth_sq=0;
    int npolar=0;
    for(int a=0;a<int(xyz.size());++a) {
        int k=mol.types[a], bin=l.bin[k];
        auto& ka=info[k];
        Vec x=xyz[a], dir=outward(xyz,a,mol.edges[a]);
        double rsite=(x-site.center).norm();
        base[6]+=(x-centroid).norm2();
        base[8]+=rsite; base[9]=std::max(base[9],rsite); base[10]+=bell(rsite,0,4.);
        Vec shift=x-site.center;
        base[11]+=(shift-shift.clamp(site.half)).norm();
        for(int b=0;b<a;++b) base[7]=std::max(base[7],(x-xyz[b]).norm2());
        double* local=&v[l.atom[bin]];
        double nearest=3., depth=0., coverage=0., tight=0., score=0., matched=0.;
        double exposed=0., polar_env=0., charge=0., opposite=0., radius=ka.radius;
        Vec shell_normal{};
        for(int j:site.nearby(x)) {
            const Atom& atom=site.protein[j];
            Vec toward=atom.xyz-x;
            double d2=toward.norm2();
            if(d2>=sq(cutoff)) continue;
            double d=std::sqrt(std::max(.01,d2));
            int b=atom.kind;
            auto& kb=info[b];
            double optimal=opt(k,b), gap=d-optimal, clash=positive(-gap-.12);
            nearest=std::min(nearest,gap);
            Vec t=toward*(1./d);
            double f=dir.dot(t), g=-atom.direction.dot(t);
            double fa=facing(f,int(mol.edges[a].size())),fb=facing(g,atom.degree);
            double h=hydrogen(k,b) ? bell(d,2.91,.45) : 0.;
            double hb=h*fa*fb;
            double contact=bell(gap,.12,.67);
            double loose=bell(gap,.68,1.36);
            double fringe=bell(gap,1.62,1.0);
            double buried=cap(d,radius,kb.radius);
            double area=buried*radius*radius;
            double nonpolar=(ka.nonpolar && kb.nonpolar) ? loose : 0.;
            double field=std::exp(-.5*(d-3.0));
            double q=ka.q*kb.q;
            depth+=loose+.4*fringe;
            coverage+=buried;
            shell_normal+=t*buried;
            tight+=contact;
            exposed+=area*positive(f);
            charge+=kb.q*field;
            score+=.12*contact+.08*nonpolar+hb-clash*clash;
            matched=std::max(matched,hb);
            if(kb.donor || kb.acceptor) polar_env+=loose;
            if(q<0) opposite+=-q*field;
            res_coverage[atom.id]+=contact;
            rec_coverage[j]+=contact;
            double* rr=&v[l.rad[bin][l.prot_bin[b]]];
            rr[0]+=bell(gap,-.3,.42); rr[1]+=contact; rr[2]+=loose;
            double* rs=&v[l.shell[atom.residue]];
            rs[0]+=contact; rs[1]+=loose; rs[2]+=loose*atom.backbone;
            rs[3]+=loose*polar(k); rs[4]+=hb; rs[5]+=nonpolar; rs[6]+=clash;
            local[2]+=clash; local[4]+=area*fa*fb; local[5]+=contact;
            local[9]+=area*positive(g); local[11]+=sq(clash);
            w[0]+=clash; w[1]+=sq(clash); w[2]+=sq(positive(-gap-.50));
            w[3]=std::max(w[3],clash); w[4]+=contact; w[5]+=nonpolar; w[6]+=h; w[7]+=hb;
            w[8]+=hb*ka.donor; w[9]+=hb*ka.acceptor;
            if(b==M) {
                double met=bell(d,2.25,.48)*ka.acceptor;
                w[10]+=met; w[11]+=met*fa; matched=std::max(matched,met*fa);
            }
            w[12]+=positive(-q)*field; w[13]+=positive(q)*field; w[14]+=q/std::max(1.,d*d);
            w[15]+=loose*((polar(k)&&kb.nonpolar)||(polar(b)&&ka.nonpolar));
            w[16]+=contact*(polar(k)&&polar(b)&&!hydrogen(k,b));
            w[17]+=loose*(k==Ar && b==Ar);
            if(k==X && kb.acceptor) { w[18]+=contact; w[19]+=contact*sq(positive(f)); }
            w[20]+=clash*atom.cofactor; w[21]+=hb*atom.backbone; w[22]+=hb*(1-atom.backbone);
            w[23]+=area; w[24]+=area*positive(f); w[25]+=area*fa*fb; w[26]+=area*g;
            w[27]+=h*(1.-fa*fb); w[28]+=bell(gap,-.1,.36); w[29]+=fringe;
            w[30]+=loose*atom.backbone; w[31]+=loose*(1-atom.backbone);
            w[32]+=loose*polar(b); w[33]+=loose*kb.nonpolar; w[34]+=loose*(std::abs(kb.q)>.4);
            w[35]+=h*positive(2.92-d); w[36]+=hb*bell(d,2.86,.2); w[37]+=h*positive(d-2.95);
            w[38]+=nonpolar*contact; w[39]+=nonpolar*fringe;
            w[40]+=contact*(polar(k)&&polar(b)&&std::abs(q)<.1);
            w[42]+=loose*((k==Ar && b==Np)||(b==Ar && k==Np));
            w[43]+=contact*std::abs(f-g)*(b==Ar && k==Ar);
            w[44]+=hb*positive(-q);
            geo[0]+=h*(ka.donor ? fa : fb); geo[1]+=h*(ka.donor ? fb : fa);
            geo[2]+=contact*(kb.donor || kb.acceptor)*(1.-hb);
            geo[4]+=area*dir.dot(atom.direction);
            geo[5]+=area*std::abs(f)*std::abs(g);
            geo[6]+=clash*atom.backbone; geo[7]+=clash*(1-atom.backbone);
            geo[8]+=h*dir.dot(atom.direction);
        }
        double solvent=std::exp(-coverage);
        local[0]+=1.-solvent; local[1]+=depth; local[3]+=nearest; local[6]+=matched;
        local[7]+=solvent; local[8]+=depth*depth; local[10]+=polar_env;
        s[0]+=tight>.5; s[1]+=coverage>.65; s[2]+=matched>.45;
        s[3]+=(matched<.20 && polar(k));
        s[7]=std::max(s[7],tight); s[8]=std::min(s[8],tight);
        s[9]=std::max(s[9],depth); s[10]=std::min(s[10],depth);
        s[polar(k)?12:13]+=depth;
        s[14]=std::min(s[14],score); s[15]+=solvent*polar(k); s[16]+=solvent*ka.nonpolar;
        s[17]=std::max(s[17],score); s[18]+=matched;
        s[19]+=nearest; s[20]=std::max(s[20],nearest);
        if(polar(k)) { s[21]=std::min(s[21],matched); ++npolar; }
        s[22]+=exposed;
        depth_sum+=depth; depth_sq+=sq(depth);
        pk[0]+=bell(nearest,.1,.55); pk[1]+=positive(depth-6.); pk[2]+=positive(nearest-.65);
        pk[3]+=solvent*polar_env;
        pk[4]+=coverage*polar(k)*(1.-matched);
        pk[5]+=polar(k)*(1.-matched)*std::exp(-polar_env);
        pk[6]+=positive(charge); pk[7]+=positive(-charge);
        pk[8]+=opposite*coverage; pk[9]+=solvent*(1.-std::abs(ka.q));
        geo[3]+=shell_normal.norm();
        w[41]+=matched*coverage; w[45]+=sq(tight); w[46]+=sq(nearest);
    }
    double n=double(xyz.size());
    base[6]=std::sqrt(base[6]/n); base[7]=std::sqrt(base[7]); base[8]/=n;
    s[11]=std::sqrt(positive(depth_sq/n-sq(depth_sum/n)));
    s[12]/=std::max(1,npolar); s[13]/=std::max(1,int(n)-npolar); s[19]/=n;
    if(!npolar) s[21]=0;
    for(double c:res_coverage) { s[4]+=c>.35; s[5]+=c*c; }
    for(double c:rec_coverage) s[6]+=c>.35;
    for(auto pair:mol.pairs) {
        double d=(xyz[pair.a]-xyz[pair.b]).norm();
        double c=positive(pair.limit-d);
        int a=mol.types[pair.a],b=mol.types[pair.b];
        double q=info[a].q*info[b].q;
        in[0]+=c; in[1]+=sq(c); in[2]=std::max(in[2],c);
        in[3]+=bell(d,opt(a,b),.8); in[4]+=hydrogen(a,b)*bell(d,2.9,.45);
        in[5]+=q/std::max(1.,d); in[6]+=bell(d,4.,1.); in[7]+=bell(d,5.5,1.);
        in[8]+=polar(a)*polar(b)*bell(d,3.,1.); in[9]+=positive(q)*bell(d,3.,1.);
    }
    for(size_t i=0;i<mol.hinges.size();++i) {
        const auto& h=mol.hinges[i];
        double da=pose.angle[i];
        double* t=&v[l.torsion[h.period==2 ? 0 : h.period==3 ? 1 : 2]];
        t[0]+=1.-std::cos(da); t[1]+=std::cos(da)<0; t[2]+=1.-std::cos(da*h.period);
        for(int j=1;j<=4;++j) t[2+j]+=std::cos(j*(da+h.phase));
        in[10]=std::max(in[10],1.-std::cos(da*h.period));
    }
    return v;
}
} // namespace rill
