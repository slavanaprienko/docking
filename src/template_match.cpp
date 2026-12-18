// Minimum cost matching with cost = -weight. Rectangles are oriented rows <= columns.
// Initial dual variables are tight at each row maximum. Greedy matches may be
// displaced by later shortest augmenting paths. No edge or small weight is removed.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

extern "C" int match(const double *input, int batch, int height, int width,
                     int *output, int *initial, double *stats) {
    constexpr int cap=128;
    const bool transposed=height>width;
    const int n=std::min(height,width), m=std::max(height,width);
    if (n<1 || m>cap || batch<1) return 1;
    std::array<double,cap> u,v,dist;
    std::array<int,cap> owner,link,prev,open,reached;
    std::vector<double> temp(transposed ? m*n : 0);
    for (int b=0; b<batch; ++b,input+=n*m,output+=n) {
        const double *a=input;
        if (transposed) {
            for(int i=0;i<n;i++)for(int j=0;j<m;j++)temp[m*i+j]=input[n*j+i];
            a=temp.data();
        }
        std::fill_n(owner.data(),m,-1); std::fill_n(v.data(),m,0.);
        std::fill_n(link.data(),n,-1);
        int count=0;
        for(int i=0;i<n;i++){
            const auto row=a+i*m;
            int j=static_cast<int>(std::max_element(row,row+m)-row);
            u[i]=-row[j];
            if(owner[j]<0){owner[j]=i; link[i]=j; ++count;}
        }
        initial[b]=count;
        for(int root=0;root<n;root++){
            if(link[root]>=0)continue;
            std::iota(open.data(),open.data()+m,0);
            std::fill_n(dist.data(),m,std::numeric_limits<double>::infinity());
            int nopen=m, k=0, i=root, sink=-1;
            double d=0;
            while(nopen>0){
                int best=-1;
                double next=std::numeric_limits<double>::infinity();
                const auto row=a+i*m;
                for(int l=0;l<nopen;l++){
                    int j=open[l];
                    const double alt=d+(-row[j]-u[i]-v[j]);
                    if(alt<dist[j]){dist[j]=alt; prev[j]=i;}
                    if(dist[j]<next || (dist[j]==next && owner[j]<0)){
                        best=l;
                        next=dist[j];
                    }
                }
                if (best<0 || !std::isfinite(next)) return 2;
                d=next;
                int j=open[best];
                open[best]=open[--nopen];
                if(owner[j]<0){sink=j;break;}
                reached[k++]=j;
                i=owner[j];
            }
            if(sink<0)return 3;
            u[root]+=d;
            for(int l=0;l<k;l++){
                int j=reached[l];
                const double diff=d-dist[j];
                u[owner[j]]+=diff;
                v[j]-=diff;
            }
            for(int j=sink;j!=-1;){
                int r=prev[j];
                owner[j]=r;
                std::swap(j,link[r]);
            }
        }
        // Emit flat indices in original row order for the same NumPy sum.
        int nb=0;
        if(transposed){
            for(int j=0;j<m;j++) if(owner[j]>=0) output[nb++]=j*n+owner[j];
        }else{
            for(int i=0;i<n;i++) output[nb++]=i*m+link[i];
        }
        if(nb!=n)return 4;
        // Check primal and dual feasibility only in the optional diagnostic call.
        if(stats){
            double err=0;
            for(int j=0;j<m;j++){
                err=std::max(err,v[j]);
                if(owner[j]<0) err=std::max(err,std::abs(v[j]));
                for(int i=0;i<n;i++)err=std::max(err,u[i]+v[j]+a[i*m+j]);
            }
            for(int i=0;i<n;i++){
                int j=link[i]; if(j<0 || owner[j]!=i)return 5;
                err=std::max(err,std::abs(u[i]+v[j]+a[i*m+j]));
            }
            stats[b]=err;
        }
    }
    return 0;
}
