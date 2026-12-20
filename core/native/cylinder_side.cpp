// Quadrature of radially lifted lateral triangles in (theta,z); cap rules are separate.
#include "overlay_result.hpp"
#include "thread_capacity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
using namespace fsi_overlay;
struct Edge {
    double n0,n1,d0,d1;
    double value(double t) const { return (n0+n1*t)/(d0+d1*t); }
};
using Edges = std::array<Edge,2>;

Edges endpoints(const double* tri, const double* angles, double mid, double base) {
    double x[3],y[3];
    const double c=std::cos(base),s=std::sin(base);
    for (int i=0;i<3;++i) {
        x[i]=tri[3*i]*c+tri[3*i+1]*s;
        y[i]=-tri[3*i]*s+tri[3*i+1]*c;
    }
    Edges edges;
    int active=0;
    for (int i=0;i<3;++i) {
        const int j=(i+1)%3;
        if (!(std::min(angles[i],angles[j])<mid && mid<std::max(angles[i],angles[j]))) continue;
        if (active==2) throw std::runtime_error("Invalid lateral triangle");
        const double zi=tri[3*i+2],zj=tri[3*j+2];
        edges[active++]={y[i]*zj-y[j]*zi,-x[i]*zj+x[j]*zi,y[i]-y[j],x[j]-x[i]};
    }
    if (active!=2) throw std::runtime_error("Missing lateral endpoints");
    const double t=std::tan(mid-base);
    if (edges[0].value(t)>edges[1].value(t)) std::swap(edges[0],edges[1]);
    return edges;
}

// A triangle pair has at most eight angular breakpoints. Between two consecutive
// breaks, its four comparisons of rational endpoints contribute at most eight roots.
struct Cuts {
    std::array<double,10> v{};
    int n=0;
    void add(double a) {v[n++]=a;}
    void sort_unique() {
        std::sort(v.begin(),v.begin()+n);
        int k=0;
        for (int i=0;i<n;++i) if (k==0 || v[i]-v[k-1]>2e-14) v[k++]=v[i];
        n=k;
    }
};

void crossings(const Edge& e,const Edge& f,double a,double b,double base,Cuts& cuts) {
    const std::array<double,3> l={e.n0*f.d0,e.n0*f.d1+e.n1*f.d0,e.n1*f.d1};
    const std::array<double,3> r={f.n0*e.d0,f.n0*e.d1+f.n1*e.d0,f.n1*e.d1};
    double scale=0;
    for (int k=0;k<3;++k) scale=std::max({scale,std::abs(l[k]),std::abs(r[k])});
    const double tol=std::numeric_limits<double>::epsilon()*scale;
    const double A=l[2]-r[2], B=l[1]-r[1], C=l[0]-r[0];
    if (std::max({std::abs(A),std::abs(B),std::abs(C)})<=64*tol) return;
    auto add=[&](double t) { double angle=base+std::atan(t); if(a<angle && angle<b) cuts.add(angle); };
    if (std::abs(A)<=8*tol) {
        if (std::abs(B)>8*tol) add(-C/B);
        return;
    }
    const double disc=B*B-4*A*C;
    if (disc<=0) {
        if (std::sqrt(-disc)/(2*std::abs(A))<1e-12) add(-B/(2*A));
        return;
    }
    const double q=-0.5*(B+std::copysign(std::sqrt(disc),B));
    add(q/A); add(C/q);
}

void integrate(FaceResult& out,const double* inner,const double* outer,
               const double* ai,const double* ao,double left,double right,
               const double* xi,const double* wi,I order,double radius) {
    const double base=(left+right)/2;
    Cuts breaks;
    breaks.add(left); breaks.add(right);
    for (const double* angles:{ai,ao}) for(int j=0;j<3;++j)
        if(left<angles[j] && angles[j]<right) breaks.add(angles[j]);
    breaks.sort_unique();
    for(int k=1;k<breaks.n;++k) {
        const double a=breaks.v[k-1], b=breaks.v[k], mid=(a+b)/2;
        const auto inner_edges=endpoints(inner,ai,mid,base),outer_edges=endpoints(outer,ao,mid,base);
        Cuts cuts; cuts.add(a); cuts.add(b);
        for(const auto& e:inner_edges) for(const auto& f:outer_edges) crossings(e,f,a,b,base,cuts);
        cuts.sort_unique();
        for(int j=1;j<cuts.n;++j) {
            const double c=cuts.v[j-1],d=cuts.v[j];
            for(I u=0;u<order;++u) {
                const double theta=(c+d)/2+(d-c)/2*xi[u],t=std::tan(theta-base);
                const double low=std::max(inner_edges[0].value(t),outer_edges[0].value(t));
                const double high=std::min(inner_edges[1].value(t),outer_edges[1].value(t));
                if (high<=low) continue;
                const double x=radius*std::cos(theta),y=radius*std::sin(theta);
                const double w=radius*((d-c)/2*wi[u])*(high-low)/2;
                for(I v=0;v<order;++v) {
                    out.points.push_back({x,y,((high+low)+(high-low)*xi[v])/2});
                    out.weights.push_back(w*wi[v]);
                }
            }
        }
    }
}
} // namespace

extern "C" int fsi_cylinder_side(I ni,I no,I boxes,const double* inner,const double* outer,
    const double* ai,const double* ao,const double* lower,const double* upper,
    const double* sorted_lo,const double* prefix_hi,const double* box_lo,const double* box_hi,
    const I* ids,I order,const double* xi,const double* wi,double radius,int threads,
    void** handle,I* sizes) noexcept {
    if(!handle || ni<=0 || no<=0 || boxes<=0 || order<1 || threads<1) return 1;
    *handle=nullptr;
    try {
        auto result=std::make_unique<Result>();
        result->faces.resize(ni);
        const int workers=static_cast<int>(std::min<I>({ni,threads,fsi_thread_capacity()}));
        std::vector<std::exception_ptr> errors(workers);
        auto work=[&](int worker) {
            try {
                for(I i=ni*worker/workers;i<ni*(worker+1)/workers;++i) {
                    auto& row=result->faces[i];
                    const I begin=std::upper_bound(prefix_hi,prefix_hi+boxes,lower[2*i])-prefix_hi;
                    const I end=std::lower_bound(sorted_lo,sorted_lo+boxes,upper[2*i])-sorted_lo;
                    for(I k=begin;k<end;++k) {
                        const I id=ids[k],j=id%no;
                        if(box_hi[2*id]<=lower[2*i] || box_hi[2*id+1]<=lower[2*i+1] ||
                           box_lo[2*id+1]>=upper[2*i+1]) continue;
                        const auto before=row.weights.size();
                        integrate(row,inner+9*i,outer+9*j,ai+3*i,ao+3*id,
                            std::max(lower[2*i],box_lo[2*id]),std::min(upper[2*i],box_hi[2*id]),
                            xi,wi,order,radius);
                        if(row.weights.size()>before) {
                            row.outer.push_back(j);
                            row.ends.push_back(row.weights.size());
                        }
                    }
                }
            } catch(...) {errors[worker]=std::current_exception();}
        };
        std::vector<std::thread> pool;
        try {for(int k=1;k<workers;++k) pool.emplace_back(work,k);}
        catch(...) {for(auto& t:pool)t.join();throw;}
        work(0);
        for(auto& t:pool)t.join();
        for(const auto& error:errors) if(error) std::rethrow_exception(error);
        for(const auto& row:result->faces) {
            result->points+=row.weights.size(); result->patches+=row.ends.size();
        }
        sizes[0]=result->points;sizes[1]=result->patches;
        *handle=result.release();return 0;
    } catch(...) {return 2;}
}
