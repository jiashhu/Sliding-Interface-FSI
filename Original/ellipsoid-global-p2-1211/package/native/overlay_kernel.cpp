// Spherical clipping and gnomonic Gauss quadrature. No Python in the hot loop.
// Inputs are validated/normalized by SphereOverlay, candidates come from cKDTree.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using I = std::int64_t;
using V = std::array<double,3>;
V add(V a,V b) {for(int k=0;k<3;++k)a[k]+=b[k];return a;}
V sub(V a,V b) {for(int k=0;k<3;++k)a[k]-=b[k];return a;}
V mul(V a,double b) {for(auto& x:a)x*=b;return a;}
double dot(V a,V b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
double norm(V a) {return std::sqrt(dot(a,a));}
V cross(V a,V b) {return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
V unit(V a) {double n=norm(a);if(!(n>1e-15))throw std::runtime_error("Degenerate direction");return mul(a,1/n);}
V load(const double* p) {return {p[0],p[1],p[2]};}
std::vector<V> clip(const double* first,const double* second,double tol) {
    std::vector<V> p={load(first),load(first+3),load(first+6)},out;
    for(int k=0;k<3;++k) {
        if(p.size()<3)return {};
        V n=unit(cross(load(second+3*k),load(second+3*((k+1)%3))));
        auto distance=[&](V x){double d=dot(x,n);return std::abs(d)<=tol?0.:d;};
        V start=p.back();double ds=distance(start);out.clear();
        auto append=[&](V v){if(out.empty()||norm(sub(v,out.back()))>tol)out.push_back(v);};
        for(V end:p) {
            double de=distance(end);
            if((ds>=0)!=(de>=0))append(unit(add(start,mul(sub(end,start),ds/(ds-de)))));
            if(de>=0)append(end);
            start=end;ds=de;
        }
        if(out.size()>1&&norm(sub(out.front(),out.back()))<=tol)out.pop_back();
        p.swap(out);
    }
    if(p.size()<3)return {};
    return p;
}
struct FaceResult {
    std::vector<V> points;
    std::vector<double> weights;
    std::vector<I> outer,ends;
};
struct Result {std::vector<FaceResult> faces;I points=0,patches=0;};
}

extern "C" int fsi_overlay_create(
    I ni,const double* inner,const double* outer,const double* ic,const double* oc,
    const double* ir,const double* oradii,const I* offsets,const I* candidates,
    I nq,const double* bary,const double* rule,double radius,const double* center,
    double tol,int threads,void** handle,I* counts) noexcept {
    if(!handle||ni<1||nq<1||threads<1||!(radius>0))return 1;
    *handle=nullptr;
    try {
        auto result=std::make_unique<Result>();result->faces.resize(ni);
        int workers=static_cast<int>(std::min<I>(threads,ni));
        std::vector<std::exception_ptr> errors(workers);
        V c=load(center);
        auto work=[&](int worker) {
            try {
                for(I i=ni*worker/workers;i<ni*(worker+1)/workers;++i) {
                    auto& f=result->faces[i];
                    for(I a=offsets[i];a<offsets[i+1];++a) {
                        I j=candidates[a];
                        if(dot(load(ic+3*i),load(oc+3*j))<std::cos(ir[i]+oradii[j])-4*tol)continue;
                        auto p=clip(inner+9*i,outer+9*j,tol);
                        if(p.size()<3)continue;
                        // Match the reference's physical-coordinate normalization.
                        V sum={0,0,0};
                        for(auto& x:p){x=unit(sub(add(c,mul(x,radius)),c));sum=add(sum,x);}
                        V m=unit(sum);
                        for(auto& x:p) {
                            double d=dot(x,m);
                            if(d<=1e-12)throw std::runtime_error("Projection hemisphere");
                            x=mul(x,1/d);
                        }
                        I before=f.weights.size();
                        for(std::size_t k=1;k+1<p.size();++k) {
                            double area=norm(cross(sub(p[k],p[0]),sub(p[k+1],p[0])));
                            if(area<=1e-25)continue;
                            for(I q=0;q<nq;++q) {
                                V y=add(add(mul(p[0],bary[3*q]),mul(p[k],bary[3*q+1])),mul(p[k+1],bary[3*q+2]));
                                double length=norm(y);
                                f.points.push_back(add(c,mul(y,radius/length)));
                                f.weights.push_back(radius*radius*area*rule[q]/(length*length*length));
                            }
                        }
                        if(static_cast<I>(f.weights.size())>before) {
                            f.outer.push_back(j);f.ends.push_back(f.weights.size());
                        }
                    }
                }
            } catch(...) {errors[worker]=std::current_exception();}
        };
        // Joining on partial launch failure prevents std::thread's destructor terminating.
        std::vector<std::thread> pool;
        try {for(int t=1;t<workers;++t)pool.emplace_back(work,t);}
        catch(...) {for(auto& t:pool)t.join();throw;}
        work(0);for(auto& t:pool)t.join();
        for(auto& error:errors)if(error)std::rethrow_exception(error);
        for(auto& f:result->faces){result->points+=f.weights.size();result->patches+=f.ends.size();}
        counts[0]=result->points;counts[1]=result->patches;
        *handle=result.release();return 0;
    } catch(...) {return 2;}
}

extern "C" int fsi_overlay_copy(void* handle,double* points,double* weights,I* inner,I* outer,I* offsets) noexcept {
    if(!handle)return 1;
    auto& r=*static_cast<Result*>(handle);I base=0,patch=0;offsets[0]=0;
    for(std::size_t i=0;i<r.faces.size();++i) {
        auto& f=r.faces[i];I start=0;
        for(std::size_t p=0;p<f.ends.size();++p) {
            I end=f.ends[p];
            for(I q=start;q<end;++q) {
                for(int a=0;a<3;++a)points[3*(base+q)+a]=f.points[q][a];
                weights[base+q]=f.weights[q];inner[base+q]=i;outer[base+q]=f.outer[p];
            }
            offsets[++patch]=base+end;start=end;
        }
        base+=f.weights.size();
    }
    return 0;
}
extern "C" void fsi_overlay_free(void* handle) noexcept {delete static_cast<Result*>(handle);}
