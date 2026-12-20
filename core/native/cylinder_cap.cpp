// Intersections of half-plane cells with a unit disk, integrated in x=sin(phi).
#include "overlay_result.hpp"
#include "thread_capacity.hpp"
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <thread>

// NumPy rounds the discriminant products before subtraction. In particular,
// the horizontal bounding-box edges are exactly tangent to the unit disk.
#ifdef __clang__
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace {
using namespace fsi_overlay;
using Point = std::array<double,2>;
using Polygon = std::vector<Point>;

void clip(Polygon& poly, Polygon& next, const double* plane) {
    if (poly.empty()) return;
    next.clear();
    Point a = poly.back();
    auto signed_distance = [&](Point p) {
        return std::fma(p[1], plane[1], p[0]*plane[0])-plane[2];
    };
    double da = signed_distance(a);
    for (Point b : poly) {
        double db = signed_distance(b);
        if ((da<=0)!=(db<=0)) {
            double t = da/(da-db);
            next.push_back({a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])});
        }
        if (db<=0) next.push_back(b);
        a=b;
        da=db;
    }
    poly.swap(next);
}

void disk_rule(const Polygon& poly, const double* nodes, const double* gauss,
               I order, double radius, double z, FaceResult& row) {
    if (poly.size()<3) return;
    auto clamp = [](double x) {return std::clamp(x,-1.,1.);};
    std::vector<double> cuts;
    for (std::size_t k=0;k<poly.size();++k) {
        Point a=poly[k], b=poly[(k+1)%poly.size()];
        double dx=b[0]-a[0], dy=b[1]-a[1];
        cuts.push_back(clamp(a[0]));
        double A=std::fma(dy,dy,dx*dx), B=2*std::fma(a[1],dy,a[0]*dx);
        double C=std::fma(a[1],a[1],a[0]*a[0])-1;
        double disc=B*B-4*A*C;
        if (A>0 && disc>=0) {
            for (double sign : {-1.,1.}) {
                double t=(-B+sign*std::sqrt(disc))/(2*A);
                if (t>0 && t<1) cuts.push_back(clamp(a[0]+t*dx));
            }
        }
    }
    std::sort(cuts.begin(),cuts.end());
    std::size_t count=0;
    for (double value : cuts)
        if (count==0 || value-cuts[count-1]>3e-14) cuts[count++]=value;
    struct Line {Point origin; double slope;};
    std::vector<Line> lines;
    for (std::size_t k=1;k<count;++k) {
        double mid=(cuts[k-1]+cuts[k])/2;
        lines.clear();
        for (std::size_t j=0;j<poly.size();++j) {
            Point a=poly[j], b=poly[(j+1)%poly.size()];
            if (std::min(a[0],b[0])<mid && mid<std::max(a[0],b[0]))
                lines.push_back({a,(b[1]-a[1])/(b[0]-a[0])});
        }
        if (lines.size()<2) continue;
        double left=std::asin(cuts[k-1]), right=std::asin(cuts[k]);
        for (I i=0;i<order;++i) {
            double phi=(left+right)/2+(right-left)/2*nodes[i];
            double x=std::sin(phi), height=std::cos(phi);
            double lo=std::numeric_limits<double>::infinity(), hi=-lo;
            for (const auto& l : lines) {
                double y=l.origin[1]+l.slope*(x-l.origin[0]);
                lo=std::min(lo,y); hi=std::max(hi,y);
            }
            lo=std::max(lo,-height);hi=std::min(hi,height);
            if (hi<=lo) continue;
            double scale=(right-left)/2*gauss[i]*height*(hi-lo)/2;
            for (I j=0;j<order;++j) {
                row.points.push_back({radius*x,radius*((hi+lo)+(hi-lo)*nodes[j])/2,z});
                row.weights.push_back(radius*radius*scale*gauss[j]);
            }
        }
    }
}
} // namespace

extern "C" int fsi_cylinder_cap(I ni,I no,const I* inner_offsets,const double* inner_planes,
    const I* outer_offsets,const double* outer_planes,const double* lower,const double* upper,
    const double* sorted_lo,const double* prefix_hi,const double* box_lo,const double* box_hi,
    const I* ids,I order,const double* nodes,const double* gauss,double radius,double z,
    int threads,void** handle,I* sizes) noexcept {
    if (!handle || !sizes || ni<=0 || no<=0 || threads<1 || order<1 || radius<=0) return 1;
    *handle=nullptr;
    try {
        auto result=std::make_unique<Result>();
        result->faces.resize(ni);
        const int workers=static_cast<int>(std::min<I>({ni,threads,fsi_thread_capacity()}));
        std::vector<std::exception_ptr> errors(workers);
        auto work=[&](int worker) {
            try {
                Polygon clipped,inner_polygon,buffer;
                for (I i=ni*worker/workers;i<ni*(worker+1)/workers;++i) {
                    inner_polygon={{-1,-1},{1,-1},{1,1},{-1,1}};
                    for (I k=inner_offsets[i];k<inner_offsets[i+1];++k)
                        clip(inner_polygon,buffer,inner_planes+3*k);
                    auto& row=result->faces[i];
                    auto begin=std::upper_bound(prefix_hi,prefix_hi+no,lower[2*i])-prefix_hi;
                    auto end=std::lower_bound(sorted_lo,sorted_lo+no,upper[2*i])-sorted_lo;
                    for (I k=begin;k<end;++k) {
                        I j=ids[k];
                        if (box_hi[2*j]<=lower[2*i] || box_hi[2*j+1]<=lower[2*i+1] ||
                            box_lo[2*j+1]>=upper[2*i+1]) continue;
                        clipped=inner_polygon;
                        for (I l=outer_offsets[j];l<outer_offsets[j+1];++l)
                            clip(clipped,buffer,outer_planes+3*l);
                        auto before=row.weights.size();
                        disk_rule(clipped,nodes,gauss,order,radius,z,row);
                        if (row.weights.size()>before) {
                            row.outer.push_back(j);
                            row.ends.push_back(row.weights.size());
                        }
                    }
                }
            } catch (...) {errors[worker]=std::current_exception();}
        };
        std::vector<std::thread> pool;
        try {for (int k=1;k<workers;++k) pool.emplace_back(work,k);}
        catch (...) {for (auto& t:pool) t.join(); throw;}
        work(0);
        for (auto& t:pool) t.join();
        for (auto& e:errors) if(e) std::rethrow_exception(e);
        for (const auto& row:result->faces) {
            result->points+=row.weights.size();result->patches+=row.ends.size();
        }
        sizes[0]=result->points;sizes[1]=result->patches;
        *handle=result.release();
        return 0;
    } catch (...) {return 2;}
}
