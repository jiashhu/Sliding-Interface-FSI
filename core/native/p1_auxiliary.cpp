#include "thread_capacity.hpp"
// Native symmetric two-level P2/P1 auxiliary inverse, including interface blocks.
#include <python_ngstd.hpp>
#include <la.hpp>
#include <blockjacobi.hpp>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <numeric>
#include <vector>
#include <cstring>
#include <thread>
#include <atomic>
#include <cmath>
#include <climits>
using namespace ngla;
using Clock=std::chrono::steady_clock;
using ngcore::Array;using ngcore::Table;
// Scratch only is reused. Returned matrices own detached graphs and values.
class CSRBuilder {
  Array<int> lengths;
  std::mutex mutex;
  size_t builds=0,workspace_reuses=0;
 public:
  std::shared_ptr<SparseMatrix<double>> build(
    py::array_t<long long,py::array::c_style> ptr,
    py::array_t<int,py::array::c_style> ind,
    py::array_t<double,py::array::c_style> values,int n,int threads) {
    if(n<0 || !fsi_valid_thread_count(threads) || ptr.ndim()!=1 || ptr.size()!=n+1 ||
       ind.ndim()!=1 || values.ndim()!=1 || ind.size()!=values.size())
      throw std::invalid_argument("CSR dimensions/threads");
    auto p=ptr.data();auto j=ind.data();auto v=values.data();
    if(p[0]!=0 || p[n]!=ind.size())throw std::invalid_argument("CSR endpoints");
    // Validate before creating threads; no exceptions escape worker threads.
    for(int row=0;row<n;++row) {
      if(p[row]<0 || p[row+1]<p[row] || p[row+1]>ind.size() || p[row+1]-p[row]>INT_MAX)
        throw std::invalid_argument("CSR row pointers");
      int last=-1;
      for(long long k=p[row];k<p[row+1];++k) {
        if(j[k]<=last || j[k]>=n || !std::isfinite(v[k]))throw std::invalid_argument("CSR must be finite, sorted and duplicate-free");
        last=j[k];
      }
    }
    py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex);
    if(lengths.Size()==size_t(n))workspace_reuses++;else lengths.SetSize(n);
    for(int row=0;row<n;++row)lengths[row]=p[row+1]-p[row];
    auto result=std::make_shared<SparseMatrix<double>>(lengths,n);
    std::atomic<int> next{0};
    auto copy=[&] {while(true) {int first=next.fetch_add(64);if(first>=n)break;
      for(int row=first;row<std::min(first+64,n);++row) {
        auto ci=result->GetRowIndices(row);auto cv=result->GetRowValues(row);
        size_t count=p[row+1]-p[row];
        if(count) {std::memcpy(ci.Data(),j+p[row],count*sizeof(int));std::memcpy(cv.Data(),v+p[row],count*sizeof(double));}
      }
    }};
    std::vector<std::thread> workers;for(int k=1;k<threads;++k)workers.emplace_back(copy);
    copy();for(auto &w:workers)w.join();
    result->FindSameNZE();result->CalcBalancing();builds++;return result;
  }
  py::dict stats() {std::lock_guard<std::mutex> lock(mutex);py::dict d;
    d["builds"]=builds;d["workspace_reuses"]=workspace_reuses;d["workspace_bytes"]=lengths.Size()*sizeof(int);return d;}
};

class NativeP1Cycle {
  std::shared_ptr<BaseSparseMatrix> a;
  std::shared_ptr<BaseMatrix> coarse;
  std::shared_ptr<BaseBlockJacobiPrecond> nodes,patches;
  std::vector<int> injection;
  AutoVector rhs,res,total,correction,work,bc,xc;
  std::mutex mutex;
  size_t calls=0,cycles_done=0;
  double smooth_seconds=0,coarse_seconds=0,residual_seconds=0;
  static double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
  static std::shared_ptr<Table<int>> table(const std::vector<std::vector<int>>& blocks,int n,bool cover) {
    Array<int> sizes(blocks.size());std::vector<int> coverage(n,0);
    for(size_t i=0;i<blocks.size();++i) {
      if(blocks[i].empty() || blocks[i].size()>256)throw std::invalid_argument("Empty or oversized smoother block");
      auto copy=blocks[i];std::sort(copy.begin(),copy.end());
      if(std::adjacent_find(copy.begin(),copy.end())!=copy.end())throw std::invalid_argument("Duplicate block dof");
      for(int j:copy) {if(j<0 || j>=n)throw std::invalid_argument("Smoother dof outside matrix");coverage[j]++;}
      sizes[i]=blocks[i].size();
    }
    if(cover && std::any_of(coverage.begin(),coverage.end(),[](int c){return c!=1;}))
      throw std::invalid_argument("Nodal blocks must partition all free velocity dofs");
    auto t=std::make_shared<Table<int>>(sizes);
    for(size_t i=0;i<blocks.size();++i)for(size_t j=0;j<blocks[i].size();++j)(*t)[i][j]=blocks[i][j];
    return t;
  }
 public:
  NativeP1Cycle(std::shared_ptr<BaseMatrix> matrix,std::shared_ptr<BaseMatrix> inverse,std::vector<int> low,
       std::vector<std::vector<int>> nodal,std::vector<std::vector<int>> interface)
    :a(std::dynamic_pointer_cast<BaseSparseMatrix>(matrix)),coarse(inverse),injection(low),
     rhs(matrix->CreateRowVector()),res(matrix->CreateRowVector()),total(matrix->CreateColVector()),
     correction(matrix->CreateColVector()),work(matrix->CreateRowVector()),
     bc(inverse->CreateRowVector()),xc(inverse->CreateColVector()) {
    int n=matrix->Height();
    if(!a || matrix->Width()!=n || inverse->Height()!=int(low.size()) || inverse->Width()!=int(low.size()) || low.empty())
      throw std::invalid_argument("Invalid fine/coarse operator dimensions");
    auto copy=low;std::sort(copy.begin(),copy.end());
    if(copy.front()<0 || copy.back()>=n || std::adjacent_find(copy.begin(),copy.end())!=copy.end())
      throw std::invalid_argument("Invalid P1 injection");
    py::gil_scoped_release release;
    nodes=a->CreateBlockJacobiPrecond(table(nodal,n,true),nullptr,true);
    if(!interface.empty())patches=a->CreateBlockJacobiPrecond(table(interface,n,false),nullptr,true);
  }
  py::array_t<double> apply(py::array_t<double,py::array::c_style> input,int cycles,int sweeps,
                            int interface_sweeps,int post_sweeps) {
    if(post_sweeps==-1)post_sweeps=sweeps;
    if(input.ndim()!=1 || input.size()!=a->Height() || cycles<1 || cycles>8 || sweeps<1 || sweeps>8 ||
       interface_sweeps<1 || interface_sweeps>8 || post_sweeps<1 || post_sweeps>8)
      throw std::invalid_argument("Invalid native P1 input/cycles/sweeps");
    py::array_t<double> output(input.size());auto src=input.data();auto dst=output.mutable_data();
    {
      py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex);
      std::memcpy(rhs.FVDouble().Data(),src,input.size()*sizeof(double));*total=0.;
      for(int c=0;c<cycles;++c) {
        auto t=Clock::now();a->Mult(*total,*res);*res *= -1.;*res += *rhs;
        residual_seconds+=elapsed(t);*correction=0.;t=Clock::now();
        nodes->GSSmooth(*correction,*res,sweeps);
        if(patches)patches->GSSmooth(*correction,*res,interface_sweeps);
        smooth_seconds+=elapsed(t);t=Clock::now();
        a->Mult(*correction,*work);*work *= -1.;*work += *res;
        residual_seconds+=elapsed(t);t=Clock::now();
        auto cr=bc.FVDouble();auto wr=work.FVDouble();
        for(size_t j=0;j<injection.size();++j)cr(j)=wr(injection[j]);
        coarse->Mult(*bc,*xc);auto cv=correction.FVDouble();auto cx=xc.FVDouble();
        for(size_t j=0;j<injection.size();++j)cv(injection[j])+=cx(j);
        coarse_seconds+=elapsed(t);t=Clock::now();
        if(patches)patches->GSSmoothBack(*correction,*res,interface_sweeps);
        nodes->GSSmoothBack(*correction,*res,post_sweeps);
        smooth_seconds+=elapsed(t);*total += *correction;
      }
      std::memcpy(dst,total.FVDouble().Data(),input.size()*sizeof(double));calls++;cycles_done+=cycles;
    }
    return output;
  }
  py::dict stats() {
    std::lock_guard<std::mutex> lock(mutex);py::dict d;
    d["calls"]=calls;d["cycles"]=cycles_done;d["smoothing_seconds"]=smooth_seconds;
    d["coarse_seconds"]=coarse_seconds;d["residual_seconds"]=residual_seconds;return d;
  }
};
PYBIND11_MODULE(_fsi_native_p1,m) {
 py::class_<CSRBuilder>(m,"CSRBuilder").def(py::init<>()).def("build",&CSRBuilder::build).def("stats",&CSRBuilder::stats);
 py::class_<NativeP1Cycle>(m,"NativeP1Cycle")
  .def(py::init<std::shared_ptr<BaseMatrix>,std::shared_ptr<BaseMatrix>,std::vector<int>,std::vector<std::vector<int>>,std::vector<std::vector<int>>>())
  .def("apply",&NativeP1Cycle::apply,py::arg("input"),py::arg("cycles"),
       py::arg("sweeps"),py::arg("interface_sweeps")=1,py::arg("post_sweeps")=-1)
  .def("stats",&NativeP1Cycle::stats);
}
