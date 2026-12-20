#include "thread_capacity.hpp"
// NGSolve ABI adapter: read native block rows, merge with interface CSR, and
// allocate the final graph directly. No global COO or SciPy materialization.
#include <python_ngstd.hpp>
#include <la.hpp>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <cmath>
using namespace ngla;
using GlobalSparse = SparseMatrix<double>;
using Native = SparseMatrixTM<double>;
using I64 = long long;
struct Block { std::shared_ptr<Native> mat; int row, col; };

template<class F> void rows(int n, int threads, F fn) {
  std::atomic<int> next{0};
  auto work = [&] { std::vector<std::pair<int,double>> buffer;
    while (true) { int first=next.fetch_add(64); if(first>=n) break;
      for(int i=first;i<std::min(first+64,n);++i) fn(i,buffer); } };
  std::vector<std::thread> workers;
  for(int k=1;k<threads;++k) workers.emplace_back(work);
  work(); for(auto &worker:workers) worker.join();
}

std::shared_ptr<GlobalSparse> merge_native(py::list matrices, std::vector<int> ro,
    std::vector<int> co, int n,
    py::array_t<I64,py::array::c_style> ptr,
    py::array_t<int,py::array::c_style> ind,
    py::array_t<double,py::array::c_style> val, int threads) {
  if(n<0 || !fsi_valid_thread_count(threads)) throw std::invalid_argument("invalid matrix size or thread count outside the CPU allocation");
  if(ro.size()!=matrices.size() || co.size()!=ro.size()) throw std::invalid_argument("block offsets");
  std::vector<Block> blocks;
  for(size_t k=0;k<ro.size();++k) {
    auto base=matrices[k].cast<std::shared_ptr<BaseMatrix>>();
    auto mat=std::dynamic_pointer_cast<Native>(base);
    if(!mat) throw std::invalid_argument("Expected scalar real NGSolve sparse matrix");
    if(ro[k]<0 || co[k]<0 || ro[k]+mat->Height()>n || co[k]+mat->Width()>n)
      throw std::invalid_argument("block outside global matrix");
    blocks.push_back({mat,ro[k],co[k]});
  }
  if(ptr.ndim()!=1 || ptr.size()!=n+1 || ind.ndim()!=1 || val.ndim()!=1 || ind.size()!=val.size())
    throw std::invalid_argument("CSR shape");
  const I64 *p=ptr.data(); const int *j=ind.data(); const double *v=val.data();
  if(p[0]!=0 || p[n]!=ind.size()) throw std::invalid_argument("CSR endpoints");
  for(int r=0;r<n;++r) if(p[r]<0 || p[r]>p[r+1]) throw std::invalid_argument("CSR row pointers");
  for(ssize_t k=0;k<ind.size();++k) if(j[k]<0 || j[k]>=n || !std::isfinite(v[k]))
    throw std::invalid_argument("invalid CSR entry");
  py::gil_scoped_release release;
  auto row = [&](int r, std::vector<std::pair<int,double>> &buf) {
    buf.clear();
    for(auto &b:blocks) if(r>=b.row && r<b.row+b.mat->Height()) {
      auto ci=b.mat->GetRowIndices(r-b.row); auto cv=b.mat->GetRowValues(r-b.row);
      for(size_t k=0;k<ci.Size();++k) if(cv(k)!=0.0) buf.emplace_back(ci[k]+b.col,cv(k));
    }
    for(I64 k=p[r];k<p[r+1];++k) if(v[k]!=0.0) buf.emplace_back(j[k],v[k]);
    std::stable_sort(buf.begin(),buf.end(),[](auto &a,auto &b){return a.first<b.first;});
    size_t out=0;
    for(size_t k=0;k<buf.size();) { int col=buf[k].first; double sum=0.;
      do {sum+=buf[k++].second;} while(k<buf.size() && buf[k].first==col);
      if(sum!=0.) buf[out++]={col,sum};
    }
    buf.resize(out);
  };
  ngstd::Array<int> lengths(n);
  rows(n,threads,[&](int r,auto &buf){row(r,buf);lengths[r]=buf.size();});
  auto result=std::make_shared<GlobalSparse>(lengths,n);
  rows(n,threads,[&](int r,auto &buf){row(r,buf);auto ci=result->GetRowIndices(r);auto cv=result->GetRowValues(r);
    for(size_t k=0;k<buf.size();++k){ci[k]=buf[k].first;cv(k)=buf[k].second;}});
  // Preserve the installed matrix backend's default inverse selection.
  if(!blocks.empty()) result->SetInverseType(blocks.front().mat->GetInverseType());
  result->FindSameNZE(); result->CalcBalancing();
  return result;
}
PYBIND11_MODULE(_fsi_ngmerge,m) {m.def("merge", &merge_native);}
