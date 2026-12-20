#include "thread_capacity.hpp"
// Active-interface CSR graph, reusable local-to-CSR slots, and row-owned scatter.
// Floating-point integration is shared verbatim with the legacy local kernel.
#include "interface_patch.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <unordered_map>
#include <atomic>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using I = std::int64_t;
constexpr int L=68, LL=L*L;
thread_local std::string error_message;

void require(bool yes,const char* message) {
    if(!yes) throw std::invalid_argument(message);
}

// The start gate also makes partial thread-launch failure safe to unwind.
template<class F> void team(int count,F work) {
    if(count==1) {work(0);return;}
    std::mutex mutex;std::condition_variable ready;
    bool start=false,cancel=false;std::exception_ptr failure;
    auto run=[&](int t) {
        {std::unique_lock<std::mutex> lock(mutex);
         ready.wait(lock,[&]{return start||cancel;});if(cancel)return;}
        try {work(t);} catch(...) {
            std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();
        }
    };
    std::vector<std::thread> workers;
    try {for(int t=1;t<count;++t)workers.emplace_back(run,t);}
    catch(...) {
        {std::lock_guard<std::mutex> lock(mutex);cancel=true;}
        ready.notify_all();for(auto& w:workers)w.join();throw;
    }
    {std::lock_guard<std::mutex> lock(mutex);start=true;}ready.notify_all();
    try {work(0);} catch(...) {
        std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();
    }
    for(auto& w:workers)w.join();if(failure)std::rethrow_exception(failure);
}

template<class F> void parallel_rows(int rows,int threads,F work) {
    std::atomic<int> next{0};std::atomic<bool> failed{false};
    team(std::max(1,std::min(threads,rows)),[&](int) {
        try {
            while(!failed.load()) {
                int first=next.fetch_add(32);if(first>=rows)break;
                for(int r=first;r<std::min(rows,first+32);++r)work(r);
            }
        } catch(...) {failed.store(true);throw;}
    });
}

class Barrier {
    int count,arrived=0;unsigned generation=0;
    std::mutex mutex;std::condition_variable condition;
public:
    explicit Barrier(int n):count(n){}
    void wait() {
        if(count==1)return;
        std::unique_lock<std::mutex> lock(mutex);auto g=generation;
        if(++arrived==count) {arrived=0;++generation;lock.unlock();condition.notify_all();}
        else condition.wait(lock,[&]{return generation!=g;});
    }
};

void patch_dofs(I i,I j,const I* vi,const I* vo,const I* pi,const I* po,I* result) {
    for(int a=0;a<3;++a)for(int k=0;k<10;++k) {
        result[a*20+k]=vi[i*30+a*10+k];result[a*20+k+10]=vo[j*30+a*10+k];
    }
    for(int k=0;k<4;++k){result[60+k]=pi[i*4+k];result[64+k]=po[j*4+k];}
}

using Key=std::array<I,L>;
struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
        // Full array equality, not the hash, decides cache membership.
        std::uint64_t h=1469598103934665603ULL;
        for(I x:key){h^=std::uint64_t(x);h*=1099511628211ULL;}
        return h;
    }
};
struct Link {int patch,row;};
struct Record {std::array<int,L> local;bool fresh=false;};
struct Row {
    std::vector<int> columns;
    std::unique_ptr<double[]> values;
    std::size_t capacity=0;
    void reserve_values() {
        if(columns.size()>capacity) {
            auto n=std::max(columns.size(),capacity+capacity/2);
            values.reset(new double[n]);capacity=n; // Written before every read.
        }
    }
};

struct Plan {
    static constexpr int slot_block=64;
    I patches=0,total=0;
    bool initialized=false;
    std::vector<Key> dofs,pending_dofs;
    std::vector<I> active,outputptr;
    std::vector<int> global_active,patch_records,pending_records,usage,next_usage,free_records;
    std::vector<std::size_t> linkptr,cursor;
    std::vector<Link> links;
    std::vector<Record> records;
    std::unordered_map<Key,int,KeyHash> index;
    std::vector<Row> rows;
    std::vector<unsigned char> dirty,changed;
    std::vector<std::unique_ptr<int[]>> slot_blocks;
    std::unique_ptr<double[]> workspace;
    std::size_t workspace_capacity=0,workspace_bytes=0,structural=0;
    // mode: full=0, exact=1, incremental=2. Counts describe this preparation.
    I detail[8]={};
    double times[5]={}; // metadata, links, row graphs, row-local slots, total.

    Plan(I p,I n,const I* offsets,const I* inner,const I* outer,
         const I* vi,const I* vo,const I* pi,const I* po,int threads) {
        prepare(p,n,offsets,inner,outer,vi,vo,pi,po,threads);
    }

    int active_id(I d) const {
        if(!global_active.empty())return global_active[d];
        auto at=std::lower_bound(active.begin(),active.end(),d);
        return at!=active.end()&&*at==d?int(at-active.begin()):-1;
    }
    int* slots(int record) const {
        return slot_blocks[record/slot_block].get()+std::size_t(record%slot_block)*LL;
    }
    void reserve_slots() {
        while(slot_blocks.size()*slot_block<records.size())
            slot_blocks.emplace_back(new int[std::size_t(slot_block)*LL]);
    }
    void build_links() {
        linkptr.resize(active.size()+1);linkptr[0]=0;
        for(std::size_t r=0;r<active.size();++r)linkptr[r+1]=linkptr[r]+usage[r];
        links.resize(std::size_t(patches)*L);cursor=linkptr;
        // Always current patch/local-row order, including duplicates/reorders.
        for(I p=0;p<patches;++p)for(int r=0;r<L;++r)
            links[cursor[records[patch_records[p]].local[r]]++]={int(p),r};
    }

    void update_rows(int threads) {
        std::vector<int> candidates;
        for(std::size_t r=0;r<active.size();++r)if(dirty[r])candidates.push_back(r);
        detail[1]=candidates.size();changed.assign(active.size(),0);
        auto started=std::chrono::steady_clock::now();
        std::atomic<std::size_t> next{0};
        team(std::max(1,std::min<int>(threads,candidates.size())),[&](int) {
            std::vector<int> neighbors;
            while(true) {
                auto first=next.fetch_add(16);if(first>=candidates.size())break;
                for(auto q=first;q<std::min(candidates.size(),first+16);++q) {
                    int r=candidates[q];neighbors.clear();
                    for(auto k=linkptr[r];k<linkptr[r+1];++k) {
                        auto link=links[k];const auto& local=records[patch_records[link.patch]].local;
                        int end=link.row<60?L:60;
                        neighbors.insert(neighbors.end(),local.begin(),local.begin()+end);
                    }
                    std::sort(neighbors.begin(),neighbors.end());
                    neighbors.erase(std::unique(neighbors.begin(),neighbors.end()),neighbors.end());
                    if(neighbors!=rows[r].columns) {
                        rows[r].columns.assign(neighbors.begin(),neighbors.end());
                        rows[r].reserve_values();changed[r]=1;
                    }
                }
            }
        });
        auto graphed=std::chrono::steady_clock::now();
        next.store(0);
        team(std::max(1,std::min<int>(threads,candidates.size())),[&](int) {
            std::vector<int> lookup(active.size(),-1);
            while(true) {
                auto first=next.fetch_add(16);if(first>=candidates.size())break;
                for(auto q=first;q<std::min(candidates.size(),first+16);++q) {
                    int r=candidates[q];const auto& columns=rows[r].columns;
                    bool filled=false;
                    for(auto k=linkptr[r];k<linkptr[r+1];++k) {
                        auto link=links[k];int id=patch_records[link.patch];
                        if(!changed[r]&&!records[id].fresh)continue;
                        if(!filled) {
                            for(std::size_t c=0;c<columns.size();++c)lookup[columns[c]]=c;
                            filled=true;
                        }
                        int end=link.row<60?L:60;auto target=slots(id)+link.row*L;
                        const auto& local=records[id].local;
                        for(int c=0;c<end;++c) {
                            int slot=lookup[local[c]];
                            require(slot>=0&&std::size_t(slot)<columns.size()&&columns[slot]==local[c],
                                    "internal row-local slot mismatch");
                            target[c]=slot;
                        }
                    }
                }
            }
        });
        auto mapped=std::chrono::steady_clock::now();
        times[2]=std::chrono::duration<double>(graphed-started).count();
        times[3]=std::chrono::duration<double>(mapped-graphed).count();
        detail[2]=std::count(changed.begin(),changed.end(),1);
        structural=0;for(const auto& row:rows)structural+=row.columns.size();
        require(structural<=INT_MAX,"interface CSR exceeds 32-bit range");
        for(auto& record:records)record.fresh=false;
        outputptr.resize(active.size()+1);
    }

    bool matches(I p,I n,const I* offsets,const I* inner,const I* outer,
                 const I* vi,const I* vo,const I* pi,const I* po) const {
        if(!initialized||p!=patches||n!=total||dofs.size()!=std::size_t(p))return false;
        Key current;
        for(I k=0;k<p;++k) {
            patch_dofs(inner[offsets[k]],outer[offsets[k]],vi,vo,pi,po,current.data());
            if(current!=dofs[k])return false;
        }
        return true;
    }

    void prepare(I p,I n,const I* offsets,const I* inner,const I* outer,
                 const I* vi,const I* vo,const I* pi,const I* po,int threads) {
        auto started=std::chrono::steady_clock::now();
        I slotcap=detail[6],rowcap=detail[7];
        std::fill(detail,detail+8,0);std::fill(times,times+5,0.0);
        detail[6]=slotcap;detail[7]=rowcap;
        require(p>=0&&p<=INT_MAX&&n>=0&&n<=INT_MAX,"unsupported interface dimensions");
        require(fsi_valid_thread_count(threads),"thread count outside the available CPU allocation");
        require(std::size_t(p)<=std::numeric_limits<std::size_t>::max()/LL,"slot count overflow");
        if(matches(p,n,offsets,inner,outer,vi,vo,pi,po)) {
            detail[0]=1;detail[3]=index.size();
            times[0]=times[4]=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();return;
        }
        pending_dofs.resize(p);
        for(I k=0;k<p;++k) {
            auto& key=pending_dofs[k];
            patch_dofs(inner[offsets[k]],outer[offsets[k]],vi,vo,pi,po,key.data());
            for(I d:key)require(d>=0&&d<n,"global dof outside matrix");
        }
        bool full=n!=total||active.empty();
        pending_records.assign(p,-1);std::vector<int> references(records.size(),0);
        next_usage.assign(active.size(),0);
        if(!full) {
            for(I k=0;k<p;++k) {
                auto found=index.find(pending_dofs[k]);
                if(found!=index.end()) {
                    int id=found->second;pending_records[k]=id;++references[id];
                    for(int r:records[id].local)++next_usage[r];
                } else {
                    for(I d:pending_dofs[k]) {
                        int r=active_id(d);if(r<0){full=true;break;}++next_usage[r];
                    }
                    if(full)break;
                }
            }
            if(!full&&std::find(next_usage.begin(),next_usage.end(),0)!=next_usage.end())full=true;
        }
        if(full) {
            detail[0]=0;detail[5]=index.size();
            index.clear();index.reserve(p);records.clear();free_records.clear();rows.clear();slot_blocks.clear();
            total=n;active.clear();active.reserve(std::size_t(p)*L);
            for(const auto& key:pending_dofs)active.insert(active.end(),key.begin(),key.end());
            std::sort(active.begin(),active.end());active.erase(std::unique(active.begin(),active.end()),active.end());
            global_active.clear();
            // Dense numbering only when its storage is proportionate; gaps can
            // approach INT_MAX without a giant auxiliary allocation.
            if(std::size_t(n)<=std::max<std::size_t>(1000000,active.size()*8)) {
                global_active.assign(n,-1);
                for(std::size_t r=0;r<active.size();++r)global_active[active[r]]=r;
            }
            rows.resize(active.size());next_usage.assign(active.size(),0);
            pending_records.assign(p,-1);dirty.assign(active.size(),1);
        } else {
            detail[0]=2;dirty.assign(active.size(),0);
            for(auto it=index.begin();it!=index.end();) {
                int id=it->second;
                if(!references[id]) {
                    for(int r:records[id].local)dirty[r]=1;
                    free_records.push_back(id);it=index.erase(it);++detail[5];
                } else {++detail[3];++it;}
            }
        }
        for(I k=0;k<p;++k) {
            int id=pending_records[k];
            if(id<0) {
                auto found=index.find(pending_dofs[k]);
                if(found!=index.end())id=found->second;
                else {
                    if(free_records.empty()){id=records.size();records.emplace_back();}
                    else {id=free_records.back();free_records.pop_back();}
                    auto& record=records[id];record.fresh=true;
                    for(int r=0;r<L;++r) {
                        record.local[r]=active_id(pending_dofs[k][r]);
                        require(record.local[r]>=0,"internal active-numbering mismatch");
                        dirty[record.local[r]]=1;
                    }
                    index.emplace(pending_dofs[k],id);++detail[4];
                }
            }
            pending_records[k]=id;
            if(full)for(int r:records[id].local)++next_usage[r];
        }
        reserve_slots();patches=p;
        dofs.swap(pending_dofs);patch_records.swap(pending_records);usage.swap(next_usage);
        auto numbered=std::chrono::steady_clock::now();
        build_links();
        auto linked=std::chrono::steady_clock::now();
        times[0]=std::chrono::duration<double>(numbered-started).count();
        times[1]=std::chrono::duration<double>(linked-numbered).count();
        update_rows(threads);
        detail[6]=slot_blocks.size()*slot_block*std::size_t(LL)*sizeof(int);
        detail[7]=0;for(const auto& row:rows)detail[7]+=row.capacity*sizeof(double)+row.columns.capacity()*sizeof(int);
        initialized=true;
        times[4]=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    }

    void assemble(const I* offsets,const double* points,const double* weights,
                  const I* inner,const I* outer,const double* ci,const double* co,
                  const I* vi,const I* vo,const I* pi,const I* po,
                  const double* velocity,const double* center,double radius,
                  double viscosity,double penalty,int threads,int batch,
                  const double* normals=nullptr,double velocity_skew_sign=1,bool curved=false) {
        require(fsi_valid_thread_count(threads)&&batch>=1,"invalid threads or batch size");
        require(std::isfinite(radius)&&std::isfinite(viscosity)&&std::isfinite(penalty)
            &&radius>0&&viscosity>=0&&penalty>=0,"invalid integral parameters");
        for(I p=0;p<patches;++p) {
            I first=offsets[p],last=offsets[p+1];require(first<last,"empty quadrature patch");
            for(I q=first;q<last;++q)
                require(inner[q]==inner[first]&&outer[q]==outer[first],"mixed owners inside a patch");
        }
        const int na=active.size();
        if(patches==0){workspace_bytes=0;outputptr.assign(1,0);return;}
        int count=std::min<I>(threads,patches),capacity=std::min<I>(batch,patches);
        auto requested=std::size_t(capacity)*LL;
        if(requested>workspace_capacity){workspace.reset(new double[requested]);workspace_capacity=requested;}
        workspace_bytes=requested*sizeof(double);double* local=workspace.get();
        cursor=linkptr;
        std::vector<int> bounds(count+1);bounds[0]=0;bounds[count]=na;
        for(int t=1;t<count;++t)
            bounds[t]=std::lower_bound(linkptr.begin(),linkptr.end(),links.size()*t/count)-linkptr.begin();
        Barrier barrier(count);std::atomic<I> next{0};
        // All buffers and row-local slots are validated before this region.
        // A single owner accumulates each row in current patch/local-row order.
        team(count,[&](int t) {
            for(int r=bounds[t];r<bounds[t+1];++r)
                std::fill_n(rows[r].values.get(),rows[r].columns.size(),0.0);
            for(I first=0;first<patches;first+=capacity) {
                I last=std::min<I>(patches,first+capacity);
                if(t==0)next.store(first);barrier.wait();
                while(true) {
                    I p=next.fetch_add(1);if(p>=last)break;
                    fsi_integrate_patch(offsets[p],offsets[p+1],points,weights,inner,outer,
                        ci,co,vi,vo,pi,po,velocity,center,radius,viscosity,penalty,
                        local+std::size_t(p-first)*LL,nullptr,normals,velocity_skew_sign,curved);
                }
                barrier.wait();
                for(int r=bounds[t];r<bounds[t+1];++r) {
                    auto& k=cursor[r];auto values=rows[r].values.get();
                    while(k<linkptr[r+1]&&links[k].patch<last) {
                        auto link=links[k++];const int* map=slots(patch_records[link.patch])+link.row*L;
                        const double* row=local+std::size_t(link.patch-first)*LL+link.row*L;
                        int end=link.row<60?L:60;
                        for(int c=0;c<end;++c)if(row[c]!=0.0)values[map[c]]+=row[c];
                    }
                }
                barrier.wait();
            }
        });
        parallel_rows(na,threads,[&](int r) {
            I nonzero=0;auto values=rows[r].values.get();
            for(std::size_t k=0;k<rows[r].columns.size();++k) {
                require(std::isfinite(values[k]),"non-finite assembled value");nonzero+=values[k]!=0.0;
            }
            outputptr[r+1]=nonzero;
        });
        outputptr[0]=0;for(int r=0;r<na;++r)outputptr[r+1]+=outputptr[r];
    }

    void export_csr(I* ptr,int* indices,double* data,int threads) const {
        require(fsi_valid_thread_count(threads),"thread count outside the available CPU allocation");
        I previous=0;
        for(std::size_t r=0;r<active.size();++r) {
            std::fill(ptr+previous,ptr+active[r]+1,outputptr[r]);previous=active[r]+1;
        }
        std::fill(ptr+previous,ptr+total+1,outputptr.back());
        parallel_rows(active.size(),threads,[&](int r) {
            auto target=outputptr[r];const auto& row=rows[r];
            for(std::size_t k=0;k<row.columns.size();++k)if(row.values[k]!=0.0) {
                indices[target]=active[row.columns[k]];data[target++]=row.values[k];
            }
        });
    }
};

template<class F> int checked(F f) {
    error_message.clear();try{f();return 0;}
    catch(const std::invalid_argument& e){error_message=e.what();return 1;}
    catch(const std::exception& e){error_message=e.what();return 2;}
    catch(...){error_message="unknown sparse interface error";return 3;}
}
}

extern "C" const char* fsi_sparse_last_error(){return error_message.c_str();}
extern "C" void* fsi_sparse_create(I p,I n,const I* offsets,const I* inner,const I* outer,
    const I* vi,const I* vo,const I* pi,const I* po,int threads) {
    Plan* result=nullptr;checked([&]{result=new Plan(p,n,offsets,inner,outer,vi,vo,pi,po,threads);});return result;
}
extern "C" void fsi_sparse_destroy(void* handle){delete static_cast<Plan*>(handle);}
extern "C" int fsi_sparse_matches(void* handle,I p,I n,const I* offsets,const I* inner,
    const I* outer,const I* vi,const I* vo,const I* pi,const I* po) {
    int match=0;int status=checked([&]{require(handle,"null plan");match=static_cast<Plan*>(handle)->matches(p,n,offsets,inner,outer,vi,vo,pi,po);});
    return status?-1:match;
}
extern "C" int fsi_sparse_update(void* handle,I p,I n,const I* offsets,const I* inner,
    const I* outer,const I* vi,const I* vo,const I* pi,const I* po,int threads) {
    return checked([&]{require(handle,"null plan");static_cast<Plan*>(handle)->prepare(p,n,offsets,inner,outer,vi,vo,pi,po,threads);});
}
extern "C" int fsi_sparse_details(void* handle,I* info,double* seconds) {
    return checked([&]{require(handle,"null plan");auto& p=*static_cast<Plan*>(handle);
        std::copy(p.detail,p.detail+8,info);std::copy(p.times,p.times+5,seconds);});
}
extern "C" int fsi_sparse_assemble(void* handle,const I* offsets,const double* points,
    const double* weights,const I* inner,const I* outer,const double* ci,const double* co,
    const I* vi,const I* vo,const I* pi,const I* po,const double* velocity,const double* center,
    double radius,double viscosity,double penalty,int threads,int batch) {
    return checked([&]{require(handle,"null plan");static_cast<Plan*>(handle)->assemble(offsets,points,weights,
        inner,outer,ci,co,vi,vo,pi,po,velocity,center,radius,viscosity,penalty,threads,batch);});
}
extern "C" int fsi_sparse_assemble_normals(void* handle,const I* offsets,const double* points,
    const double* weights,const I* inner,const I* outer,const double* ci,const double* co,
    const I* vi,const I* vo,const I* pi,const I* po,const double* velocity,const double* center,
    const double* normals,double radius,double viscosity,double penalty,int threads,int batch,
    double velocity_skew_sign) {
    return checked([&]{
        require(handle && normals,"null plan or normals");
        require(velocity_skew_sign==1 || velocity_skew_sign==-1,"invalid velocity skew sign");
        static_cast<Plan*>(handle)->assemble(offsets,points,weights,inner,outer,ci,co,vi,vo,pi,po,
            velocity,center,radius,viscosity,penalty,threads,batch,normals,velocity_skew_sign);
    });
}
extern "C" int fsi_sparse_assemble_normals_curved(void* handle,const I* offsets,const double* points,
    const double* weights,const I* inner,const I* outer,const double* ci,const double* co,
    const I* vi,const I* vo,const I* pi,const I* po,const double* velocity,const double* center,
    const double* normals,double radius,double viscosity,double penalty,int threads,int batch,
    double velocity_skew_sign) {
    return checked([&]{
        require(handle && normals,"null plan or normals");
        require(velocity_skew_sign==1 || velocity_skew_sign==-1,"invalid velocity skew sign");
        static_cast<Plan*>(handle)->assemble(offsets,points,weights,inner,outer,ci,co,vi,vo,pi,po,
            velocity,center,radius,viscosity,penalty,threads,batch,normals,velocity_skew_sign,true);
    });
}
extern "C" int fsi_sparse_sizes(void* handle,I* info) {
    return checked([&]{require(handle,"null plan");auto& p=*static_cast<Plan*>(handle);
        info[0]=p.active.size();info[1]=p.structural;info[2]=p.outputptr.back();
        info[3]=p.slot_blocks.size()*Plan::slot_block*std::size_t(LL)*sizeof(int);info[4]=p.workspace_bytes;
        info[7]=p.workspace_capacity*sizeof(double);
        info[5]=p.structural*sizeof(int)+p.active.size()*sizeof(Row);
        info[6]=(p.dofs.capacity()+p.pending_dofs.capacity())*sizeof(Key)+p.records.capacity()*sizeof(Record)
            +p.links.capacity()*sizeof(Link)+p.linkptr.capacity()*sizeof(std::size_t)
            +p.global_active.capacity()*sizeof(int)+p.index.size()*(sizeof(Key)+sizeof(int)+2*sizeof(void*))
            +p.index.bucket_count()*sizeof(void*);});
}
extern "C" int fsi_sparse_export(void* handle,I* ptr,int* indices,double* data,int threads) {
    return checked([&]{require(handle,"null plan");static_cast<Plan*>(handle)->export_csr(ptr,indices,data,threads);});
}
extern "C" int fsi_sparse_active(void* handle,I* active) {
    return checked([&]{require(handle,"null plan");auto& p=*static_cast<Plan*>(handle);std::copy(p.active.begin(),p.active.end(),active);});
}
