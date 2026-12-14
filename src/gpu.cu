#include <cuda_runtime.h>
#include "transport.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace photon {
namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n=1) { check(cudaMalloc(&ptr,sizeof(T)*n),"cudaMalloc"); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Event {
    cudaEvent_t event;
    Event() { check(cudaEventCreate(&event),"cudaEventCreate"); }
    ~Event() { cudaEventDestroy(event); }
};
constexpr int threads = 128;
int blocks(int size) { return (size+threads-1)/threads; }

template<Method mode, bool profile>
__global__ void histories(Run run, Count offset, int n, const Phantom* p, Score* score) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n) trace<mode,profile>(run,offset+i,*p,*score);
}

// A queue stores each field contiguously; random state moves with the photon.
struct Queue {
    double* fields;
    Count* states;
    int* orders;
    int stride;
    __device__ Track read(int i) const {
        Track t{};
        for (int a=0; a<3; ++a) {
            t.pos.v[a] = fields[a*stride+i];
            t.dir.v[a] = fields[(a+3)*stride+i];
        }
        t.energy = fields[6*stride+i];
        t.rng.state = states[i];
        t.order = orders[i];
        return t;
    }
    __device__ void write(int i, const Track& t) const {
        for (int a=0; a<3; ++a) {
            fields[a*stride+i] = t.pos.v[a];
            fields[(a+3)*stride+i] = t.dir.v[a];
        }
        fields[6*stride+i] = t.energy;
        states[i] = t.rng.state;
        orders[i] = t.order;
    }
};
__global__ void generate(Run run, Count offset, int n, Queue q) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) q.write(i,emit(run,offset+i));
}
template<bool profile>
__global__ void advance(int n, Queue q, Hit* hits, const Phantom* p, Score* score) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    Track t = q.read(i);
    hits[i] = flight<Method::woodcock,profile>(t,*p,*score);
    q.write(i,t);
}
template<bool profile>
__global__ void compact(int n, Queue q, const Hit* hits, Queue next, int* count, Score* score) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    Track t = q.read(i);
    if (interact<profile>(t,hits[i],*score)) next.write(atomicAdd(count,1),t);
}

struct Wavefront {
    Buffer<double> fields;
    Buffer<Count> states;
    Buffer<int> orders, count;
    Buffer<Hit> hits;
    Queue first, second;
    explicit Wavefront(int n) : fields(14*n), states(2*n), orders(2*n), hits(n),
        first{fields.ptr,states.ptr,orders.ptr,n},
        second{fields.ptr+7*n,states.ptr+n,orders.ptr+n,n} {}
    template<bool profile>
    void launch(Run run, Count offset, int n, const Phantom* p, Score* score) {
        generate<<<blocks(n),threads>>>(run,offset,n,first);
        check(cudaGetLastError(),"generate");
        while (n) {
            check(cudaMemset(count.ptr,0,sizeof(int)),"clear queue");
            advance<profile><<<blocks(n),threads>>>(n,first,hits.ptr,p,score);
            check(cudaGetLastError(),"advance");
            compact<profile><<<blocks(n),threads>>>(n,first,hits.ptr,second,count.ptr,score);
            check(cudaGetLastError(),"compact");
            check(cudaMemcpy(&n,count.ptr,sizeof(n),cudaMemcpyDeviceToHost),"active photon count");
            std::swap(first,second);
        }
    }
};

template<bool profile>
void dispatch(Run run, const Phantom* p, Score* s, Wavefront& wave) {
    for (Count offset=0; offset<run.n; offset+=run.batch) {
        const int n = static_cast<int>(std::min<Count>(run.batch,run.n-offset));
        switch (run.method) {
            case Method::dda: histories<Method::dda,profile><<<blocks(n),threads>>>(run,offset,n,p,s); break;
            case Method::woodcock: histories<Method::woodcock,profile><<<blocks(n),threads>>>(run,offset,n,p,s); break;
            case Method::local: histories<Method::local,profile><<<blocks(n),threads>>>(run,offset,n,p,s); break;
            case Method::wavefront: wave.launch<profile>(run,offset,n,p,s); break;
        }
        check(cudaGetLastError(),"transport kernel");
    }
}
} // namespace

Timing run_gpu(const Run& run, const Phantom& p, Score& s) {
    static cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props,0),"CUDA device 0");
    Buffer<Phantom> phantom;
    Buffer<Score> score;
    Wavefront wave(run.method==Method::wavefront ? run.batch : 1);
    check(cudaMemcpy(phantom.ptr,&p,sizeof(p),cudaMemcpyHostToDevice),"copy phantom");
    Event start, stop;
    float ms = 0;
    for (int pass=0; pass<2; ++pass) {
        Run job = run;
        if (!pass) job.n = std::min<Count>(run.n,4096);
        check(cudaMemset(score.ptr,0,sizeof(s)),"clear scores");
        check(cudaEventRecord(start.event),"start timing");
        if (run.profile) dispatch<true>(job,phantom.ptr,score.ptr,wave);
        else dispatch<false>(job,phantom.ptr,score.ptr,wave);
        check(cudaEventRecord(stop.event),"stop timing");
        check(cudaEventSynchronize(stop.event),"wait for kernels");
        check(cudaEventElapsedTime(&ms,start.event,stop.event),"elapsed time");
    }
    check(cudaMemcpy(&s,score.ptr,sizeof(s),cudaMemcpyDeviceToHost),"read scores");
    return {ms/1000.,props.name};
}
} // namespace photon
