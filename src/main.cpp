#include "transport.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace photon {
using Clock = std::chrono::steady_clock;

Run read_run(Phantom& p) {
    int version, source, method, profile, boxes;
    Run run{};
    if (!(std::cin >> version >> source >> method >> run.n >> run.seed >> run.batch >> profile >> boxes)
        || version != 1 || source < 0 || source > 2 || method < 0 || method > 3 || run.n == 0
        || run.n > 1000000000 || run.seed > 0xffffffffULL || run.batch < 1 || run.batch > 1048576
        || profile < 0 || profile > 1 || boxes < 0 || boxes > 32)
        throw std::invalid_argument("Invalid input header; use python -m experiments.run");
    run.source = static_cast<Source>(source);
    run.method = static_cast<Method>(method);
    run.profile = profile != 0;
    for (int i=0; i<boxes; ++i) {
        int m, lo[3], hi[3];
        if (!(std::cin >> m >> lo[0] >> lo[1] >> lo[2] >> hi[0] >> hi[1] >> hi[2]) || m<1 || m>=materials)
            throw std::invalid_argument("Invalid insert");
        for (int a=0; a<3; ++a)
            if (lo[a]<0 || hi[a]>cells || hi[a]<=lo[a]) throw std::invalid_argument("Invalid extent");
        for (int z=lo[2]; z<hi[2]; ++z)
            for (int y=lo[1]; y<hi[1]; ++y)
                for (int x=lo[0]; x<hi[0]; ++x) {
                    auto& voxel_id = p.grid[index(x,y,z,cells)];
                    if (voxel_id) throw std::invalid_argument("Overlapping inserts");
                    voxel_id = static_cast<unsigned char>(m);
                }
    }
    constexpr int width = cells / coarse;
    for (int z=0; z<cells; ++z)
        for (int y=0; y<cells; ++y)
            for (int x=0; x<cells; ++x) {
                const auto bit = static_cast<unsigned char>(1 << p.grid[index(x,y,z,cells)]);
                p.masks[index(x/width,y/width,z/width,coarse)] |= bit;
                p.all |= bit;
            }
    for (auto& row : p.xs) for (auto& xs : row) {
        if (!(std::cin >> xs.compton >> xs.photo) || !std::isfinite(xs.total()) ||
            xs.compton < 0 || xs.photo < 0 || xs.total() > 1e4)
            throw std::invalid_argument("Invalid cross section");
    }
    if (!(std::cin >> std::ws).eof()) throw std::invalid_argument("Unexpected trailing input");
    return run;
}

#ifndef USE_GPU
template<Method mode, bool profile>
Timing cpu(const Run& run, const Phantom& p, Score& s) {
    Score warm{};
    for (Count id=0; id<std::min<Count>(run.n,4096); ++id) trace<mode,profile>(run,id,p,warm);
    if (warm.errors) throw std::runtime_error("CPU warm-up failed");
    const auto start = Clock::now();
    for (Count id=0; id<run.n; ++id) trace<mode,profile>(run,id,p,s);
    return {std::chrono::duration<double>(Clock::now()-start).count(),"CPU"};
}
template<bool profile>
Timing run_cpu(const Run& run, const Phantom& p, Score& s) {
    switch (run.method) {
        case Method::dda: return cpu<Method::dda,profile>(run,p,s);
        case Method::woodcock: return cpu<Method::woodcock,profile>(run,p,s);
        case Method::local: return cpu<Method::local,profile>(run,p,s);
        default: throw std::invalid_argument("Wavefront requires CUDA");
    }
}
#endif

template<size_t N>
void write_array(const char* name, const Count (&values)[N], double divisor=1.) {
    std::cout << ",\"" << name << "\":[";
    for (size_t i=0; i<N; ++i) {
        if (i) std::cout << ',';
        if (divisor == 1.) std::cout << values[i];
        else std::cout << static_cast<double>(values[i])/divisor;
    }
    std::cout << ']';
}
void write_result(const Run& run, const Score& s, Timing timing) {
    const Count escaped = std::accumulate(std::begin(s.spectrum),std::end(s.spectrum),0ULL);
    const Count first = std::accumulate(std::begin(s.first),std::end(s.first),0ULL);
    const Count energy = std::accumulate(std::begin(s.deposited),std::end(s.deposited),s.escaped_energy);
    if (s.errors || first>run.n || escaped>run.n || escaped+first<run.n || energy!=run.n*quantize(initial))
        throw std::runtime_error("Transport invariant failed: majorant, history length, counts or energy");
    std::cout << std::setprecision(17) << "{\"device\":" << std::quoted(timing.device)
              << ",\"transport_s\":" << timing.seconds << ",\"escaped\":" << escaped
              << ",\"uncollided\":" << run.n-first << ",\"scattered_escaped\":" << escaped+first-run.n
              << ",\"escaped_keV\":" << static_cast<double>(s.escaped_energy)/scale;
    write_array("spectrum",s.spectrum);
    write_array("first_depth",s.first);
    write_array("deposit_keV",s.deposited,scale);
    if (run.profile) {
        std::cout << ",\"collisions\":" << s.collisions << ",\"null_collisions\":" << s.nulls
                  << ",\"crossings\":" << s.crossings;
        write_array("candidates_by_energy", s.candidates_by_energy);
        write_array("nulls_by_energy", s.nulls_by_energy);
        write_array("crossings_by_stage", s.crossings_by_stage);
    } else std::cout << ",\"collisions\":null,\"null_collisions\":null,\"crossings\":null";
    std::cout << "}\n" << std::flush;
    if (!std::cout) throw std::runtime_error("Failed to write complete result");
}
} // namespace photon

int main() try {
    using namespace photon;
    auto p = std::make_unique<Phantom>();
    const Run run = read_run(*p);
    Score s{};
#ifdef USE_GPU
    const auto timing = run_gpu(run,*p,s);
#else
    const auto timing = run.profile ? run_cpu<true>(run,*p,s) : run_cpu<false>(run,*p,s);
#endif
    write_result(run,s,timing);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

