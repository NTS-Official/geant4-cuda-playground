#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace photon {
using Count = unsigned long long;
constexpr int cells = 200, coarse = 20, energies = 502, materials = 3;
constexpr double side = 20., initial = 511., cutoff = 10.;
constexpr Count scale = 1000000; // Integer micro-keV avoids order-dependent atomic sums.
enum class Source { beam, point, broad };
enum class Method { dda, woodcock, local, wavefront };
struct Run { Source source; Method method; Count n, seed; int batch; bool profile; };
struct Pair { double compton, photo; HD double total() const { return compton + photo; } };
struct Phantom {
    Pair xs[energies][materials];
    unsigned char grid[cells*cells*cells], masks[coarse*coarse*coarse], all;
};
struct Score {
    Count spectrum[512], first[cells], deposited[cells], escaped_energy;
    Count collisions, nulls, crossings, errors;
    Count candidates_by_energy[6], nulls_by_energy[6], crossings_by_stage[2];
};
HD void add(Count& value, Count amount = 1) {
#ifdef __CUDA_ARCH__
    atomicAdd(&value, amount);
#else
    value += amount;
#endif
}
HD Count quantize(double energy) { return static_cast<Count>(energy * scale + .5); }
HD Count mix(Count z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
struct Random {
    Count state;
    HD double uniform() {
        state += 0x9e3779b97f4a7c15ULL;
        return (static_cast<double>(mix(state) >> 12) + .5) * 0x1p-52;
    }
};
struct Vec {
    double v[3];
    HD Vec along(Vec d, double t) const {
        return {{v[0]+d.v[0]*t, v[1]+d.v[1]*t, v[2]+d.v[2]*t}};
    }
};
struct Track { Vec pos, dir; double energy; Random rng; int order; };
HD Vec rotate(Vec axis, double cosine, Random& rng) {
    const double phi = 6.283185307179586 * rng.uniform();
    const double sine = sqrt(fmax(0., 1.-cosine*cosine));
    const double x = axis.v[0], y = axis.v[1], z = axis.v[2];
    const double r = sqrt(x*x+y*y);
    const double u = r > 0 ? x/r : 1., v = r > 0 ? y/r : 0.;
    const double a = sine*cos(phi), b = sine*sin(phi);
    return {{x*cosine + u*z*a - v*b, y*cosine + v*z*a + u*b, z*cosine - r*a}};
}
HD Track emit(const Run& run, Count id) {
    Track t{{{10,10,0}}, {{0,0,1}}, initial, {mix((run.seed << 32) | id)}, 0};
    if (run.source == Source::point) {
        t.pos.v[2] = 10;
        const double cosine = 2*t.rng.uniform()-1;
        t.dir = rotate(t.dir, cosine, t.rng);
    } else if (run.source == Source::broad) {
        for (int i = 0; i < 2; ++i) t.pos.v[i] = side*t.rng.uniform();
    }
    return t;
}
HD Pair lookup(const Phantom& p, double energy, int m) {
    const int lo = static_cast<int>(energy-cutoff);
    const Pair a = p.xs[lo][m];
    if (lo == energies-1) return a;
    const Pair b = p.xs[lo+1][m];
    const double f = energy-cutoff-lo;
    return {a.compton+f*(b.compton-a.compton), a.photo+f*(b.photo-a.photo)};
}
HD int cell(double x, int count) {
    const int i = static_cast<int>(x*(count/side));
    return i < 0 ? 0 : (i >= count ? count-1 : i);
}
HD int index(int x, int y, int z, int count) { return (z*count+y)*count+x; }
HD int voxel(Vec pos) {
    return index(cell(pos.v[0], cells), cell(pos.v[1], cells), cell(pos.v[2], cells), cells);
}

// Distances are measured from the last real collision. Equal face distances
// simply visit a zero-length interval before the next axis advances.
struct Cursor {
    int ijk[3], step[3];
    double edge[3], stride[3];
    HD Cursor(const Track& t, int count) {
        for (int i=0; i<3; ++i) {
            const double d = t.dir.v[i], x = t.pos.v[i];
            ijk[i] = cell(x, count);
            step[i] = d > 0 ? 1 : -1;
            const double face = (ijk[i]+(d > 0)) * (side/count);
            edge[i] = d == 0 ? 1e100 : fmax(0., (face-x)/d);
            stride[i] = d == 0 ? 1e100 : (side/count)/fabs(d);
        }
    }
    HD int next() const {
        const int i = edge[0] <= edge[1] ? 0 : 1;
        return edge[i] <= edge[2] ? i : 2;
    }
};

struct Hit { Pair rates; int layer; }; // layer -1 means escape

template<Method mode, bool profile>
HD Hit flight(Track& t, const Phantom& p, Score& s) {
    constexpr int count = mode == Method::dda ? cells : (mode == Method::local ? coarse : 1);
    Cursor cur(t, count);
    double start = 0., tau = -log(t.rng.uniform());
    while (true) {
        const int axis = cur.next();
        const double end = cur.edge[axis];
        const int idx = index(cur.ijk[0], cur.ijk[1], cur.ijk[2], count);
        if constexpr (mode == Method::dda) {
            const Pair rates = lookup(p, t.energy, p.grid[idx]);
            const double depth = rates.total()*(end-start);
            if (tau < depth) {
                t.pos = t.pos.along(t.dir, start + tau/rates.total());
                return {rates, cur.ijk[2]};
            }
            tau -= depth;
        } else {
            const unsigned mask = mode == Method::local ? p.masks[idx] : p.all;
            double majorant = 0.;
            for (int m=0; m<materials; ++m) {
                if (mask & (1u<<m)) majorant = fmax(majorant, lookup(p,t.energy,m).total());
            }
            // Carry the residual optical depth across macro-cell boundaries.
            while (majorant > 0 && tau < majorant*(end-start)) {
                start += tau/majorant;
                const Vec pos = t.pos.along(t.dir, start);
                const Pair rates = lookup(p, t.energy, p.grid[voxel(pos)]);
                if (rates.total() > majorant) {
                    add(s.errors);
                    return {{}, -1};
                }
                [[maybe_unused]] const int bin = static_cast<int>(t.energy/100.);
                if constexpr (profile) add(s.candidates_by_energy[bin]);
                if (t.rng.uniform()*majorant < rates.total()) {
                    t.pos = pos;
                    return {rates, cell(pos.v[2],cells)};
                }
                if constexpr (profile) { add(s.nulls); add(s.nulls_by_energy[bin]); }
                tau = -log(t.rng.uniform());
            }
            tau -= majorant*(end-start);
        }
        start = end;
        cur.ijk[axis] += cur.step[axis];
        if (cur.ijk[axis] < 0 || cur.ijk[axis] >= count) return {{}, -1};
        cur.edge[axis] += cur.stride[axis];
        if constexpr (profile) { add(s.crossings); add(s.crossings_by_stage[t.order != 0]); }
    }
}

HD void scatter(Track& t) {
    // Uniform cos(theta) proposal. The KN angular weight is bounded by 2.
    double c, k, weight;
    do {
        c = 2*t.rng.uniform()-1;
        k = 1./(1.+(t.energy/510.99895)*(1.-c));
        weight = k*k*(k+1./k-1.+c*c);
    } while (2*t.rng.uniform() > weight);
    t.dir = rotate(t.dir, c, t.rng);
    t.energy *= k;
}

template<bool profile>
HD bool interact(Track& t, Hit hit, Score& s) {
    if (hit.layer < 0) {
        add(s.spectrum[static_cast<int>(t.energy)]);
        add(s.escaped_energy, quantize(t.energy));
        return false;
    }
    if (t.order == 0) add(s.first[hit.layer]);
    if constexpr (profile) add(s.collisions);
    const Count before = quantize(t.energy);
    if (t.rng.uniform()*hit.rates.total() < hit.rates.compton) {
        scatter(t);
        if (t.energy >= cutoff) {
            add(s.deposited[hit.layer], before-quantize(t.energy));
            if (++t.order < 10000) return true;
            add(s.errors); // Never silently truncate a long history.
            return false;
        }
    }
    add(s.deposited[hit.layer], before);
    return false;
}

template<Method mode, bool profile>
HD void trace(const Run& run, Count id, const Phantom& p, Score& s) {
    Track track = emit(run, id);
    while (interact<profile>(track, flight<mode,profile>(track,p,s), s)) {}
}

struct Timing { double seconds; const char* device; };
Timing run_gpu(const Run&, const Phantom&, Score&);
} // namespace photon

