// ARTI 503 - Group 2 - Stage 3: Sequential vs OpenMP-parallel image-enhancement pipeline
// Pipeline (unchanged algorithms from Stage 1): 3x3 median -> histogram count -> CDF/LUT -> pixel mapping.
// Build g++/MinGW: g++ -std=c++17 -O2 -fopenmp parallel_benchmark.cpp -o bench
// Build MSVC:      cl /std:c++17 /O2 /openmp parallel_benchmark.cpp
// Build macOS:     clang++ -std=c++17 -O2 -Xpreprocessor -fopenmp parallel_benchmark.cpp -lomp -o bench
// Run: ./bench machine=M4 cpu="Apple M4" cores=10 flags="-O2" sizes=1024,4096,8192 threads=1,2,4,8 sched=static runs=5 > result.csv
//   sched=static|dynamic|guided  chunk=<rows per chunk> (default: static 0, dynamic 16, guided 16)
//   noise=salt (default, identical to Stage 1/Assignment 2)  |  noise=saltpepper (adds black 0 pixels; different checksums)
#define _CRT_SECURE_NO_WARNINGS
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
using Image = std::vector<uint8_t>;
using Buf = std::unique_ptr<uint8_t[]>;
using Clock = std::chrono::steady_clock;
using Hist = std::array<uint64_t, 256>;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
// Uninitialised allocation: no serial memset; pages are first touched by the worker threads.
static Buf allocBuf(size_t n) { return Buf(new uint8_t[n]); }

// ---------- input (same generator as Stage 1) ----------
Image generateImage(int n, bool pepper) {
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(40, 180);
    Image img(static_cast<size_t>(n) * n);
    for (auto& p : img) p = static_cast<uint8_t>(dist(gen));
    for (size_t i = 0; i < img.size(); i += 100) img[i] = 255;                    // salt (as in Stage 1)
    if (pepper) for (size_t i = 50; i < img.size(); i += 100) img[i] = 0;         // optional pepper
    return img;
}
static inline uint8_t median9(const uint8_t* in, int n, int r, int c) {
    uint8_t v[9]; int k = 0;
    for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) v[k++] = in[(size_t)(r + x) * n + (c + y)];
    std::sort(v, v + 9);
    return v[4];
}
std::array<uint8_t, 256> makeLut(const Hist& h, size_t total) {   // sequential: only 256 values (same as Stage 1)
    std::array<uint64_t, 256> cdf{}; cdf[0] = h[0];
    for (int i = 1; i < 256; ++i) cdf[i] = cdf[i - 1] + h[i];
    uint64_t cdfMin = 0;
    for (int i = 0; i < 256; ++i) if (h[i] > 0) { cdfMin = cdf[i]; break; }
    std::array<uint8_t, 256> lut{};
    if (total == cdfMin) { for (int i = 0; i < 256; ++i) lut[i] = (uint8_t)i; }
    else for (int i = 0; i < 256; ++i) {
        if (cdf[i] <= cdfMin) lut[i] = 0;
        else lut[i] = (uint8_t)std::clamp((int)((double)(cdf[i] - cdfMin) * 255.0 / (double)(total - cdfMin)), 0, 255);
    }
    return lut;
}

// ---------- sequential baseline (Stage 1 logic) ----------
void medianSeq(const Image& in, Image& out, int n) {
    out = in;
    for (int r = 1; r < n - 1; ++r) for (int c = 1; c < n - 1; ++c) out[(size_t)r * n + c] = median9(in.data(), n, r, c);
}
void countSeq(const Image& img, Hist& h) { h.fill(0); for (uint8_t p : img) ++h[p]; }
void mapSeq(const Image& in, Image& out, const std::array<uint8_t, 256>& lut) { out.resize(in.size()); for (size_t i = 0; i < in.size(); ++i) out[i] = lut[in[i]]; }

// ---------- parallel versions ----------
// All three parallel loops partition the image by ROWS and use schedule(runtime), so one setting (sched/chunk) governs every stage.
// Median: reads only `in`, writes only its own row of `out` (borders copied by the same threads) -> no synchronisation, no serial `out = in`.
void medianPar(const uint8_t* in, uint8_t* out, int n) {
    #pragma omp parallel for schedule(runtime)
    for (int r = 0; r < n; ++r) {
        const uint8_t* i = in + (size_t)r * n; uint8_t* o = out + (size_t)r * n;
        if (r == 0 || r == n - 1) { std::memcpy(o, i, n); continue; }
        o[0] = i[0]; o[n - 1] = i[n - 1];
        for (int c = 1; c < n - 1; ++c) o[c] = median9(in, n, r, c);
    }
}
// Histogram: private 256-bin copy per thread, merged once per thread (replaces the racy shared histogram[pixel]++).
void countPar(const uint8_t* img, int n, Hist& h) {
    h.fill(0);
    #pragma omp parallel
    {
        Hist local{};
        #pragma omp for schedule(runtime) nowait
        for (int r = 0; r < n; ++r) { const uint8_t* row = img + (size_t)r * n; for (int c = 0; c < n; ++c) ++local[row[c]]; }
        #pragma omp critical(merge_hist)
        for (int b = 0; b < 256; ++b) h[b] += local[b];
    }
}
// Mapping: independent pixels, read-only LUT -> no synchronisation.
void mapPar(const uint8_t* in, uint8_t* out, int n, const std::array<uint8_t, 256>& lut) {
    #pragma omp parallel for schedule(runtime)
    for (int r = 0; r < n; ++r) { const uint8_t* i = in + (size_t)r * n; uint8_t* o = out + (size_t)r * n; for (int c = 0; c < n; ++c) o[c] = lut[i[c]]; }
}

struct Times { double med = 0, cnt = 0, cdf = 0, map = 0; double total() const { return med + cnt + cdf + map; } };
Times pipelineSeq(const Image& img, Image& result, int n) {
    Times t; Image med; Hist h; auto a = Clock::now();
    medianSeq(img, med, n); auto b = Clock::now(); t.med = secs(a, b);
    countSeq(med, h); auto c = Clock::now(); t.cnt = secs(b, c);
    auto lut = makeLut(h, med.size()); auto d = Clock::now(); t.cdf = secs(c, d);
    mapSeq(med, result, lut); t.map = secs(d, Clock::now());
    return t;
}
Times pipelinePar(const Image& img, Buf& result, int n) {
    const size_t N = (size_t)n * n; Times t; Hist h; auto a = Clock::now();
    Buf med = allocBuf(N); medianPar(img.data(), med.get(), n); auto b = Clock::now(); t.med = secs(a, b);
    countPar(med.get(), n, h); auto c = Clock::now(); t.cnt = secs(b, c);
    auto lut = makeLut(h, N); auto d = Clock::now(); t.cdf = secs(c, d);
    result = allocBuf(N); mapPar(med.get(), result.get(), n, lut); t.map = secs(d, Clock::now());
    return t;
}
uint64_t checksum(const uint8_t* p, size_t n) { uint64_t s = 0; for (size_t i = 0; i < n; ++i) s += p[i]; return s; }

// ---------- statistics ----------
struct Stat { double mean = 0, sd = 0, min = 0; };
static Stat stat(const std::vector<double>& v) {
    Stat s; s.min = *std::min_element(v.begin(), v.end()); for (double x : v) s.mean += x; s.mean /= v.size();
    if (v.size() > 1) { double q = 0; for (double x : v) q += (x - s.mean) * (x - s.mean); s.sd = std::sqrt(q / (v.size() - 1)); }   // sample SD (n-1)
    return s;
}
struct Series { std::vector<double> med, cnt, cdf, map, tot; void add(const Times& t) { med.push_back(t.med); cnt.push_back(t.cnt); cdf.push_back(t.cdf); map.push_back(t.map); tot.push_back(t.total()); } };

// ---------- machine information ----------
static std::string trim(std::string s) { size_t a = s.find_first_not_of(" \t\r\n"); size_t b = s.find_last_not_of(" \t\r\n"); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }
static std::string detectCpuName() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo"); std::string l;
    while (std::getline(f, l)) if (l.rfind("model name", 0) == 0 || l.rfind("Model", 0) == 0) { auto p = l.find(':'); if (p != std::string::npos) return trim(l.substr(p + 1)); }
#elif defined(__APPLE__)
    if (FILE* p = popen("sysctl -n machdep.cpu.brand_string", "r")) { char b[256] = {0}; if (fgets(b, sizeof b, p)) { pclose(p); return trim(b); } pclose(p); }
#elif defined(_WIN32)
    if (const char* e = std::getenv("PROCESSOR_IDENTIFIER")) return e;   // not the marketing name: pass cpu="..." to override
#endif
    return "unknown (pass cpu=\"...\")";
}
static const char* archName() {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86-64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "ARM64";
#else
    return "other";
#endif
}
static std::string compilerName() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__VERSION__)
    return __VERSION__;
#else
    return "unknown";
#endif
}
static std::string noComma(std::string s) { std::replace(s.begin(), s.end(), ',', ';'); return s; }
static std::vector<int> parseList(const std::string& s) { std::vector<int> v; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) v.push_back(std::stoi(t)); return v; }

int main(int argc, char** argv) {
    std::vector<int> sizes{1024, 4096, 8192}, threads{1, 2, 4, 8};
    std::string sched = "static", noise = "salt", cpu = detectCpuName(), machine = "machine1", cores = "not given", flags = "not given"; int runs = 5, chunk = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto val = [&](const char* k) { return a.substr(std::strlen(k)); };
        if (a.rfind("sizes=", 0) == 0) sizes = parseList(val("sizes="));
        else if (a.rfind("threads=", 0) == 0) threads = parseList(val("threads="));
        else if (a.rfind("sched=", 0) == 0) sched = val("sched=");
        else if (a.rfind("chunk=", 0) == 0) chunk = std::stoi(val("chunk="));
        else if (a.rfind("runs=", 0) == 0) runs = std::stoi(val("runs="));
        else if (a.rfind("noise=", 0) == 0) noise = val("noise=");
        else if (a.rfind("cpu=", 0) == 0) cpu = val("cpu=");
        else if (a.rfind("cores=", 0) == 0) cores = val("cores=");
        else if (a.rfind("machine=", 0) == 0) machine = val("machine=");
        else if (a.rfind("flags=", 0) == 0) flags = val("flags=");
    }
    if (chunk < 0) chunk = (sched == "static") ? 0 : 16;
    const bool pepper = (noise == "saltpepper");
    int logical = (int)std::thread::hardware_concurrency();
#ifdef _OPENMP
    omp_sched_t kind = sched == "dynamic" ? omp_sched_dynamic : sched == "guided" ? omp_sched_guided : omp_sched_static;
    omp_set_schedule(kind, chunk);
    logical = omp_get_num_procs();
    std::printf("# OpenMP version macro: %d\n", _OPENMP);
#else
    std::printf("# WARNING: compiled WITHOUT OpenMP: parallel versions run on one thread\n");
#endif
    std::printf("# machine=%s\n# cpu=%s\n# architecture=%s\n# physical_cores=%s\n# logical_processors=%d\n# compiler=%s\n# flags=%s\n", machine.c_str(), cpu.c_str(), archName(), cores.c_str(), logical, compilerName().c_str(), flags.c_str());
    std::printf("# schedule=%s chunk(rows)=%d (applied to median, histogram counting and pixel mapping) runs=%d noise=%s; 1 warm-up run per configuration is excluded; SD = sample standard deviation; *_min = fastest of the measured runs (reported alongside the mean)\n", sched.c_str(), chunk, runs, noise.c_str());
    std::printf("machine,size,version,threads,schedule,chunk,noise,median_s,median_sd,count_s,count_sd,cdf_s,map_s,map_sd,total_s,total_sd,speedup,efficiency,correct,checksum,total_min_s,median_min_s,speedup_min\n");
    const std::string mach = noComma(machine);
    for (int n : sizes) {
        const size_t N = (size_t)n * n;
        Image img = generateImage(n, pepper), ref, out;
        pipelineSeq(img, ref, n);   // warm-up + reference output
        Series sq; for (int r = 0; r < runs; ++r) { Times t = pipelineSeq(img, out, n); sq.add(t); }
        Stat sm = stat(sq.med), sc = stat(sq.cnt), scd = stat(sq.cdf), smp = stat(sq.map), st = stat(sq.tot);
        const uint64_t refSum = checksum(ref.data(), N);
        std::printf("%s,%d,sequential,1,-,-,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,1.00,1.00,YES,%llu,%.6f,%.6f,1.00\n", mach.c_str(), n, noise.c_str(), sm.mean, sm.sd, sc.mean, sc.sd, scd.mean, smp.mean, smp.sd, st.mean, st.sd, (unsigned long long)refSum, st.min, sm.min);
        for (int T : threads) {
#ifdef _OPENMP
            omp_set_num_threads(T);
#endif
            Buf res; pipelinePar(img, res, n);   // warm-up
            Series ps; bool ok = true;
            for (int r = 0; r < runs; ++r) { Times t = pipelinePar(img, res, n); ps.add(t); ok = ok && std::memcmp(res.get(), ref.data(), N) == 0; }
            Stat m = stat(ps.med), c = stat(ps.cnt), cd = stat(ps.cdf), mp = stat(ps.map), tt = stat(ps.tot);
            const double sp = st.mean / tt.mean;
            std::printf("%s,%d,parallel,%d,%s,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f,%.2f,%s,%llu,%.6f,%.6f,%.2f\n", mach.c_str(), n, T, sched.c_str(), chunk, noise.c_str(), m.mean, m.sd, c.mean, c.sd, cd.mean, mp.mean, mp.sd, tt.mean, tt.sd, sp, sp / T, ok ? "YES" : "NO", (unsigned long long)checksum(res.get(), N), tt.min, m.min, st.min / tt.min);
        }
    }
}
