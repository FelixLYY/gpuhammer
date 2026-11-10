#include <cuda_runtime.h>

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

uint64_t number(const std::string &text) {
    uint64_t value = 0;
    auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid unsigned integer: " + text);
    return value;
}

struct Job {
    uint64_t id, a, b, samples, pause_every, pause_ns;
};

struct Sample {
    uint64_t start_ns, end_ns, cycles, pause_elapsed_ns;
};

__device__ __forceinline__ uint64_t timer_ns() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

// Consume the loaded value before reading the end clock, forcing completion.
__device__ __forceinline__ uint64_t load_latency(uint8_t *address,
                                                uint32_t &sum) {
    uint64_t start, end;
    asm volatile(
        "{ .reg .u32 loaded, used;\n\t"
        "discard.global.L2 [%3], 128;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "ld.volatile.global.u32 loaded, [%3];\n\t"
        "add.u32 used, loaded, %2;\n\t"
        "mov.u32 %2, used;\n\t"
        "mov.u64 %1, %%clock64;\n\t"
        "}" : "=l"(start), "=l"(end), "+r"(sum) : "l"(address) : "memory");
    return end - start;
}

__global__ void trace(uint8_t *layout, Job job, Sample *output,
                      uint32_t *checksum) {
    uint32_t sum = 0;
    for (uint64_t i = 0; i < job.samples; ++i) {
        uint64_t pause_elapsed = 0;
        if (i && job.pause_every && i % job.pause_every == 0) {
            uint64_t begin = timer_ns();
            while (timer_ns() - begin < job.pause_ns) {}
            pause_elapsed = timer_ns() - begin;
        }
        uint8_t *address = layout + ((i % 2 == 0) ? job.a : job.b);
        uint64_t begin = timer_ns();
        uint64_t cycles = load_latency(address, sum);
        uint64_t end = timer_ns();
        output[i] = {begin, end, cycles, pause_elapsed};
    }
    *checksum = sum;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: row_interference_trace <allocation_bytes> <jobs.txt> "
                "<samples.csv> <metadata.txt>");
        uint64_t size = number(argv[1]);
        if (size < 128 || size % 128)
            throw std::invalid_argument("allocation must be a positive multiple of 128");
        std::ifstream input(argv[2]);
        if (!input) throw std::runtime_error("cannot open jobs file");
        std::vector<Job> jobs;
        std::string line;
        uint64_t max_samples = 0;
        while (std::getline(input, line)) {
            std::istringstream fields(line);
            std::vector<std::string> tokens;
            std::string token;
            while (fields >> token) tokens.push_back(token);
            if (tokens.size() != 6)
                throw std::invalid_argument("each job needs six integer fields");
            Job job{number(tokens[0]), number(tokens[1]), number(tokens[2]),
                    number(tokens[3]), number(tokens[4]), number(tokens[5])};
            if (job.a > size - 128 || job.b > size - 128 ||
                job.a % 128 || job.b % 128 ||
                job.samples < 2 || job.samples > 1000000 ||
                job.pause_ns > 10000000 ||
                (job.pause_every && job.pause_every < 2))
                throw std::invalid_argument("invalid offset, samples, or pause in job");
            if (job.id != jobs.size())
                throw std::invalid_argument("job IDs must be sequential from zero");
            jobs.push_back(job);
            if (job.samples > max_samples) max_samples = job.samples;
        }
        if (jobs.empty()) throw std::invalid_argument("no jobs supplied");
        std::ofstream output(argv[3]), metadata(argv[4]);
        if (!output || !metadata) throw std::runtime_error("cannot open output files");
        output.exceptions(std::ios::badbit | std::ios::failbit);
        metadata.exceptions(std::ios::badbit | std::ios::failbit);
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        metadata << "device=" << prop.name << "\nallocation_bytes=" << size
                 << "\nplacement=unverified_saved_offsets\nprotocol=serial_alternating_loads"
                 << "\nclock_rate_khz_nominal=" << prop.clockRate << '\n';
        uint8_t *layout = nullptr;
        Sample *samples = nullptr;
        uint32_t *checksum = nullptr;
        check(cudaMalloc(&layout, size));
        check(cudaMemset(layout, 0, size));
        check(cudaMalloc(&samples, max_samples * sizeof(Sample)));
        check(cudaMalloc(&checksum, sizeof(uint32_t)));
        std::vector<Sample> host(max_samples);
        output << "job,sample,requested_loads,start_ns,end_ns,load_cycles,pause_elapsed_ns\n";
        for (const Job &job : jobs) {
            trace<<<1, 1>>>(layout, job, samples, checksum);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(host.data(), samples, job.samples * sizeof(Sample),
                             cudaMemcpyDeviceToHost));
            for (uint64_t i = 0; i < job.samples; ++i) {
                const Sample &s = host[i];
                output << job.id << ',' << i << ',' << i + 1 << ','
                       << s.start_ns << ',' << s.end_ns << ',' << s.cycles
                       << ',' << s.pause_elapsed_ns << '\n';
            }
            output.flush();
            std::cout << "completed job " << job.id << " of " << jobs.size() << '\n';
        }
        check(cudaFree(checksum));
        check(cudaFree(samples));
        check(cudaFree(layout));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "row-interference-trace: " << error.what() << '\n';
        return 1;
    }
}
