// RFM activation-burst probe.
//
// Goal: find how many distinct same-sub-bank row activations are needed to
// trigger an RFM (Refresh Management) refresh, which stalls the bank.
//
// Design:
//   * Launch one warp per activation, with a single thread per warp
//     (<<<num_activations, 1>>>), cooperatively so a grid-wide barrier is
//     legal.
//   * Each warp activates exactly ONE unique sub-bank row address (a volatile
//     load followed by an L2 discard so the next access must reach DRAM).
//   * All warps rendezvous at a grid barrier so every activation has been
//     issued before we probe.
//   * Warp 0 then times a single load of the primary address and returns that
//     latency. If the activation burst tripped RFM, the bank is busy doing a
//     refresh and the primary load is measurably slower.
//
// Sweeping num_activations and plotting the primary-load latency reveals the
// activation count at which RFM fires (a latency jump).
#define RFM_LEAKAGE_KERNEL_ONLY
#include "RFM_leakage.cu"
#include <cooperative_groups.h>
#include <cerrno>
#include <climits>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace cg = cooperative_groups;

// One warp per activation, one thread per warp. Each participating warp
// activates its own unique sub-bank row, the whole grid synchronizes, then
// warp 0 times a single primary-address load and stores the latency.
__global__ void RFM_ActivationBurst(volatile uint32_t* primary,
                                    volatile uint32_t* base,
                                    const int* row_indices,
                                    int num_activations,
                                    uint32_t* dummy,
                                    uint32_t* latency_out)
{
    cg::grid_group grid = cg::this_grid();
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = 0;

    // Each warp activates its unique sub-bank row (open the row, then discard
    // from L2 so the activation actually reaches the DRAM bank).
    if (id < num_activations) {
        volatile uint32_t* addr = base + row_indices[id] * NUM_Elems_CacheBlock;
        uint32_t temp;
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(addr));
        asm volatile("discard.global.L2 [%0], 128;" : "+l"(addr));
        acc += temp;
    }

    // Wait until every warp has issued its activation ("time before" vs
    // "time after all warps activate").
    grid.sync();

    // A single warp measures the primary-address load latency after the burst.
    if (id == 0) {
        uint32_t start, end, sum = 0;
        // The load-dependent predicate forces the end clock read to wait for the
        // loaded value; without it only the load's issue time (~45 cycles) is timed.
        asm volatile(
            "{\n\t"
            ".reg .u32 value;\n\t"
            ".reg .pred ready;\n\t"
            "mov.u32 %0, %%clock;\n\t"
            "ld.volatile.global.u32 value, [%3];\n\t"
            "add.u32 %2, %2, value;\n\t"
            "setp.eq.u32 ready, %2, 0;\n\t"
            "@ready mov.u32 %1, %%clock;\n\t"
            "@!ready mov.u32 %1, %%clock;\n\t"
            "}"
            : "=&r"(start), "=&r"(end), "+r"(sum) : "l"(primary) : "memory");
        *latency_out = end - start;
        acc += sum;
        asm volatile("discard.global.L2 [%0], 128;" : "+l"(primary));
    }

    // Keep the loads from being optimized away without perturbing timing.
    if (acc == 0xffffffffu)
        atomicAdd(dummy, acc);
}

static bool parse_index(const char* text, int minimum, int maximum, int& value)
{
    char* end;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno || end == text || *end || parsed < minimum || parsed > maximum)
        return false;
    value = static_cast<int>(parsed);
    return true;
}

// Parse a comma-separated list of positive integers (indices or counts).
static bool parse_list(const char* text, long minimum, std::vector<int>& out)
{
    const char* cursor = text;
    while (*cursor) {
        char* end;
        errno = 0;
        long parsed = strtol(cursor, &end, 10);
        if (errno || end == cursor || parsed < minimum || parsed > INT_MAX)
            return false;
        out.push_back(static_cast<int>(parsed));
        if (*end == '\0')
            break;
        if (*end != ',')
            return false;
        cursor = end + 1;
    }
    return !out.empty();
}

int main(int argc, char** argv)
{
    int primary;
    std::vector<int> rows;
    std::vector<int> activation_counts;
    int repeats;
    if (argc != 6 || !parse_index(argv[1], 0, 16383, primary) ||
        !parse_list(argv[2], 0, rows) ||
        !parse_list(argv[4], 1, activation_counts) ||
        !parse_index(argv[5], 1, INT_MAX, repeats)) {
        fprintf(stderr,
                "Usage: %s primary subbank_rows output_csv activations repeats\n"
                "  primary        primary cache-block index (0-16383)\n"
                "  subbank_rows   comma-separated unique sub-bank row indices,\n"
                "                 e.g. 37,69,101,133 (same sub-bank as primary)\n"
                "  output_csv     CSV file to write latencies to\n"
                "  activations    comma-separated activation counts to sweep,\n"
                "                 e.g. 1,2,4,8,16 (each <= number of rows)\n"
                "  repeats        kernel launches per activation count (>=1)\n",
                argv[0]);
        return 2;
    }
    const char* output_csv = argv[3];

    int device = 0;
    int cooperative = 0;
    gpuErrchk(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    if (!cooperative) {
        fprintf(stderr, "Device %d does not support cooperative launch.\n", device);
        return 1;
    }
    cudaDeviceProp prop;
    gpuErrchk(cudaGetDeviceProperties(&prop, device));

    // Cooperative launch needs every block resident at once; compute the cap.
    int blocks_per_sm = 0;
    gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, RFM_ActivationBurst, 1, 0));
    int max_blocks = blocks_per_sm * prop.multiProcessorCount;
    if (max_blocks < 1) {
        fprintf(stderr, "Cannot schedule any cooperative blocks.\n");
        return 1;
    }

    uint32_t* dummy;
    uint32_t* latency;
    int* row_buffer;
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&pages_2MB), PAGE_SIZE));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&dummy), sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&latency), sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&row_buffer), rows.size() * sizeof(int)));
    gpuErrchk(cudaMemset(pages_2MB, 0, PAGE_SIZE));
    gpuErrchk(cudaMemset(dummy, 0, sizeof(uint32_t)));
    gpuErrchk(cudaMemcpy(row_buffer, rows.data(), rows.size() * sizeof(int),
                         cudaMemcpyHostToDevice));
    gpuErrchk(cudaDeviceSynchronize());

    uint32_t* primary_addr = pages_2MB + primary * NUM_Elems_CacheBlock;

    std::ofstream csv(output_csv);
    if (!csv) {
        fprintf(stderr, "Cannot open output CSV: %s\n", output_csv);
        return 2;
    }
    csv << "primary,num_activations,repeat,latency_cycles\n";

    int failures = 0;
    for (int count : activation_counts) {
        if (count > static_cast<int>(rows.size())) {
            fprintf(stderr,
                    "Skipping activations=%d: only %zu unique sub-bank rows available.\n",
                    count, rows.size());
            ++failures;
            continue;
        }
        if (count > max_blocks) {
            fprintf(stderr,
                    "Skipping activations=%d: exceeds cooperative capacity (%d blocks).\n",
                    count, max_blocks);
            ++failures;
            continue;
        }
        for (int repeat = 1; repeat <= repeats; ++repeat) {
            gpuErrchk(cudaMemset(latency, 0, sizeof(uint32_t)));
            void* args[] = {&primary_addr, &pages_2MB, &row_buffer, &count, &dummy, &latency};
            dim3 grid(count), block(1);
            cudaError_t status = cudaLaunchCooperativeKernel(
                reinterpret_cast<void*>(RFM_ActivationBurst), grid, block, args, 0, 0);
            if (status == cudaSuccess)
                status = cudaDeviceSynchronize();
            if (status != cudaSuccess) {
                fprintf(stderr, "activations=%d repeat=%d launch failed: %s\n", count,
                        repeat, cudaGetErrorString(status));
                ++failures;
                continue;
            }
            uint32_t host_latency = 0;
            gpuErrchk(cudaMemcpy(&host_latency, latency, sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost));
            csv << primary << "," << count << "," << repeat << "," << host_latency << "\n";
            std::cout << count << "\t" << repeat << "\t" << host_latency << std::endl;
        }
    }
    csv.close();

    gpuErrchk(cudaFree(row_buffer));
    gpuErrchk(cudaFree(latency));
    gpuErrchk(cudaFree(dummy));
    gpuErrchk(cudaFree(pages_2MB));
    return failures ? 1 : 0;
}
