#ifndef RFM_LEAKAGE_KERNEL_ONLY
#define RFM_LEAKAGE_KERNEL_ONLY
#define RFM_PRIMARY_TIMING_MAIN
#endif
#include "RFM_leakage.cu"
#include <fstream>
#include <cerrno>

static constexpr int SecondaryClockSamples = 1000;

struct AccessClockTimestamp {
    uint32_t start_clock;
    uint32_t end_clock;
    uint32_t smid;
};

static bool write_access_clock_timestamps(
    const std::string& path, const std::vector<AccessClockTimestamp>& timestamps,
    size_t count, uint32_t* primary, uint32_t* secondary, size_t time_elements)
{
    std::ofstream output(path);
    output << "role,access_index,virtual_address,smid,start_clock,end_clock,latency_cycles,"
              "interval_kind\n";
    for (size_t i = 0; i < count; ++i) {
        bool observer = i < time_elements;
        const AccessClockTimestamp& stamp = timestamps[i];
        output << (observer ? "primary" : "secondary") << ","
               << (observer ? i : i - time_elements) << ","
               << static_cast<void*>(observer ? primary : secondary) << ","
               << stamp.smid << "," << stamp.start_clock << "," << stamp.end_clock << ","
               << static_cast<uint32_t>(stamp.end_clock - stamp.start_clock) << ","
               << (observer ? "primary_timed_region" : "load_issue") << "\n";
    }
    output.close();
    return static_cast<bool>(output);
}

__global__ void RFM_PrimaryTiming(
    volatile uint32_t* primary, volatile uint32_t* secondary,
    uint32_t* dummy, uint32_t* times, AccessClockTimestamp* timestamps,
    unsigned int* primary_done, int secondary_loads, int time_elements)
{
    __shared__ AccessClockTimestamp secondary_timestamps[SecondaryClockSamples];
    if (blockIdx.x == 0) {
        uint32_t sum = 0;
        uint32_t smid = get_smid();
        uint32_t dummySumReceiver=0;
        uint32_t temp=0;
        uint32_t start, end;


        #pragma unroll 1
        for (int i = 0; i < time_elements; ++i) {
            // A load-dependent predicate forces the end read to wait for the addition.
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

            // asm volatile("mov.u32 %0, %%clock;" : "=r"(start));
            // asm volatile ("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(primary)); 
            // dummySumReceiver += temp;
            // asm volatile("mov.u32 %0, %%clock;" : "=r"(end));
                        
            times[i] = end - start;
            timestamps[i] = {start, end, smid};
            asm volatile("discard.global.L2 [%0], 128;" : "+l"(primary));
        }
        *dummy += sum;
        __threadfence();
        atomicExch(primary_done, 1u);
    } else {
        uint64_t start,end;
        uint32_t smid = get_smid();
        start = clock64();
        end = start;
        while(end - start < 1000 )
        {
            end = clock64();
        }
        
        // #pragma unroll 1
        // Run every requested load, but only the first SecondaryClockSamples fit
        // in the shared timestamp buffer, so cap logging to that capacity.
        int logged = secondary_loads < SecondaryClockSamples
                         ? secondary_loads : SecondaryClockSamples;
        for (int i = 0; i < secondary_loads; ++i) {
            uint32_t start_clock, end_clock, value;
            // Issue interval only: deliberately no dependency on the loaded value.
            asm volatile(
                "mov.u32 %0, %%clock;\n\t"
                "ld.volatile.global.u32 %2, [%3];\n\t"
                "mov.u32 %1, %%clock;"
                : "=&r"(start_clock), "=&r"(end_clock), "=&r"(value)
                : "l"(secondary) : "memory");
            if (i < logged)
                secondary_timestamps[i] = {start_clock, end_clock, smid};
            asm volatile("discard.global.L2 [%0], 128;" : "+l"(secondary));
        }
        // Shared memory lasts only for this block; defer its global flush until
        // the observer is done so flushing cannot overlap primary measurements.
        while (atomicAdd(primary_done, 0u) == 0u)
            __nanosleep(1000);
        for (int i = 0; i < logged; ++i)
            timestamps[time_elements + i] = secondary_timestamps[i];
    }
}

#ifdef RFM_PRIMARY_TIMING_MAIN
int main(int argc, char** argv)
{
    int indices[2];
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "Usage: %s primary secondary [secondary_loads [time_elements]] "
                "(indices 0-16383)\n", argv[0]);
        return 2;
    }
    for (int i = 0; i < 2; ++i) {
        char* end;
        errno = 0;
        long value = strtol(argv[i + 1], &end, 10);
        if (errno || end == argv[i + 1] || *end || value < 0 || value > 16383) {
            fprintf(stderr, "Invalid address index: %s\n", argv[i + 1]);
            return 2;
        }
        indices[i] = static_cast<int>(value);
    }
    int secondary_loads = 1000;
    if (argc >= 4) {
        char* end;
        errno = 0;
        long value = strtol(argv[3], &end, 10);
        if (errno || end == argv[3] || *end || value < 1) {
            fprintf(stderr, "Invalid secondary_loads: %s\n", argv[3]);
            return 2;
        }
        secondary_loads = static_cast<int>(value);
    }
    int time_elements = TimeElements;
    if (argc == 5) {
        char* end;
        errno = 0;
        long value = strtol(argv[4], &end, 10);
        if (errno || end == argv[4] || *end || value < 1 || value > INT_MAX) {
            fprintf(stderr, "Invalid time_elements: %s\n", argv[4]);
            return 2;
        }
        time_elements = static_cast<int>(value);
    }
    int logged = secondary_loads < SecondaryClockSamples ? secondary_loads
                                                         : SecondaryClockSamples;
    uint32_t* dummy;
    uint32_t* times;
    AccessClockTimestamp* timestamps;
    unsigned int* primary_done;
    std::vector<uint32_t> host_times(time_elements);
    std::vector<AccessClockTimestamp> host_timestamps(time_elements + SecondaryClockSamples);
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&pages_2MB), PAGE_SIZE));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&dummy), sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&times), time_elements * sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&timestamps),
                         host_timestamps.size() * sizeof(AccessClockTimestamp)));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&primary_done), sizeof(unsigned int)));
    gpuErrchk(cudaMemset(primary_done, 0, sizeof(unsigned int)));
    gpuErrchk(cudaMemset(pages_2MB, 0, PAGE_SIZE));
    gpuErrchk(cudaMemset(dummy, 0, sizeof(uint32_t)));
    gpuErrchk(cudaDeviceSynchronize());
    uint32_t* primary = pages_2MB + indices[0] * NUM_Elems_CacheBlock;
    uint32_t* secondary = pages_2MB + indices[1] * NUM_Elems_CacheBlock;
    RFM_PrimaryTiming<<<2,1>>>(primary, secondary, dummy, times, timestamps, primary_done,
                               secondary_loads, time_elements);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
    gpuErrchk(cudaMemcpy(host_times.data(), times, time_elements * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
    size_t valid_timestamps = static_cast<size_t>(time_elements) + logged;
    gpuErrchk(cudaMemcpy(host_timestamps.data(), timestamps,
                         valid_timestamps * sizeof(AccessClockTimestamp),
                         cudaMemcpyDeviceToHost));
    std::ofstream data("RFM_Leakage_data.txt");
    for (uint32_t latency : host_times)
        data << latency << "\n";
    data.close();
    bool saved = write_access_clock_timestamps(
        "RFM_access_timestamps.csv", host_timestamps, valid_timestamps, primary, secondary,
        time_elements);
    if (!data || !saved)
        fprintf(stderr, "Failed to save latency data or access clock timestamps\n");
    gpuErrchk(cudaFree(timestamps));
    gpuErrchk(cudaFree(primary_done));
    gpuErrchk(cudaFree(times));
    gpuErrchk(cudaFree(dummy));
    gpuErrchk(cudaFree(pages_2MB));
    return data && saved ? 0 : 1;
}
#endif
