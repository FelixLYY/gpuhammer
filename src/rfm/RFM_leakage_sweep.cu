// Share the original kernel without changing its timing instructions or loop counts.
#define RFM_LEAKAGE_KERNEL_ONLY
#include "RFM_leakage_timing.cu"
#include <cerrno>
#include <climits>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static bool parse_number(const char* text, int minimum, int maximum, int& value)
{
    char* end;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno || end == text || *end || parsed < minimum || parsed > maximum)
        return false;
    value = static_cast<int>(parsed);
    return true;
}

static bool parse_load_list(const char* text, std::vector<int>& loads)
{
    const char* cursor = text;
    while (*cursor) {
        char* end;
        errno = 0;
        long parsed = strtol(cursor, &end, 10);
        if (errno || end == cursor || parsed < 1 || parsed > INT_MAX)
            return false;
        loads.push_back(static_cast<int>(parsed));
        if (*end == '\0')
            break;
        if (*end != ',')
            return false;
        cursor = end + 1;
    }
    return !loads.empty();
}

int main(int argc, char** argv)
{
    int primary, first, last, repeats;
    std::vector<int> secondary_loads;
    int time_elements = TimeElements;
    int pause_ms = 0;
    bool interactive = false, log_timestamps = false, valid_options = true;
    for (int i = 7; i < argc; ++i) {
        std::string option(argv[i]);
        if (option == "--interactive" && !interactive)
            interactive = true;
        else if (option == "--log-timestamps" && !log_timestamps)
            log_timestamps = true;
        else if (option == "--time-elements" && i + 1 < argc &&
                 parse_number(argv[i + 1], 1, INT_MAX - SecondaryClockSamples, time_elements))
            ++i;
        else if (option == "--pause-ms" && i + 1 < argc &&
                 parse_number(argv[i + 1], 0, 600000, pause_ms))
            ++i;
        else
            valid_options = false;
    }
    if (argc < 7 ||
        !parse_number(argv[1], 0, 16383, primary) ||
        !parse_number(argv[2], 0, 16383, first) ||
        !parse_number(argv[3], 0, 16383, last) ||
        !parse_number(argv[4], 1, INT_MAX, repeats) ||
        !parse_load_list(argv[5], secondary_loads) || first > last ||
        !valid_options) {
        fprintf(stderr, "Usage: %s primary secondary_start secondary_end repeats "
                "secondary_loads_list existing_output_directory "
                "[--interactive] [--log-timestamps] [--time-elements N] [--pause-ms N]\n"
                "  secondary_loads_list: comma-separated load counts, e.g. 100,500,1000\n"
                "  --time-elements N: primary latency samples per run (default %d)\n"
                "  --pause-ms N: idle gap after each run (default 0)\n",
                argv[0], TimeElements);
        return 2;
    }
    const char* output_root = argv[6];
    uint32_t* dummy;
    uint32_t* times;
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&pages_2MB), PAGE_SIZE));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&dummy), sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&times), time_elements * sizeof(uint32_t)));
    // Initialize previously undefined load values, outside the measured region.
    gpuErrchk(cudaMemset(pages_2MB, 0, PAGE_SIZE));
    gpuErrchk(cudaDeviceSynchronize());
    uint32_t* reference = pages_2MB + primary * NUM_Elems_CacheBlock;
    std::vector<uint32_t> host_times(time_elements);
    AccessClockTimestamp* timestamps = nullptr;
    unsigned int* primary_done = nullptr;
    std::vector<AccessClockTimestamp> host_timestamps;
    if (log_timestamps) {
        host_timestamps.resize(time_elements + SecondaryClockSamples);
        gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&timestamps),
                             host_timestamps.size() * sizeof(AccessClockTimestamp)));
        gpuErrchk(cudaMalloc(reinterpret_cast<void**>(&primary_done), sizeof(unsigned int)));
    }
    int failures = 0;
    for (int secondary = first; secondary <= last; ++secondary) {
      for (int loads : secondary_loads) {
        int logged = loads < SecondaryClockSamples ? loads : SecondaryClockSamples;
        size_t valid_timestamps = static_cast<size_t>(time_elements) + logged;
        for (long long repeat = 1; repeat <= repeats; ++repeat) {
            char name[160];
            snprintf(name, sizeof(name),
                     "primary_%05d_secondary_%05d_loads_%05d_repeat_%02lld",
                     primary, secondary, loads, repeat);
            std::string directory = std::string(output_root) + "/" + name;
            if (mkdir(directory.c_str(), 0755) != 0) {
                perror(directory.c_str());
                return 2;
            }
            std::ofstream log(directory + "/stdout.txt");
            std::ofstream errors(directory + "/stderr.txt");
            if (!log || !errors) {
                fprintf(stderr, "Cannot create logs in %s\n", directory.c_str());
                return 2;
            }
            uint32_t* candidate = pages_2MB + secondary * NUM_Elems_CacheBlock;
            log << "primary_virtual_address=" << static_cast<void*>(reference)
                << "\nsecondary_virtual_address=" << static_cast<void*>(candidate)
                << "\ntimestamp_logging=" << (log_timestamps ? "enabled" : "disabled")
                << "\nprimary_loads=" << time_elements
                << "\nsecondary_loads=" << loads << "\n";
            cudaError_t status = cudaMemset(dummy, 0, sizeof(uint32_t));
            if (status == cudaSuccess && log_timestamps)
                status = cudaMemset(primary_done, 0, sizeof(unsigned int));
            if (status == cudaSuccess) {
                if (log_timestamps)
                    RFM_PrimaryTiming<<<2,1>>>(reference, candidate, dummy, times, timestamps,
                                              primary_done, loads, time_elements);
                else
                    RFM_Timing<<<2,1>>>(reference, candidate, dummy, times, loads, time_elements);
                status = cudaGetLastError();
                cudaError_t sync_status = cudaDeviceSynchronize();
                if (status == cudaSuccess)
                    status = sync_status;
            }
            if (status == cudaSuccess)
                status = cudaMemcpy(host_times.data(), times, time_elements * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost);
            if (status == cudaSuccess && log_timestamps)
                status = cudaMemcpy(host_timestamps.data(), timestamps,
                                    valid_timestamps * sizeof(AccessClockTimestamp),
                                    cudaMemcpyDeviceToHost);
            std::string error;
            int code = static_cast<int>(status);
            if (status != cudaSuccess) {
                error = std::string("CUDA error: ") + cudaGetErrorString(status);
            } else {
                std::ofstream data(directory + "/RFM_Leakage_data.txt");
                for (uint32_t latency : host_times)
                    data << latency << "\n";
                data.close();
                if (!data) {
                    code = -1;
                    error = "Failed to write latency data";
                } else if (log_timestamps && !write_access_clock_timestamps(
                               directory + "/RFM_access_timestamps.csv",
                               host_timestamps, valid_timestamps, reference, candidate,
                               time_elements)) {
                    code = -1;
                    error = "Failed to write access timestamps";
                }
            }
            if (code != 0) {
                ++failures;
                errors << error << "\n";
                fprintf(stderr, "%s: %s\n", name, error.c_str());
            }
            log.close();
            errors.close();
            std::cout << secondary << "\t" << loads << "\t" << repeat << "\t" << code << "\t"
                      << error << std::endl;
            if (interactive) {
                std::string acknowledgement;
                if (!std::getline(std::cin, acknowledgement) || acknowledgement != "next") {
                    fprintf(stderr, "Sweep stopped: missing runner acknowledgement\n");
                    return 2;
                }
            }
            if (pause_ms > 0)
                usleep(static_cast<useconds_t>(pause_ms) * 1000);
        }
      }
    }
    gpuErrchk(cudaFree(times));
    if (log_timestamps) {
        gpuErrchk(cudaFree(timestamps));
        gpuErrchk(cudaFree(primary_done));
    }
    gpuErrchk(cudaFree(dummy));
    gpuErrchk(cudaFree(pages_2MB));
    return failures ? 1 : 0;
}
