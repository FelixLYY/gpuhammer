cmake_minimum_required(VERSION 3.26 FATAL_ERROR)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# CUDA compute capability 8.9
set(CMAKE_CUDA_ARCHITECTURES 89)

project(GPURowhammer LANGUAGES CXX CUDA)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --generate-line-info -O3 -Xcicc -O0 -Xptxas -O3")

set(RMM_INSTALL_DIR "${CMAKE_CURRENT_LIST_DIR}/rmm_lib")
find_package(nvtx3 REQUIRED PATHS "${RMM_INSTALL_DIR}/lib/cmake/nvtx3" NO_DEFAULT_PATH)
find_package(RMM REQUIRED PATHS "${RMM_INSTALL_DIR}/lib/cmake/rmm" NO_DEFAULT_PATH)
include_directories("${RMM_INSTALL_DIR}/include")
link_directories("${RMM_INSTALL_DIR}/lib")

include_directories(include)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_library(alloc SHARED ./exploit/allocator.cu)
target_link_libraries(alloc PRIVATE rmm::rmm)

# Hammer
add_library(hammer_lib ./include/rh_kernels.cu ./include/rh_utils.cu ./include/rh_impls.cu)
target_link_libraries(hammer_lib PUBLIC Threads::Threads)

# Reverse Engineering
add_library(re_lib ./re_gddr/drama_conflict_prober.cu)
target_link_libraries(re_lib PUBLIC hammer_lib)

# Get Conflict Set
add_executable(conf_set ./re_gddr/conf_set_main.cu)
target_link_libraries(conf_set PUBLIC re_lib)

# Get Row Set
add_executable(row_set ./re_gddr/row_set_main.cu)
target_link_libraries(row_set PUBLIC re_lib)

# Get Bank Set
add_executable(bank_set ./re_gddr/bank_set_main.cu)
target_link_libraries(bank_set PUBLIC re_lib)

add_executable(same_allocation_map ./re_gddr/same_allocation_map.cu)
target_link_libraries(same_allocation_map PUBLIC re_lib)

# Get Timing values
add_executable(gen_time ./re_gddr/gen_time_main.cu)
target_link_libraries(gen_time PUBLIC re_lib)

# Get Timing values
add_executable(gen_time_same ./re_gddr/gen_time_same_main.cu)
target_link_libraries(gen_time_same PUBLIC re_lib)

# Measure tREFI / RFM-like refresh timing on a single address
add_executable(refresh_probe ./re_gddr/refresh_probe_main.cu)
target_link_libraries(refresh_probe PUBLIC re_lib)

# Measure the effective hammering window (W_eff/N_eff) before the first
# candidate REF/RFM-related latency interference, across activation-pressure
# levels (burst_size argument; 0 = control/baseline mode)
add_executable(interference_probe ./re_gddr/interference_probe_main.cu)
target_link_libraries(interference_probe PUBLIC re_lib)

# Two-stage per-sub-bank RFM reverse engineering: stage 1 partitions one
# bank's row-set into its sub-banks via pairwise RFM-trigger timing, stage 2
# concentrates hammering on one sub-bank and traces RFM onset vs activations.
add_executable(subbank_probe ./re_gddr/subbank_probe_main.cu)
target_link_libraries(subbank_probe PUBLIC re_lib)

add_executable(row_interference_trace ./re_gddr/row_interference_trace.cu)

# Multi-warp variant: concurrent aggressor warps plus a dedicated probe warp
add_executable(interference_probe_mw ./re_gddr/interference_probe_mw_main.cu)
target_link_libraries(interference_probe_mw PUBLIC re_lib)

# Two-bank control: bank mapper + multi-warp probe in one allocation
add_executable(interference_bank_control ./re_gddr/interference_bank_control_main.cu)
target_link_libraries(interference_bank_control PUBLIC re_lib)

add_executable(load_modifiers ./re_gddr/load_modifiers_main.cu)
target_link_libraries(load_modifiers PUBLIC re_lib)

## Simple hammer
add_executable(simple_hammer ./hammer/simple_hammer.cu )
target_link_libraries(simple_hammer PRIVATE hammer_lib)
target_link_libraries(simple_hammer PRIVATE Threads::Threads)

add_executable(sync_delay ./hammer/synchronization.cu)
target_link_libraries(sync_delay PUBLIC hammer_lib)
target_link_libraries(sync_delay PRIVATE Threads::Threads)

add_executable(sync_delay_precise ./hammer/synchronization_precise.cu)
target_link_libraries(sync_delay_precise PUBLIC hammer_lib)
target_link_libraries(sync_delay_precise PRIVATE Threads::Threads)

add_executable(mt_sync_delay ./hammer/synchronization_multi_thread.cu)
target_link_libraries(mt_sync_delay PUBLIC hammer_lib)
target_link_libraries(mt_sync_delay PRIVATE Threads::Threads)

add_executable(st_sync_delay ./hammer/synchronization_single_thread.cu)
target_link_libraries(st_sync_delay PUBLIC hammer_lib)
target_link_libraries(st_sync_delay PRIVATE Threads::Threads)

add_executable(gpu_hammer ./hammer/gpu_hammer.cu)
target_link_libraries(gpu_hammer PUBLIC hammer_lib)
target_link_libraries(gpu_hammer PRIVATE Threads::Threads)

add_executable(trr_sampler ./hammer/trr_sampler_size.cu)
target_link_libraries(trr_sampler PUBLIC hammer_lib)
target_link_libraries(trr_sampler PRIVATE Threads::Threads)

add_executable(trh ./hammer/trh.cu)
target_link_libraries(trh PUBLIC hammer_lib)
target_link_libraries(trh PRIVATE Threads::Threads)

add_executable(hammer_manual_agg_left ./exploit/hammer_manual_agg_left.cu)
target_link_libraries(hammer_manual_agg_left PUBLIC hammer_lib)
target_link_libraries(hammer_manual_agg_left PRIVATE Threads::Threads CUDA::cuda_driver)
target_link_libraries(hammer_manual_agg_left PRIVATE rmm::rmm)
target_link_libraries(hammer_manual_agg_left PRIVATE alloc)

add_executable(hammer_manual_agg_right ./exploit/hammer_manual_agg_right.cu)
target_link_libraries(hammer_manual_agg_right PUBLIC hammer_lib)
target_link_libraries(hammer_manual_agg_right PRIVATE Threads::Threads CUDA::cuda_driver)
target_link_libraries(hammer_manual_agg_right PRIVATE rmm::rmm)
target_link_libraries(hammer_manual_agg_right PRIVATE alloc)

add_executable(hammer_mem_manage ./exploit/hammer_mem_manage.cu)
target_link_libraries(hammer_mem_manage PUBLIC hammer_lib)
target_link_libraries(hammer_mem_manage PRIVATE Threads::Threads CUDA::cuda_driver)
target_link_libraries(hammer_mem_manage PRIVATE rmm::rmm)
target_link_libraries(hammer_mem_manage PRIVATE alloc)
