# Build the RFM leakage / activation experiments.
#
# Usage:
#   make                 # build everything
#   make RFM_activation  # build a single target
#   make NVCC=/usr/local/cuda/bin/nvcc
#   make -B NVCC=/usr/local/cuda/bin/nvcc HOST_CXX=/usr/bin/g++-13
#
# Flags intentionally match notsorefreshing_artifact/Makefile: the timing
# experiments only reproduce the RFM latency spikes with this exact build
# (-O0 -g -Xptxas -dlcm=cg); an -O3 build showed no spikes.
NVCC ?= nvcc
HOST_CXX ?=
ARCH ?= sm_89
NVCCFLAGS ?= -w -std=c++14 -g -arch=$(ARCH) -Xptxas -dlcm=cg -O0
HOST_COMPILER_FLAG = $(if $(strip $(HOST_CXX)),-ccbin "$(HOST_CXX)")

TARGETS := RFM_leakage RFM_leakage_timing RFM_leakage_sweep RFM_activation

.PHONY: all clean
all: $(TARGETS)

RFM_leakage: RFM_leakage.cu
	$(NVCC) $(HOST_COMPILER_FLAG) $(NVCCFLAGS) $< -o $@

RFM_leakage_timing: RFM_leakage_timing.cu RFM_leakage.cu
	$(NVCC) $(HOST_COMPILER_FLAG) $(NVCCFLAGS) $< -o $@

RFM_leakage_sweep: RFM_leakage_sweep.cu RFM_leakage_timing.cu RFM_leakage.cu
	$(NVCC) $(HOST_COMPILER_FLAG) $(NVCCFLAGS) $< -o $@

# Cooperative launch (grid.sync) requires relocatable device code.
RFM_activation: RFM_activation.cu RFM_leakage.cu
	$(NVCC) $(HOST_COMPILER_FLAG) $(NVCCFLAGS) -rdc=true $< -o $@

clean:
	rm -f $(TARGETS)
