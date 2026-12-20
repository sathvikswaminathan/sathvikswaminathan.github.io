# Build rules for the GEMM ladder. Used both locally (if you have a GPU) and
# on the Colab runtime, where colab.sh just calls `make` after syncing sources.
#
#   make                     build ./gemm -- harness.cu + every kernels/*.cu
#   make solo                build bin/<kernel> for every kernel, one each
#   make bin/02_regtile      build just that one kernel into its own binary
#   make naive               build the standalone single-file kernel
#   make list                build ./gemm and print the ladder
#   make gemm.sass           disassemble the linked binary (all kernels)
#   make kernels/02_regtile.sass     disassemble one kernel
#   make ARCH=sm_90          target a different GPU (T4 is sm_75)
#
# Adding a kernel means dropping a file into kernels/. The wildcard below
# picks it up and REGISTER_KERNEL inside it puts it in the ladder; nothing
# here or in harness.cu needs editing.

ARCH    ?= sm_75
NVCC    ?= nvcc
# -Xptxas -v prints registers/thread and SMEM/block, the two budgets the post
# reasons about. -lineinfo is what lets ncu attribute stalls to source lines.
CFLAGS  ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xptxas -v -Xcompiler -pthread
# -Xptxas is a compile-only option; nvcc warns about it on a pure link line.
LNFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -pthread
# -ldl/-lpthread for the NVML clock sampler in harness.cu: NVML itself is
# dlopen'd (libnvidia-ml ships with the driver, not the toolkit), and the
# sampler polls it from a side thread while each row's timed loop runs.
LDFLAGS ?= -lcublas -ldl -lpthread

KERNEL_SRC := $(sort $(wildcard kernels/*.cu))
KERNEL_OBJ := $(KERNEL_SRC:.cu=.o)
SOLO_BIN   := $(patsubst kernels/%.cu,bin/%,$(KERNEL_SRC))

.PHONY: all solo list clean
.PRECIOUS: %.cubin

all: gemm

# The whole ladder in one process, so `./gemm all` can print the comparison
# table against a single cuBLAS reference run.
gemm: harness.o $(KERNEL_OBJ)
	$(NVCC) $(LNFLAGS) $^ -o $@ $(LDFLAGS)

%.o: %.cu harness.cuh
	$(NVCC) $(CFLAGS) -c $< -o $@

# One kernel plus the harness. The registry then holds exactly one entry, so
# `./bin/02_regtile` runs it and `./bin/02_regtile prof 2048` profiles it with
# no kernel name needed. Also the fast way to iterate: recompiling one kernel
# beats recompiling the ladder.
bin/%: kernels/%.cu harness.cu harness.cuh | bin
	$(NVCC) $(CFLAGS) kernels/$*.cu harness.cu -o $@ $(LDFLAGS)

bin:
	mkdir -p bin

solo: $(SOLO_BIN)

# The single-file version from the top of the post: its own main(), no harness.
naive: standalone/naive_inner_product.cu
	$(NVCC) $(CFLAGS) $< -o $@

# ---------------------------------------------------------------------------
# SASS, the input to the register-bank-conflict and CuAssembler sections.
# ---------------------------------------------------------------------------
gemm.sass: gemm
	cuobjdump -sass $< > $@

%.cubin: %.cu harness.cuh
	$(NVCC) $(CFLAGS) -cubin -o $@ $<

naive.cubin: standalone/naive_inner_product.cu
	$(NVCC) $(CFLAGS) -cubin -o $@ $<

%.sass: %.cubin
	cuobjdump -sass $< > $@

%.cfg.sass: %.cubin
	nvdisasm -c $< > $@

list: gemm
	./gemm list

clean:
	rm -f gemm naive *.o kernels/*.o *.cubin kernels/*.cubin \
	      *.sass kernels/*.sass *.ncu-rep *.nsys-rep *.csv *.err *.sqlite
	rm -rf bin
