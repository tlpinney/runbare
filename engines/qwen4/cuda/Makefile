CUDA_HOME ?= /usr/local/cuda
CXX       ?= g++
BIN       := runbare-qwen4-cuda
KERNEL_LIBDIR ?= .

.PHONY: all clean

all: $(BIN)

$(BIN): qwen4_host.cpp qwen4_ipc.h qwen4_tokenizer.h runbare_qwen4_kernels.h
	$(CXX) -O3 -std=c++17 -I$(CUDA_HOME)/include qwen4_host.cpp \
		-L$(CUDA_HOME)/lib64 -L$(KERNEL_LIBDIR) -Wl,-rpath,'$$ORIGIN' \
		-lrunbare_qwen4_cuda -lcudart -lpthread -o $(BIN)

clean:
	rm -f $(BIN)
