CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17
KERNEL_LIBDIR ?= .

runbare-lfm2-moe-cuda: lfm2_moe_host.cpp lfm2_tokenizer.h runbare_lfm2_moe_kernels.h
	$(CXX) $(CXXFLAGS) lfm2_moe_host.cpp -L$(KERNEL_LIBDIR) -Wl,-rpath,'$$ORIGIN' -lrunbare_lfm2_moe_cuda -lpthread -o $@

clean:
	rm -f runbare-lfm2-moe-cuda

.PHONY: clean
