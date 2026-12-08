CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17
KERNEL_LIBDIR ?= .

runbare-lfm3-cuda: lfm3_host.cpp runbare_lfm3_kernels.h
	$(CXX) $(CXXFLAGS) lfm3_host.cpp -L$(KERNEL_LIBDIR) -Wl,-rpath,'$$ORIGIN' -lrunbare_lfm3_cuda -lpthread -o $@

clean:
	rm -f runbare-lfm3-cuda

.PHONY: clean
