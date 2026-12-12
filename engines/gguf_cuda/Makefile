NVCC      ?= nvcc
CUDA_ARCH ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90
BUILD_DIR := build
BIN       := $(BUILD_DIR)/bare-shim-gguf

.PHONY: all install clean

all: $(BIN)

$(BIN): gguf_cuda.cu
	@mkdir -p $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 $(CUDA_ARCH) gguf_cuda.cu -o $(BIN)

install: $(BIN)
	@mkdir -p $(HOME)/.local/libexec/runbare
	cp $(BIN) $(HOME)/.local/libexec/runbare/bare-shim-gguf
	strip $(HOME)/.local/libexec/runbare/bare-shim-gguf
	@echo "Installed bare-shim-gguf to $(HOME)/.local/libexec/runbare/bare-shim-gguf"

clean:
	rm -rf $(BUILD_DIR)
