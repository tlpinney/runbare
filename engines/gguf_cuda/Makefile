NVCC      ?= nvcc
CUDA_ARCH ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90
BUILD_DIR := build
BIN       := $(BUILD_DIR)/bare-shim-gguf

.PHONY: all install test clean

all: $(BIN)

$(BIN): gguf_cuda.cu chat_request.h
	@mkdir -p $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 $(CUDA_ARCH) gguf_cuda.cu -o $(BIN)

install: $(BIN)
	@mkdir -p $(HOME)/.local/libexec/runbare
	cp $(BIN) $(HOME)/.local/libexec/runbare/bare-shim-gguf
	strip $(HOME)/.local/libexec/runbare/bare-shim-gguf
	@echo "Installed bare-shim-gguf to $(HOME)/.local/libexec/runbare/bare-shim-gguf"

# Request parsing and text handling only. Needs a C++ compiler, not CUDA.
test:
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++17 -g -Wall -Wextra -Werror -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all chat_request_test.cpp -o $(BUILD_DIR)/chat_request_test
	$(BUILD_DIR)/chat_request_test

clean:
	rm -rf $(BUILD_DIR)
