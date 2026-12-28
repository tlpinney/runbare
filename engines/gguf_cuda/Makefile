NVCC      ?= nvcc
CUDA_ARCH ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90
BUILD_DIR := build
BIN       := $(BUILD_DIR)/bare-shim-gguf

.PHONY: all install test clean

all: $(BIN)

$(BIN): gguf_cuda.cu chat_request.h
	@mkdir -p $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 $(CUDA_ARCH) gguf_cuda.cu -o $(BIN)

# The .deb's server runs as its own user and can't read your home folder, so the engine goes in a
# system folder when that package is installed.
ifneq ($(wildcard /usr/bin/bared),)
INSTALL_DIR ?= /usr/lib/runbare/shims
SUDO        ?= $(shell [ "$$(id -u)" = 0 ] || echo sudo)
else
INSTALL_DIR ?= $(HOME)/.local/libexec/runbare
endif

install: $(BIN)
	$(SUDO) mkdir -p $(INSTALL_DIR)
	$(SUDO) install -s -m 0755 $(BIN) $(INSTALL_DIR)/bare-shim-gguf
	@echo "Installed bare-shim-gguf to $(INSTALL_DIR)/bare-shim-gguf"

# Request parsing and text handling only. Needs a C++ compiler, not CUDA.
test:
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++17 -g -Wall -Wextra -Werror -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all chat_request_test.cpp -o $(BUILD_DIR)/chat_request_test
	$(BUILD_DIR)/chat_request_test

clean:
	rm -rf $(BUILD_DIR)
