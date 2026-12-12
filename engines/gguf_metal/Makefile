BUILD_DIR := build
BIN       := $(BUILD_DIR)/bare-shim-gguf
GEN_SWIFT := $(BUILD_DIR)/kernels_source.swift

.PHONY: all install clean

all: $(BIN)

$(GEN_SWIFT): kernels.metal
	@mkdir -p $(BUILD_DIR)
	@python3 -c 'import pathlib; src = pathlib.Path("kernels.metal").read_text(); pathlib.Path("$(GEN_SWIFT)").write_text("let KERNELS_METAL_SOURCE = #\"\"\"\n" + src + "\n\"\"\"#\n")'

$(BIN): gguf_metal.swift $(GEN_SWIFT)
	@mkdir -p $(BUILD_DIR)
	swiftc -O gguf_metal.swift $(GEN_SWIFT) -o $(BIN)

install: $(BIN)
	@mkdir -p $(HOME)/.local/libexec/runbare
	cp $(BIN) $(HOME)/.local/libexec/runbare/bare-shim-gguf
	strip -x $(HOME)/.local/libexec/runbare/bare-shim-gguf
	@echo "Installed bare-shim-gguf to $(HOME)/.local/libexec/runbare/bare-shim-gguf"

clean:
	rm -rf $(BUILD_DIR)
