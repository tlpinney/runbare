BUILD_DIR      := build
SHIM_BIN       := $(BUILD_DIR)/bare-shim-hvf
KERNEL_BIN     := $(BUILD_DIR)/qwen3.bin
AMX_PREFILL_OBJ := $(BUILD_DIR)/amx_prefill.o

.PHONY: all install clean

all: $(SHIM_BIN) $(KERNEL_BIN)

$(AMX_PREFILL_OBJ): amx_prefill.c amx_prefill.h
	@mkdir -p $(BUILD_DIR)
	clang -O3 -mcpu=apple-m3 -c amx_prefill.c -o $(AMX_PREFILL_OBJ)

$(SHIM_BIN): qwen3_turbo_vm.swift $(AMX_PREFILL_OBJ) amx_prefill.h entitlements.plist
	@mkdir -p $(BUILD_DIR)
	swiftc -O -import-objc-header amx_prefill.h qwen3_turbo_vm.swift $(AMX_PREFILL_OBJ) -o $(SHIM_BIN)
	codesign --sign - --entitlements entitlements.plist --force $(SHIM_BIN)

$(KERNEL_BIN): qwen3.s macho2bin.py
	@mkdir -p $(BUILD_DIR)
	clang -arch arm64 -mcpu=apple-m4 -c qwen3.s -o $(BUILD_DIR)/qwen3.o
	ld -arch arm64 -e _start -preload -segaddr __TEXT 0x40000000 $(BUILD_DIR)/qwen3.o -o $(BUILD_DIR)/qwen3.macho
	python3 macho2bin.py $(BUILD_DIR)/qwen3.macho $(KERNEL_BIN)

install: $(SHIM_BIN)
	@mkdir -p $(HOME)/.local/libexec/runbare
	cp $(SHIM_BIN) $(HOME)/.local/libexec/runbare/bare-shim-hvf
	strip -x $(HOME)/.local/libexec/runbare/bare-shim-hvf
	codesign --sign - --entitlements entitlements.plist --force $(HOME)/.local/libexec/runbare/bare-shim-hvf
	@echo "Installed bare-shim-hvf to $(HOME)/.local/libexec/runbare/bare-shim-hvf"

clean:
	rm -rf $(BUILD_DIR)
