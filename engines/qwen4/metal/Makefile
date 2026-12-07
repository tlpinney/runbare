BIN := runbare-qwen4-metal

.PHONY: all clean

all: $(BIN)

$(BIN): qwen4_vm.swift qwen4_tokenizer.swift qwen4_ipc.swift qwen4_vision.swift
	swiftc -O qwen4_vm.swift qwen4_tokenizer.swift qwen4_ipc.swift qwen4_vision.swift -o $(BIN)

clean:
	rm -f $(BIN)
