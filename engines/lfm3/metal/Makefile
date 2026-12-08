SWIFTC ?= swiftc
SWIFT_FLAGS ?= -O

runbare-lfm3-metal: lfm3_vm.swift lfm3_ipc.swift lfm3_spec.swift
	$(SWIFTC) $(SWIFT_FLAGS) lfm3_vm.swift lfm3_ipc.swift lfm3_spec.swift -o $@

clean:
	rm -f runbare-lfm3-metal

.PHONY: clean
