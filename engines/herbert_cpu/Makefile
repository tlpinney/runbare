OEI_DIR ?= $(HOME)/.local/lib/oei

.PHONY: build install clean

build:
	cargo build --release -p oei-herbert

install: build
	mkdir -p $(OEI_DIR)
	cp ../../target/release/oei-herbert $(OEI_DIR)/oei-herbert

clean:
	cargo clean
