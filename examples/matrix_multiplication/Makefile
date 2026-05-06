NVCC ?= /usr/local/cuda/bin/nvcc
NVCCFLAGS ?= -std=c++17 -O2 -lineinfo

TARGET := matrix_mul_tiled
SRC := matrix_mul_tiled.cu

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: $(TARGET)
	./$(TARGET) 256 256 256

clean:
	rm -f $(TARGET)
