NVCC ?= /usr/local/cuda/bin/nvcc
NVCCFLAGS ?= -std=c++17 -O2 -lineinfo

TARGET := row_softmax_reduction
SRC := row_softmax_reduction.cu

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: $(TARGET)
	./$(TARGET) 512 1024

clean:
	rm -f $(TARGET)
