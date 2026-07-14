NVCC ?= nvcc
ARCH ?= native

TARGET     := cudasbox
SRC_DIR    := src
INC_DIR    := include
BUILD_DIR  := build

SRCS := $(wildcard $(SRC_DIR)/*.cu) $(wildcard $(SRC_DIR)/kernels/*.cu)
OBJS := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(SRCS))
DEPS := $(OBJS:.o=.d)

NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -I$(INC_DIR) --extended-lambda
LDFLAGS   := -lcublas

.PHONY: all clean run list

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $(OBJS) $(LDFLAGS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -MMD -MF $(@:.o=.d) -c $< -o $@

-include $(DEPS)

run: $(TARGET)
	./$(TARGET) -k $(KERNEL)

list: $(TARGET)
	./$(TARGET) -l

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
