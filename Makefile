SHELL := cmd.exe

CXX := g++
TARGET := build/nekochess.exe
DEBUG_TARGET := build/nekochess_debug.exe

# Universal 64-bit build by default (Magic Bitboards + runtime AVX2/SSE2/NEON/scalar NNUE).
# Pass ARCH=native for local CPU-tuned build with BMI2 PEXT.
ARCH ?= portable

SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp,build/release/%.o,$(SRCS))
DEBUG_OBJS := $(patsubst src/%.cpp,build/debug/%.o,$(SRCS))

ifeq ($(ARCH),native)
    ARCH_FLAGS := -march=native -DNEKOCHESS_ENABLE_PEXT
else
    # Baseline x86-64 SSE2 (runs on 100% of 64-bit x86 CPUs; NNUE dispatches AVX2 at runtime)
    ARCH_FLAGS := -march=x86-64
endif

COMMON_FLAGS := -std=c++20 $(ARCH_FLAGS) -pthread -Wall -Wextra -Wshadow -MMD -MP
RELEASE_FLAGS := $(COMMON_FLAGS) -O3 -flto -DNDEBUG
DEBUG_FLAGS := $(COMMON_FLAGS) -O1 -g -DDEBUG
LDFLAGS_RELEASE := -O3 $(ARCH_FLAGS) -flto -pthread -static-libgcc -static-libstdc++
LDFLAGS_DEBUG := -O1 -g $(ARCH_FLAGS) -pthread -static-libgcc -static-libstdc++

.PHONY: all debug clean

all: $(TARGET)

debug: $(DEBUG_TARGET)

$(TARGET): $(OBJS)
	@if not exist build mkdir build
	$(CXX) $(OBJS) -o $@ $(LDFLAGS_RELEASE)

$(DEBUG_TARGET): $(DEBUG_OBJS)
	@if not exist build mkdir build
	$(CXX) $(DEBUG_OBJS) -o $@ $(LDFLAGS_DEBUG)

build/release/%.o: src/%.cpp
	@if not exist build\release mkdir build\release
	$(CXX) $(RELEASE_FLAGS) -c $< -o $@

build/debug/%.o: src/%.cpp
	@if not exist build\debug mkdir build\debug
	$(CXX) $(DEBUG_FLAGS) -c $< -o $@

clean:
	@if exist build rmdir /s /q build

-include $(OBJS:.o=.d) $(DEBUG_OBJS:.o=.d)
