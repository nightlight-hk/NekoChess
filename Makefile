SHELL := cmd.exe

CXX := g++
CC := gcc
TARGET := build/nekochess.exe
DEBUG_TARGET := build/nekochess_debug.exe

# Universal 64-bit build by default (Magic Bitboards + runtime AVX2/SSE2/NEON/scalar NNUE).
# Pass ARCH=native for local CPU-tuned build with BMI2 PEXT.
ARCH ?= portable

SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp,build/release/%.o,$(SRCS))
DEBUG_OBJS := $(patsubst src/%.cpp,build/debug/%.o,$(SRCS))

FATHOM_SRC := src/fathom/tbprobe.c
FATHOM_OBJ := $(if $(wildcard $(FATHOM_SRC)),build/release/tbprobe.o,)
FATHOM_DEBUG_OBJ := $(if $(wildcard $(FATHOM_SRC)),build/debug/tbprobe.o,)

ifeq ($(ARCH),native)
    ARCH_FLAGS := -march=native -DNEKOCHESS_ENABLE_PEXT
    FATHOM_ARCH_FLAGS := -march=native
else
    # Baseline x86-64 SSE2 (runs on 100% of 64-bit x86 CPUs; NNUE dispatches AVX2 at runtime)
    ARCH_FLAGS := -march=x86-64
    FATHOM_ARCH_FLAGS := -march=x86-64 -DTB_NO_HW_POP_COUNT
endif

COMMON_FLAGS := -std=c++20 $(ARCH_FLAGS) -Isrc/fathom -pthread -Wall -Wextra -Wshadow -MMD -MP
RELEASE_FLAGS := $(COMMON_FLAGS) -O3 -flto -DNDEBUG
DEBUG_FLAGS := $(COMMON_FLAGS) -O1 -g -DDEBUG

C_RELEASE_FLAGS := -std=c11 $(FATHOM_ARCH_FLAGS) -pthread -O3 -flto -DNDEBUG -Wno-unused-parameter -Wno-sign-compare -Wno-shadow -MMD -MP
C_DEBUG_FLAGS := -std=c11 $(FATHOM_ARCH_FLAGS) -pthread -O1 -g -DDEBUG -Wno-unused-parameter -Wno-sign-compare -Wno-shadow -MMD -MP

LDFLAGS_RELEASE := -O3 $(ARCH_FLAGS) -flto -pthread -static-libgcc -static-libstdc++
LDFLAGS_DEBUG := -O1 -g $(ARCH_FLAGS) -pthread -static-libgcc -static-libstdc++

.PHONY: all debug clean

all: $(TARGET)

debug: $(DEBUG_TARGET)

$(TARGET): $(OBJS) $(FATHOM_OBJ)
	@if not exist build mkdir build
	$(CXX) $(OBJS) $(FATHOM_OBJ) -o $@ $(LDFLAGS_RELEASE)

$(DEBUG_TARGET): $(DEBUG_OBJS) $(FATHOM_DEBUG_OBJ)
	@if not exist build mkdir build
	$(CXX) $(DEBUG_OBJS) $(FATHOM_DEBUG_OBJ) -o $@ $(LDFLAGS_DEBUG)

build/release/%.o: src/%.cpp
	@if not exist build\release mkdir build\release
	$(CXX) $(RELEASE_FLAGS) -c $< -o $@

build/debug/%.o: src/%.cpp
	@if not exist build\debug mkdir build\debug
	$(CXX) $(DEBUG_FLAGS) -c $< -o $@

build/release/tbprobe.o: src/fathom/tbprobe.c
	@if not exist build\release mkdir build\release
	$(CC) $(C_RELEASE_FLAGS) -Isrc/fathom -c $< -o $@

build/debug/tbprobe.o: src/fathom/tbprobe.c
	@if not exist build\debug mkdir build\debug
	$(CC) $(C_DEBUG_FLAGS) -Isrc/fathom -c $< -o $@

clean:
	@if exist build rmdir /s /q build

-include $(OBJS:.o=.d) $(DEBUG_OBJS:.o=.d) $(FATHOM_OBJ:.o=.d) $(FATHOM_DEBUG_OBJ:.o=.d)
