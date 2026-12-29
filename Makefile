# C++20 engine, C11 Fathom. Command-line CC/CXX and BUILD_DIR support cross
# compilers and side-by-side experiments without reusing incompatible objects.
CXX := g++
CC := gcc
ARCH ?= portable
BUILD_DIR ?= build
TRIPLE := $(shell $(CXX) -dumpmachine)
ZIG := $(filter zig zig.exe,$(notdir $(subst \,/,$(CXX))))
ifneq ($(ZIG),)
    # The static Zig runtime doesn't supply Clang's __cpu_model symbol.
    DISPATCH_FLAGS := -DNEKOCHESS_CPUID_DISPATCH
endif

ifeq ($(OS),Windows_NT)
    SHELL := cmd.exe
    mkdir_p = if not exist "$(subst /,\,$1)" mkdir "$(subst /,\,$1)"
    copy_exe = copy /Y "$(subst /,\,$1)" "$(subst /,\,$2)" >nul
else
    mkdir_p = mkdir -p "$1"
    # Publish a new inode. Overwriting a mapped executable in place can
    # invalidate its signature on macOS or fail with ETXTBSY on Linux.
    copy_exe = cp "$1" "$2.tmp.$$$$" && mv -f "$2.tmp.$$$$" "$2"
endif
ifneq (,$(or $(findstring mingw,$(TRIPLE)),$(findstring windows,$(TRIPLE))))
    EXE := .exe
    ifeq ($(ZIG),)
        RUNTIME_LIBS := -static -static-libgcc -static-libstdc++
    endif
endif

ifeq ($(ARCH),native)
    ifneq (,$(filter aarch64% arm64%,$(TRIPLE)))
        ARCH_FLAGS := -mcpu=native
    else
        ARCH_FLAGS := -march=native -DNEKOCHESS_ENABLE_PEXT
    endif
else ifeq ($(ARCH),portable)
    # Zig interprets hyphens in -march as feature removals. Its baseline
    # CPU corresponds to SSE2 on x86-64 and ARMv8-A with NEON on AArch64.
    ifneq ($(ZIG),)
        ARCH_FLAGS := -mcpu=baseline
    else ifneq (,$(filter x86_64% amd64%,$(TRIPLE)))
        ARCH_FLAGS := -march=x86-64
    else ifneq (,$(filter aarch64% arm64%,$(TRIPLE)))
        ARCH_FLAGS := -march=armv8-a
    endif
    FATHOM_FLAGS := -DTB_NO_HW_POP_COUNT
else
    $(error ARCH must be portable or native)
endif

RELEASE_DIR := $(BUILD_DIR)/release/$(ARCH)
DEBUG_DIR := $(BUILD_DIR)/debug/$(ARCH)
TARGET := $(BUILD_DIR)/nekochess$(EXE)
DEBUG_TARGET := $(BUILD_DIR)/nekochess_debug$(EXE)
OBJS := $(patsubst src/%.cpp,%.o,$(wildcard src/*.cpp)) tbprobe.o
RELEASE_OBJS := $(addprefix $(RELEASE_DIR)/,$(OBJS))
DEBUG_OBJS := $(addprefix $(DEBUG_DIR)/,$(OBJS))

COMMON := $(ARCH_FLAGS) -Isrc/fathom -pthread -MMD -MP $(CPPFLAGS)
CXX_COMMON := -std=c++20 -Wall -Wextra -Wshadow $(COMMON) $(DISPATCH_FLAGS) $(CXXFLAGS)
C_COMMON := -std=c11 $(COMMON) $(FATHOM_FLAGS) $(CFLAGS)
RELEASE_FLAGS ?= -O3 -flto -DNDEBUG
DEBUG_FLAGS ?= -O1 -g -DDEBUG
LINK := $(ARCH_FLAGS) -pthread $(LDFLAGS) $(RUNTIME_LIBS)

.PHONY: all debug clean
all: $(RELEASE_DIR)/nekochess$(EXE)
	@$(call copy_exe,$<,$(TARGET))

debug: $(DEBUG_DIR)/nekochess$(EXE)
	@$(call copy_exe,$<,$(DEBUG_TARGET))

$(RELEASE_DIR)/nekochess$(EXE): $(RELEASE_OBJS)
	$(CXX) $^ -o $@ $(RELEASE_FLAGS) $(LINK)

$(DEBUG_DIR)/nekochess$(EXE): $(DEBUG_OBJS)
	$(CXX) $^ -o $@ $(DEBUG_FLAGS) $(LINK)

$(RELEASE_DIR) $(DEBUG_DIR):
	@$(call mkdir_p,$@)

$(RELEASE_DIR)/%.o: src/%.cpp Makefile | $(RELEASE_DIR)
	$(CXX) $(CXX_COMMON) $(RELEASE_FLAGS) -c $< -o $@

$(DEBUG_DIR)/%.o: src/%.cpp Makefile | $(DEBUG_DIR)
	$(CXX) $(CXX_COMMON) $(DEBUG_FLAGS) -c $< -o $@

$(RELEASE_DIR)/tbprobe.o: src/fathom/tbprobe.c Makefile | $(RELEASE_DIR)
	$(CC) $(C_COMMON) $(RELEASE_FLAGS) -c $< -o $@

$(DEBUG_DIR)/tbprobe.o: src/fathom/tbprobe.c Makefile | $(DEBUG_DIR)
	$(CC) $(C_COMMON) $(DEBUG_FLAGS) -c $< -o $@

clean:
ifeq ($(OS),Windows_NT)
	@if exist build rmdir /s /q build
else
	@rm -rf build
endif

-include $(RELEASE_OBJS:.o=.d) $(DEBUG_OBJS:.o=.d)

# Optional test-only position generator and referee. It shares the engine's
# board and rules and never links into the UCI binary.
.PHONY: positions
positions: $(RELEASE_DIR)/positions$(EXE)
	@$(call copy_exe,$<,$(BUILD_DIR)/positions$(EXE))

$(RELEASE_DIR)/positions$(EXE): $(filter-out $(RELEASE_DIR)/main.o,$(RELEASE_OBJS)) tests/review/positions.cpp
	$(CXX) -std=c++20 -Isrc $(CPPFLAGS) $(CXXFLAGS) $^ -o $@ $(RELEASE_FLAGS) $(LINK)

.PHONY: oracle
oracle: positions $(RELEASE_DIR)/mailbox$(EXE)
	@$(call copy_exe,$(RELEASE_DIR)/mailbox$(EXE),$(BUILD_DIR)/mailbox$(EXE))

$(RELEASE_DIR)/mailbox$(EXE): tests/review/mailbox.cpp Makefile | $(RELEASE_DIR)
	$(CXX) -std=c++20 -Wall -Wextra $(CXXFLAGS) $< -o $@ $(RELEASE_FLAGS) $(LINK)

# Observe completed worker snapshots in a separate test executable.
.PHONY: smp
smp: $(RELEASE_DIR)/smp$(EXE)
	@$(call copy_exe,$<,$(BUILD_DIR)/smp$(EXE))

$(RELEASE_DIR)/smp$(EXE): $(filter-out $(RELEASE_DIR)/main.o,$(RELEASE_OBJS)) tests/review/smp.cpp
	$(CXX) -std=c++20 -Wall -Wextra -fno-access-control -Isrc $(CPPFLAGS) $(CXXFLAGS) $^ -o $@ $(RELEASE_FLAGS) $(LINK)
