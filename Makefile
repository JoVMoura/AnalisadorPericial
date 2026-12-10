CXX      := g++
OPENCV_PKG := $(shell pkg-config --exists opencv5 2>/dev/null && echo opencv5 || echo opencv4)

ifeq ($(OS),Windows_NT)
  UCRT_ROOT := $(shell cygpath -m /ucrt64 2>/dev/null || echo C:/msys64/ucrt64)
  export PKG_CONFIG_PATH := $(UCRT_ROOT)/lib/pkgconfig
  OPENCV_PKG := $(shell PKG_CONFIG_PATH="$(UCRT_ROOT)/lib/pkgconfig" pkg-config --exists opencv5 2>/dev/null && echo opencv5 || echo opencv4)
  EXTRA_INC := -I$(UCRT_ROOT)/include -I$(UCRT_ROOT)/include/$(OPENCV_PKG)
  EXTRA_LIB := -L$(UCRT_ROOT)/lib
  TARGET    := analisadorPericial.exe
else
  EXTRA_INC :=
  EXTRA_LIB :=
  TARGET    := analisadorPericial
endif

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Iinclude \
            $(EXTRA_INC) \
            $(shell pkg-config --cflags $(OPENCV_PKG) exiv2)

LDFLAGS  := $(EXTRA_LIB) \
            $(shell pkg-config --libs $(OPENCV_PKG) exiv2) -ljpeg -lm

SRCS     := src/MetadataAuditor.cpp \
            src/DctForensics.cpp \
            src/SpatialForensics.cpp \
            src/SourceClassifier.cpp \
            src/PrnuExtractor.cpp \
            src/FusionEngine.cpp \
            src/main.cpp

OBJS     := $(SRCS:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

src/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f src/*.o $(TARGET)

.PHONY: all clean