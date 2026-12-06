UCRT_ROOT := $(shell cygpath -m /ucrt64 2>/dev/null || echo C:/msys64/ucrt64)
export PKG_CONFIG_PATH := $(UCRT_ROOT)/lib/pkgconfig

CXX      := g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Iinclude \
            -I$(UCRT_ROOT)/include -I$(UCRT_ROOT)/include/opencv5 \
            $(shell pkg-config --cflags opencv5 exiv2)

LDFLAGS  := -L$(UCRT_ROOT)/lib \
            $(shell pkg-config --libs opencv5 exiv2) -ljpeg -lm

SRCS     := src/MetadataAuditor.cpp \
            src/DctForensics.cpp \
            src/SpatialForensics.cpp \
            src/SourceClassifier.cpp \
            src/PrnuExtractor.cpp \
            src/FusionEngine.cpp \
            src/main.cpp

OBJS     := $(SRCS:.cpp=.o)
TARGET   := analisadorPericial.exe

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

src/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f src/*.o $(TARGET)

.PHONY: all clean