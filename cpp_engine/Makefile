CXX ?= g++
CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
	TARGET := libemotisense.dylib
	LDFLAGS := -dynamiclib
else
	TARGET := libemotisense.so
	LDFLAGS := -shared
endif

all: $(TARGET)

$(TARGET): emotion_engine.cpp emotion_engine.hpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ emotion_engine.cpp

clean:
	rm -f libemotisense.dylib libemotisense.so

.PHONY: all clean
