# Build configuration for the memory-efficient fastText binaries.

CXX ?= c++
CPPFLAGS ?= -I. -I$(CURDIR)/mylib/include
CXXFLAGS ?= -pthread -std=c++11 -fPIC
LDFLAGS ?= -pthread
LDLIBS ?= -L$(CURDIR)/mylib/lib -ltrie -lpub

PROGRAMS := fasttext index cut_ngram print_ngrams
LIBNAME := libfasttext.a
SOURCES := args dictionary productquantizer matrix qmatrix vector model utils fasttext ftindex
OBJECTS := $(SOURCES:%=%.o)

.PHONY: all opt debug clean

all: $(PROGRAMS) $(LIBNAME)

opt: CXXFLAGS += -O2 -funroll-loops
opt: all

debug: CXXFLAGS += -g -O0 -fno-inline
debug: fasttext

%.o: src/%.cc src/%.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

fasttext: $(OBJECTS) src/main.cc
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $(OBJECTS) src/main.cc $(LDLIBS) -o $@

index: $(OBJECTS) src/index.cc
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $(OBJECTS) src/index.cc $(LDLIBS) -o $@

cut_ngram: $(OBJECTS) src/cut_ngram.cc
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $(OBJECTS) src/cut_ngram.cc $(LDLIBS) -o $@

print_ngrams: $(OBJECTS) src/print_ngrams.cc
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $(OBJECTS) src/print_ngrams.cc $(LDLIBS) -o $@

$(LIBNAME): $(OBJECTS)
	ar rcs $@ $(OBJECTS)

clean:
	rm -f $(OBJECTS) $(PROGRAMS) $(LIBNAME)
