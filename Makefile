CXX := clang++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Wpedantic -fobjc-arc
FRAMEWORKS := -framework Foundation -framework Metal -framework CoreGraphics -framework ImageIO
TARGET := build/reaction_diffusion

.PHONY: all clean demo batch benchmark

all: $(TARGET)

$(TARGET): src/main.mm shaders/gray_scott.metal
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) src/main.mm -o $(TARGET)

demo: $(TARGET)
	./run_demo.sh

batch: $(TARGET)
	./run_batch.sh

benchmark: $(TARGET)
	./run_benchmark.sh

clean:
	rm -rf build
