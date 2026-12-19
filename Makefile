CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm

TARGET = heat
SOURCE = src/heat.c

.PHONY: all test sweep profile plots env clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) $(SOURCE) -o $(TARGET) $(LDLIBS)

test: $(TARGET)
	./scripts/test_task1a.sh
	./scripts/test_task1b.sh

sweep: $(TARGET)
	./scripts/sweep_task1.sh
profile: $(TARGET)
	./scripts/profile_task1.sh

plots:
	python3 scripts/plot_heatmaps.py
	python3 scripts/plot_task1.py

env:
	mkdir -p results
	lscpu > results/lscpu.txt
	lscpu -e > results/lscpu_e.txt
	nproc > results/nproc.txt
	gcc --version > results/gcc_version.txt
	uname -a > results/uname.txt
	taskset -pc $$$$ > results/cpu_affinity.txt 2>&1
	cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor > results/governor.txt 2>&1 || true

clean:
	rm -f $(TARGET)
