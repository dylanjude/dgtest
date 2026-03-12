#pragma once
#include <occa.hpp>
#include <string>
#include <map>
#include <vector>
#include <algorithm>
#include <cstdio>

class Timer {
  occa::device device_;
  occa::streamTag t0;
  double accumulated;
  int count;

public:
  Timer() : accumulated(0.0), count(0) {}

  void setDevice(occa::device &dev) { device_ = dev; }

  void tick() {
    device_.finish();
    t0 = device_.tagStream();
  }

  double tock() {
    device_.finish();
    occa::streamTag t1 = device_.tagStream();
    double elapsed = device_.timeBetween(t0, t1);
    accumulated += elapsed;
    count++;
    return elapsed;
  }

  double total() const { return accumulated; }
  int calls() const { return count; }
  void reset() { accumulated = 0.0; count = 0; }
};

class TimerSet {
  occa::device device_;
  std::map<std::string, Timer> timers;

public:
  void setDevice(occa::device &dev) { device_ = dev; }

  void tick(const std::string &name) {
    if (timers.find(name) == timers.end()) {
      timers[name].setDevice(device_);
    }
    timers[name].tick();
  }

  double tock(const std::string &name) {
    return timers[name].tock();
  }

  void summary() {
    std::printf("\n--- Timing Summary ---\n");
    std::printf("  %-20s %10s %8s %12s\n", "Kernel", "Total (s)", "Calls", "Avg (ms)");
    std::printf("  %-20s %10s %8s %12s\n", "------", "---------", "-----", "--------");

    double total = 0.0;
    for (auto &kv : timers)
      total += kv.second.total();

    for (auto &kv : timers) {
      double t = kv.second.total();
      int n = kv.second.calls();
      double avg_ms = (n > 0) ? 1000.0 * t / n : 0.0;
      std::printf("  %-20s %10.4f %8d %12.4f\n",
                  kv.first.c_str(), t, n, avg_ms);
    }
    std::printf("  %-20s %10.4f\n", "Total", total);
    std::printf("----------------------\n");
  }
};
