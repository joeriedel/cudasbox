#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Base interface every sandbox kernel implements. A kernel owns a pair of
// implementations of the same computation - a ground-truth version built on
// a vetted CUDA library (cuBLAS, Thrust, ...) and a hand-written custom
// version - plus the buffers needed to run and verify both.
class Kernel {
public:
    virtual ~Kernel() = default;

    virtual const char* name() const = 0;

    // Allocate buffers and generate input data. Not timed.
    virtual void setup() = 0;

    // Run the ground-truth implementation and return elapsed time in ms.
    virtual double run_ground_truth() = 0;

    // Run the custom implementation and return elapsed time in ms.
    virtual double run_custom() = 0;

    // Compare the two most recent results. Returns true if they match within
    // tolerance; always fills in the observed max errors.
    virtual bool verify(double& max_abs_err, double& max_rel_err) = 0;

    // Release buffers/handles allocated in setup().
    virtual void teardown() = 0;
};

using KernelFactory = std::function<std::unique_ptr<Kernel>()>;

// Global registry of kernels, populated at static-init time by
// REGISTER_KERNEL in each kernel's .cu file.
class KernelRegistry {
public:
    static KernelRegistry& instance() {
        static KernelRegistry reg;
        return reg;
    }

    void register_kernel(const std::string& name, KernelFactory factory) {
        factories_[name] = std::move(factory);
    }

    std::unique_ptr<Kernel> create(const std::string& name) const {
        auto it = factories_.find(name);
        if (it == factories_.end()) return nullptr;
        return it->second();
    }

    std::vector<std::string> names() const {
        std::vector<std::string> result;
        result.reserve(factories_.size());
        for (const auto& kv : factories_) result.push_back(kv.first);
        std::sort(result.begin(), result.end());
        return result;
    }

private:
    KernelRegistry() = default;
    std::unordered_map<std::string, KernelFactory> factories_;
};

struct KernelRegistrar {
    KernelRegistrar(const std::string& name, KernelFactory factory) {
        KernelRegistry::instance().register_kernel(name, std::move(factory));
    }
};

#define REGISTER_KERNEL(ClassName, kernel_name)                              \
    namespace {                                                              \
    static KernelRegistrar registrar_##ClassName(                            \
        kernel_name, [] { return std::make_unique<ClassName>(); });          \
    }
