#include "kernel.hpp"
#include "cuda_utils.cuh"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

void print_available_kernels(FILE* out) {
    fprintf(out, "Available kernels:\n");
    for (const auto& n : KernelRegistry::instance().names()) {
        fprintf(out, "  %s\n", n.c_str());
    }
}

void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s -k <kernel_name> [-t0 | -t1]\n"
            "\n"
            "  -k, --kernel <name>   Kernel to run (required)\n"
            "  -t0                   Run only the ground-truth implementation, silently\n"
            "                        (prints one completion line with total runtime).\n"
            "                        Intended for use under a profiler (e.g. ncu).\n"
            "  -t1                   Run only the custom implementation, silently\n"
            "                        (prints one completion line with total runtime).\n"
            "                        Intended for use under a profiler (e.g. ncu).\n"
            "  -l, --list            List available kernels and exit.\n"
            "  -h, --help            Show this help and exit.\n"
            "\n"
            "With neither -t0 nor -t1, both implementations run, their outputs are\n"
            "verified against each other, and timing for both is reported.\n",
            prog);
    fprintf(stderr, "\n");
    print_available_kernels(stderr);
}

} // namespace

int main(int argc, char** argv) {
    std::string kernel_name;
    int t_mode = -1; // -1 = full comparison, 0 = ground-truth only, 1 = custom only

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-k" || arg == "--kernel") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg.c_str());
                print_usage(argv[0]);
                return 1;
            }
            kernel_name = argv[++i];
        } else if (arg == "-t0") {
            t_mode = 0;
        } else if (arg == "-t1") {
            t_mode = 1;
        } else if (arg == "-l" || arg == "--list") {
            print_available_kernels(stdout);
            return 0;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (kernel_name.empty()) {
        fprintf(stderr, "Error: -k <kernel_name> is required\n");
        print_usage(argv[0]);
        return 1;
    }

    auto kernel = KernelRegistry::instance().create(kernel_name);
    if (!kernel) {
        fprintf(stderr, "Error: unknown kernel '%s'\n\n", kernel_name.c_str());
        print_available_kernels(stderr);
        return 1;
    }

    CUDA_CHECK(cudaSetDevice(0));

    kernel->setup();

    int exit_code = 0;

    if (t_mode == 0) {
        double ms = kernel->run_ground_truth();
        printf("[%s] ground-truth complete: %.3f ms\n", kernel->name(), ms);
    } else if (t_mode == 1) {
        double ms = kernel->run_custom();
        printf("[%s] custom complete: %.3f ms\n", kernel->name(), ms);
    } else {
        printf("Kernel: %s\n", kernel->name());

        double gt_ms = kernel->run_ground_truth();
        double custom_ms = kernel->run_custom();

        double max_abs_err = 0.0, max_rel_err = 0.0;
        bool ok = kernel->verify(max_abs_err, max_rel_err);

        printf("  Ground truth : %10.3f ms\n", gt_ms);
        printf("  Custom       : %10.3f ms\n", custom_ms);
        if (custom_ms > 0.0) {
            printf("  Speedup (gt/custom): %.2fx\n", gt_ms / custom_ms);
        }
        printf("  Verification : %s (max abs err %.3e, max rel err %.3e)\n",
               ok ? "PASS" : "FAIL", max_abs_err, max_rel_err);

        exit_code = ok ? 0 : 1;
    }

    kernel->teardown();
    return exit_code;
}
