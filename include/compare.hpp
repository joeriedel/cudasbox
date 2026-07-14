#pragma once

#include <cmath>
#include <cstddef>

// Elementwise comparison of a custom-kernel result against a ground-truth
// result. Returns true if every element is within (atol + rtol * |expected|)
// of the expected value; always fills in the max observed errors so callers
// can report them even on failure.
inline bool compare_arrays(const float* actual, const float* expected, size_t n,
                            double atol, double rtol,
                            double& max_abs_err, double& max_rel_err) {
    max_abs_err = 0.0;
    max_rel_err = 0.0;
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        double a = actual[i];
        double e = expected[i];
        double abs_err = std::fabs(a - e);
        double rel_err = abs_err / (std::fabs(e) + 1e-12);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        if (abs_err > atol + rtol * std::fabs(e)) ok = false;
    }
    return ok;
}
