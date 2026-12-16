#include "metrics.h"
#include <matlib/tensor.h>
#include <stdio.h>

#define LARGE_N (1024 * 1024)
#define LARGE_N_WARM 30
#define LARGE_N_MEASURE 300

static void bench_copy_fn(void *ctx) {
  Tensor *out = matlib_tensor_copy((Tensor *)ctx);
  metrics_do_not_optimise(out->data);
  matlib_tensor_free(out);
}

static void bench_contiguous_fn(void *ctx) {
  Tensor *out = matlib_tensor_contiguous((Tensor *)ctx);
  metrics_do_not_optimise(out->data);
  matlib_tensor_free(out);
}

static size_t calc_iterations(size_t total_size, size_t large_n_iter) {
  if (LARGE_N <= total_size) {
    return large_n_iter;
  }
  // O(N) operations, where n = total_size
  size_t scale = LARGE_N / total_size;
  return scale * large_n_iter;
}

static double calc_copy_bytes(size_t total_size, size_t ndim) {
  return ((2.0 * sizeof(Tensor)) + (4.0 * (double)ndim * sizeof(size_t)) +
          (2.0 * (double)total_size * sizeof(float)));
}

static double calc_contiguous_bytes(size_t ndim) {
  return ((2.0 * sizeof(Tensor)) + (4.0 * (double)ndim * sizeof(size_t)));
}

static double calc_contiguous_non_contiguous_bytes(size_t total_size,
                                                   size_t ndim) {
  return ((2.0 * sizeof(Tensor)) + (4.0 * (double)ndim * sizeof(size_t)) +
          (2.0 * (double)total_size * sizeof(float)));
}

static void run_copy_benchmark(size_t ndim, const size_t *shape,
                               const char *name) {
  Tensor *t = matlib_tensor_rand(ndim, shape, -1.0f, 1.0f);

  size_t total_size = t->total_size;

  MetricsConfig cfg = {
      .name = name,
      .warmup_iters = calc_iterations(total_size, LARGE_N_WARM),
      .measure_iters = calc_iterations(total_size, LARGE_N_MEASURE),
      .flops = (double)0.0,
      .bytes = calc_copy_bytes(total_size, ndim),
  };

  MetricsResult res = metrics_run(&cfg, bench_copy_fn, t);
  metrics_print_result(&res);

  matlib_tensor_free(t);
}

static void run_copy_non_contiguous_benchmark(size_t ndim, const size_t *shape,
                                              const char *name) {
  Tensor *original = matlib_tensor_rand(ndim, shape, -1.0f, 1.0f);

  size_t axes[ndim];
  axes[0] = ndim - 1;
  for (size_t i = 1; i < ndim; i++) {
    axes[i] = i - 1;
  }

  Tensor *t = matlib_tensor_permute(original, axes);
  matlib_tensor_free(original);

  size_t total_size = t->total_size;

  MetricsConfig cfg = {
      .name = name,
      .warmup_iters = calc_iterations(total_size, LARGE_N_WARM),
      .measure_iters = calc_iterations(total_size, LARGE_N_MEASURE),
      .flops = (double)0.0,
      .bytes = calc_copy_bytes(total_size, ndim),
  };

  MetricsResult res = metrics_run(&cfg, bench_copy_fn, t);
  metrics_print_result(&res);

  matlib_tensor_free(t);
}

static void run_contiguous_benchmark(size_t ndim, const size_t *shape,
                                     const char *name) {
  Tensor *t = matlib_tensor_rand(ndim, shape, -1.0f, 1.0f);

  MetricsConfig cfg = {
      .name = name,
      .warmup_iters = LARGE_N_WARM,
      .measure_iters = LARGE_N_MEASURE,
      .flops = (double)0.0,
      .bytes = calc_contiguous_bytes(ndim),
  };

  MetricsResult res = metrics_run(&cfg, bench_contiguous_fn, t);
  metrics_print_result(&res);

  matlib_tensor_free(t);
}

static void run_contiguous_non_contiguous_benchmark(size_t ndim,
                                                    const size_t *shape,
                                                    const char *name) {
  Tensor *original = matlib_tensor_rand(ndim, shape, -1.0f, 1.0f);

  size_t axes[ndim];
  axes[0] = ndim - 1;
  for (size_t i = 1; i < ndim; i++) {
    axes[i] = i - 1;
  }

  Tensor *t = matlib_tensor_permute(original, axes);
  matlib_tensor_free(original);

  size_t total_size = t->total_size;

  MetricsConfig cfg = {
      .name = name,
      .warmup_iters = calc_iterations(total_size, LARGE_N_WARM),
      .measure_iters = calc_iterations(total_size, LARGE_N_MEASURE),
      .flops = (double)0.0,
      .bytes = calc_contiguous_non_contiguous_bytes(total_size, ndim),
  };

  MetricsResult res = metrics_run(&cfg, bench_contiguous_fn, t);
  metrics_print_result(&res);

  matlib_tensor_free(t);
}

int main(void) {
  printf("\nRunning: %s...\n", __FILE__);
  metrics_print_header();

  size_t sml_shape[] = {4, 32, 32};      // small
  size_t med_shape[] = {16, 64, 256};    // medium
  size_t lrg_shape[] = {16, 32, 32, 64}; // large

  // matlib_tensor_copy() (contiguous input)
  run_copy_benchmark(3, sml_shape, "copy sml");
  run_copy_benchmark(3, med_shape, "copy med");
  run_copy_benchmark(4, lrg_shape, "copy lrg");

  // matlib_tensor_copy() (non-contiguous input)
  run_copy_non_contiguous_benchmark(3, sml_shape, "copy sml (permuted)");
  run_copy_non_contiguous_benchmark(3, med_shape, "copy med (permuted)");
  run_copy_non_contiguous_benchmark(4, lrg_shape, "copy lrg (permuted)");

  // matlib_tensor_contiguous() (contiguous input)
  run_contiguous_benchmark(3, sml_shape, "contiguous sml");
  run_contiguous_benchmark(3, med_shape, "contiguous med");
  run_contiguous_benchmark(4, lrg_shape, "contiguous lrg");

  // matlib_tensor_contiguous() (non-contiguous input)
  run_contiguous_non_contiguous_benchmark(3, sml_shape,
                                          "contiguous sml (permuted)");
  run_contiguous_non_contiguous_benchmark(3, med_shape,
                                          "contiguous med (permuted)");
  run_contiguous_non_contiguous_benchmark(4, lrg_shape,
                                          "contiguous lrg (permuted)");

  return 0;
}
