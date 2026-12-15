#include "metrics.h"
#include <matlib/tensor.h>
#include <stdio.h>

#define LARGE_N (1024 * 1024)
#define LARGE_N_WARM 30
#define LARGE_N_MEASURE 300

typedef struct {
  Tensor *a;
  Tensor *b;
} TensorelemwiseCtx;

static void bench_add_fn(void *ctx) {
  TensorelemwiseCtx *tensor_ctx = (TensorelemwiseCtx *)ctx;
  Tensor *out = matlib_tensor_add(tensor_ctx->a, tensor_ctx->b);
  metrics_do_not_optimise(out->data);
  matlib_tensor_free(out);
}

static void bench_sub_fn(void *ctx) {
  TensorelemwiseCtx *tensor_ctx = (TensorelemwiseCtx *)ctx;
  Tensor *out = matlib_tensor_sub(tensor_ctx->a, tensor_ctx->b);
  metrics_do_not_optimise(out->data);
  matlib_tensor_free(out);
}

static void bench_mul_elementwise_fn(void *ctx) {
  TensorelemwiseCtx *tensor_ctx = (TensorelemwiseCtx *)ctx;
  Tensor *out = matlib_tensor_mul_elementwise(tensor_ctx->a, tensor_ctx->b);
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

static double calc_flops(size_t total_size) { return (double)total_size; }

static double calc_bytes(size_t total_size) {
  return 3.0 * (double)total_size * sizeof(float);
}

static void run_benchmark(size_t ndim, const size_t *shape, const char *name,
                          metrics_bench_fn fn) {
  Tensor *orig_a = matlib_tensor_rand(ndim, shape, -1.0f, 1.0f);
  Tensor *orig_b = matlib_tensor_rand(ndim, shape, -1.0f, 1.0f);

  size_t axes[ndim];
  axes[0] = ndim - 1;
  for (size_t i = 1; i < ndim; i++) {
    axes[i] = i - 1;
  }

  TensorelemwiseCtx ctx = {
      .a = matlib_tensor_permute(orig_a, axes),
      .b = matlib_tensor_permute(orig_b, axes),
  };

  matlib_tensor_free(orig_a);
  matlib_tensor_free(orig_b);

  size_t total_size = ctx.a->total_size;

  MetricsConfig cfg = {
      .name = name,
      .warmup_iters = calc_iterations(total_size, LARGE_N_WARM),
      .measure_iters = calc_iterations(total_size, LARGE_N_MEASURE),
      .flops = calc_flops(total_size),
      .bytes = calc_bytes(total_size),
  };

  MetricsResult res = metrics_run(&cfg, fn, &ctx);
  metrics_print_result(&res);

  matlib_tensor_free(ctx.a);
  matlib_tensor_free(ctx.b);
}

int main(void) {
  printf("\nRunning: %s...\n", __FILE__);
  metrics_print_header();

  size_t sml_shape[] = {4, 32, 32};      // small
  size_t med_shape[] = {16, 64, 256};    // medium
  size_t lrg_shape[] = {16, 32, 32, 64}; // large

  // matlib_tensor_add()
  run_benchmark(3, sml_shape, "add sml (non-contiguous)", bench_add_fn);
  run_benchmark(3, med_shape, "add med (non-contiguous)", bench_add_fn);
  run_benchmark(4, lrg_shape, "add lrg (non-contiguous)", bench_add_fn);

  // matlib_tensor_sub()
  run_benchmark(3, sml_shape, "sub sml (non-contiguous)", bench_sub_fn);
  run_benchmark(3, med_shape, "sub med (non-contiguous)", bench_sub_fn);
  run_benchmark(4, lrg_shape, "sub lrg (non-contiguous)", bench_sub_fn);

  // matlib_tensor_mul_elementwise()
  run_benchmark(3, sml_shape, "mul sml (non-contiguous)",
                bench_mul_elementwise_fn);
  run_benchmark(3, med_shape, "mul med (non-contiguous)",
                bench_mul_elementwise_fn);
  run_benchmark(4, lrg_shape, "mul lrg (non-contiguous)",
                bench_mul_elementwise_fn);

  return 0;
}
