/*******************************************************************************
 * This file is part of SWIFT.
 *
 * Device side of testGpuHydroPairs: copies hand-built buffers to the GPU,
 * runs the production launch functions (gpu_launch_density/gradient/force
 * from src/cuda/gpu_launch.cu) and copies the results back.
 ******************************************************************************/
#include <config.h>

#include <cuda_runtime.h>
#include <stdio.h>

#include "cuda/gpu_launch.h"
#include "cuda/gpu_part_structs.h"
#include "gpu_mapping.h"

#define CHECK(call)                                                   \
  do {                                                                \
    const cudaError_t err_ = (call);                                  \
    if (err_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
              cudaGetErrorString(err_), __FILE__, __LINE__);          \
      return 1;                                                       \
    }                                                                 \
  } while (0)

extern "C" {

void test_gpu_hydro_sizes(size_t out[6]) {
  out[0] = sizeof(struct gpu_part_send_d);
  out[1] = sizeof(struct gpu_part_recv_d);
  out[2] = sizeof(struct gpu_part_send_g);
  out[3] = sizeof(struct gpu_part_recv_g);
  out[4] = sizeof(struct gpu_part_send_f);
  out[5] = sizeof(struct gpu_part_recv_f);
}

/* which: 0 = density, 1 = gradient, 2 = force. Returns 0 on success. */
int test_gpu_hydro_launch(int which, const void *send, size_t send_bytes,
                          void *recv, size_t recv_bytes, const int *cells4,
                          int n_leaves, const int *blocks2, int n_blocks,
                          const double dim[3], float a, float H, int tester) {

  void *d_send, *d_recv;
  int4 *d_cells;
  int2 *d_blocks;
  cudaStream_t stream;
  CHECK(cudaStreamCreate(&stream));
  CHECK(cudaMalloc(&d_send, send_bytes));
  CHECK(cudaMalloc(&d_recv, recv_bytes));
  CHECK(cudaMalloc(&d_cells, n_leaves * sizeof(int4)));
  CHECK(cudaMalloc(&d_blocks, n_blocks * sizeof(int2)));
  CHECK(cudaMemcpyAsync(d_cells, cells4, n_leaves * sizeof(int4),
                        cudaMemcpyHostToDevice, stream));
  CHECK(cudaMemcpyAsync(d_blocks, blocks2, n_blocks * sizeof(int2),
                        cudaMemcpyHostToDevice, stream));
  CHECK(cudaMemsetAsync(d_recv, 0, recv_bytes, stream));
  CHECK(cudaMemcpyAsync(d_send, send, send_bytes, cudaMemcpyHostToDevice,
                        stream));
  double3 space_dim;
  space_dim.x = dim[0];
  space_dim.y = dim[1];
  space_dim.z = dim[2];
  if (which == 0)
    gpu_launch_density((const struct gpu_part_send_d *)d_send,
                       (struct gpu_part_recv_d *)d_recv, a, H, n_blocks,
                       d_cells, d_blocks, space_dim, stream, tester);
  else if (which == 1)
    gpu_launch_gradient((const struct gpu_part_send_g *)d_send,
                        (struct gpu_part_recv_g *)d_recv, a, H, n_blocks,
                        d_cells, d_blocks, space_dim, stream, tester);
  else
    gpu_launch_force((const struct gpu_part_send_f *)d_send,
                     (struct gpu_part_recv_f *)d_recv, a, H, n_blocks, d_cells,
                     d_blocks, space_dim, stream, tester);
  CHECK(cudaMemcpyAsync(recv, d_recv, recv_bytes, cudaMemcpyDeviceToHost,
                        stream));
  CHECK(cudaStreamSynchronize(stream));
  CHECK(cudaGetLastError());
  cudaFree(d_send);
  cudaFree(d_recv);
  cudaFree(d_cells);
  cudaFree(d_blocks);
  cudaStreamDestroy(stream);
  return 0;
}
}
