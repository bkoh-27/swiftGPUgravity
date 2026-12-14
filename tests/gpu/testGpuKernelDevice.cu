/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2026 Boon Kiat Oh (bkoh@kias.re.kr)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 ******************************************************************************/
/*
 * Device side of testGpuKernel: evaluates the GPU hydro kernel
 * (d_kernel_deval) on a grid of u, together with a verbatim copy of the
 * cubic-spline evaluator that was hard-coded in the device code at commit
 * 2424726.
 */
/* Config parameters. */
#include <config.h>

/* System includes. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

/* Local includes. */
#include "cuda/device_functions.cuh"

/* ---- Verbatim copy of the evaluator and constants at 2424726 (old_ prefix
 * added to every name; nothing else changed). ---- */
#define old_kernel_gamma ((float)(1.825742))
#define old_kernel_gamma_inv ((float)(1. / old_kernel_gamma))
#define old_kernel_ivals 2
#define old_kernel_degree 3
#define old_kernel_gamma_inv_dim \
  ((float)(1. / (old_kernel_gamma * old_kernel_gamma * old_kernel_gamma)))
#define old_kernel_gamma_inv_dim_plus_one                                 \
  ((float)(1. / (old_kernel_gamma * old_kernel_gamma * old_kernel_gamma * \
                 old_kernel_gamma)))
#define old_kernel_ivals_f ((float)old_kernel_ivals)
#define old_kernel_constant ((float)(16. * M_1_PI))

__device__ void old_d_kernel_deval(float u, float *__restrict__ W,
                                   float *__restrict__ dW_dx) {

  /* Go to the range [0,1[ from [0,H[ */
  const float x = u * old_kernel_gamma_inv;

  /* Pick the correct branch of the kernel */
  const int temp = (int)(x * old_kernel_ivals_f);
  const int ind = temp > old_kernel_ivals ? old_kernel_ivals : temp;
  static const float
      kernel_coeffs[(old_kernel_degree + 1) * (old_kernel_ivals + 1)] = {
          3.f,  -3.f, 0.f,  0.5f, /* 0 < u < 0.5 */
          -1.f, 3.f,  -3.f, 1.f,  /* 0.5 < u < 1 */
          0.f,  0.f,  0.f,  0.f}; /* 1 < u */
  const float *const coeffs = &kernel_coeffs[ind * (old_kernel_degree + 1)];
  /* First two terms of the polynomial ... */
  float w = coeffs[0] * x + coeffs[1];
  float dw_dx = coeffs[0];

  /* ... and the rest of them */
  for (int k = 2; k <= old_kernel_degree; k++) {
    dw_dx = dw_dx * x + w;
    w = x * w + coeffs[k];
  }

  w = fmaxf(w, 0.f);
  dw_dx = fminf(dw_dx, 0.f);

  /* Return everything */
  *W = w * old_kernel_constant * old_kernel_gamma_inv_dim;
  *dW_dx = dw_dx * old_kernel_constant * old_kernel_gamma_inv_dim_plus_one;
}

__global__ void test_kernel_new(const float *u, float *w, float *dw, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d_kernel_deval(u[i], &w[i], &dw[i]);
}

__global__ void test_kernel_old(const float *u, float *w, float *dw, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) old_d_kernel_deval(u[i], &w[i], &dw[i]);
}

#define CHECK(call)                                                         \
  do {                                                                      \
    const cudaError_t err_ = (call);                                        \
    if (err_ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), \
              __FILE__, __LINE__);                                          \
      return 1;                                                             \
    }                                                                       \
  } while (0)

extern "C" {

/* Returns 1 if at least one CUDA device can be used, 0 otherwise. */
int test_gpu_have_device(void) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return n > 0;
}

/* Evaluate the device kernel (use_old = 0) or the 2424726 cubic evaluator
 * (use_old = 1) for n values of u. Returns 0 on success. */
int test_gpu_kernel_eval(const float *u, float *w, float *dw, int n,
                         int use_old) {
  float *d_u, *d_w, *d_dw;
  CHECK(cudaMalloc(&d_u, n * sizeof(float)));
  CHECK(cudaMalloc(&d_w, n * sizeof(float)));
  CHECK(cudaMalloc(&d_dw, n * sizeof(float)));
  CHECK(cudaMemcpy(d_u, u, n * sizeof(float), cudaMemcpyHostToDevice));
  const int bs = 128, nb = (n + bs - 1) / bs;
  if (use_old)
    test_kernel_old<<<nb, bs>>>(d_u, d_w, d_dw, n);
  else
    test_kernel_new<<<nb, bs>>>(d_u, d_w, d_dw, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(w, d_w, n * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(dw, d_dw, n * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(d_u);
  cudaFree(d_w);
  cudaFree(d_dw);
  return 0;
}

/* The constants as the device code sees them. */
void test_gpu_kernel_constants(float out[9]) {
  out[0] = kernel_gamma;
  out[1] = kernel_constant;
  out[2] = kernel_gamma2;
  out[3] = kernel_gamma_inv;
  out[4] = kernel_gamma_inv_dim;
  out[5] = kernel_gamma_inv_dim_plus_one;
  out[6] = const_viscosity_beta;
  out[7] = hydro_dimension;
  out[8] = (float)kernel_degree * 100.f + (float)kernel_ivals;
}
}
