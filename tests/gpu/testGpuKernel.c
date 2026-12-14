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
 * testGpuKernel: compares the hydro kernel evaluated by the GPU device code
 * with the host kernel_deval()/kernel_eval() on a dense grid of u, and, for
 * the cubic spline, with the evaluator hard-coded at commit 2424726.
 *
 * The device uses strict IEEE arithmetic (-fmad=false). This file is
 * therefore compiled with strict arithmetic as well (see tests/Makefile.am:
 * no -ffast-math, no FMA contraction), so that host and device kernels agree
 * bit for bit; with -ffast-math the host differs by up to ~8 ulp.
 */
/* Config parameters. */
#include <config.h>

/* System includes. */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Local includes. */
#include "hydro_parameters.h"
#include "kernel_hydro.h"

int test_gpu_kernel_eval(const float *u, float *w, float *dw, int n,
                         int use_old);
void test_gpu_kernel_constants(float out[9]);
int test_gpu_have_device(void);

int main(int argc, char *argv[]) {

  /* Without a GPU there is nothing to test: exit code 77 tells the automake
   * test driver to report SKIP rather than FAIL. */
  if (!test_gpu_have_device()) {
    printf("No CUDA device available: test skipped.\n");
    return 77;
  }

  /* 100,001 evenly spaced points of x = u / gamma in [0, 1], plus the branch
   * points and their float neighbours. */
  const int ngrid = 100001;
  const int nextra = 3 * (kernel_ivals + 1);
  const int n = ngrid + nextra;
  float *u = (float *)malloc(n * sizeof(float));
  float *w_d = (float *)malloc(n * sizeof(float));
  float *dw_d = (float *)malloc(n * sizeof(float));
  float *w_o = (float *)malloc(n * sizeof(float));
  float *dw_o = (float *)malloc(n * sizeof(float));
  for (int i = 0; i < ngrid; i++)
    u[i] = (float)((double)i / (double)(ngrid - 1) * (double)kernel_gamma);
  for (int b = 0; b <= kernel_ivals; b++) {
    const float ub = (float)((double)b / (double)kernel_ivals) * kernel_gamma;
    u[ngrid + 3 * b + 0] = nextafterf(ub, 0.f);
    u[ngrid + 3 * b + 1] = ub;
    u[ngrid + 3 * b + 2] = nextafterf(ub, 2.f * kernel_gamma);
  }

  int fail = 0;

  /* 1. Constants */
  float c[9];
  test_gpu_kernel_constants(c);
  const float host_c[9] = {kernel_gamma,
                           kernel_constant,
                           kernel_gamma2,
                           kernel_gamma_inv,
                           kernel_gamma_inv_dim,
                           kernel_gamma_inv_dim_plus_one,
                           const_viscosity_beta,
                           hydro_dimension,
                           (float)kernel_degree * 100.f + (float)kernel_ivals};
  const char *names[9] = {
      "kernel_gamma",         "kernel_constant",
      "kernel_gamma2",        "kernel_gamma_inv",
      "kernel_gamma_inv_dim", "kernel_gamma_inv_dim_plus_one",
      "const_viscosity_beta", "hydro_dimension",
      "degree*100+ivals"};
  for (int k = 0; k < 9; k++) {
    const int ok = memcmp(&c[k], &host_c[k], sizeof(float)) == 0;
    printf("constant %-30s device=%.9g host=%.9g %s\n", names[k], c[k],
           host_c[k], ok ? "EQUAL" : "DIFFERENT");
    if (!ok) fail = 1;
  }
  printf("kernel: %s\n", kernel_name);

  /* 2. Device versus host */
  if (test_gpu_kernel_eval(u, w_d, dw_d, n, /*use_old=*/0)) return 2;

  float w0, dw0;
  kernel_deval(0.f, &w0, &dw0);
  float dw_max = 0.f;
  for (int i = 0; i < n; i++) {
    float w, dw;
    kernel_deval(u[i], &w, &dw);
    dw_max = fmaxf(dw_max, fabsf(dw));
  }
  const float ulp_w = nextafterf(w0, 2.f * w0) - w0;
  const float ulp_dw = nextafterf(dw_max, 2.f * dw_max) - dw_max;
  const float tol_w = 4.f * ulp_w, tol_dw = 4.f * ulp_dw;

  double max_dw = 0., max_ddw = 0., max_dev = 0.;
  int n_bad = 0, n_bitwise = 0;
  for (int i = 0; i < n; i++) {
    float w, dw, we;
    kernel_deval(u[i], &w, &dw);
    kernel_eval(u[i], &we);
    const double e1 = fabs((double)w_d[i] - (double)w);
    const double e2 = fabs((double)dw_d[i] - (double)dw);
    const double e3 = fabs((double)w_d[i] - (double)we);
    if (e1 > max_dw) max_dw = e1;
    if (e2 > max_ddw) max_ddw = e2;
    if (e3 > max_dev) max_dev = e3;
    if (e1 > tol_w || e2 > tol_dw || e3 > tol_w || !isfinite(w_d[i]) ||
        !isfinite(dw_d[i])) {
      if (n_bad < 10)
        printf("MISMATCH u=%.9g device W=%.9g dW=%.9g host W=%.9g dW=%.9g\n",
               u[i], w_d[i], dw_d[i], w, dw);
      n_bad++;
    }
    if (memcmp(&w_d[i], &w, 4) == 0 && memcmp(&dw_d[i], &dw, 4) == 0)
      n_bitwise++;
  }
  printf("device vs host: n=%d W(0)=%.9g max|dW/du|=%.9g\n", n, w0, dw_max);
  printf("  tolerance: 4 ulp of W(0) = %.3e, 4 ulp of max|dW| = %.3e\n", tol_w,
         tol_dw);
  printf("  max |W_dev - W_host(deval)| = %.3e (%.2f ulp)\n", max_dw,
         max_dw / ulp_w);
  printf("  max |W_dev - W_host(eval)|  = %.3e (%.2f ulp)\n", max_dev,
         max_dev / ulp_w);
  printf("  max |dW_dev - dW_host|      = %.3e (%.2f ulp)\n", max_ddw,
         max_ddw / ulp_dw);
  printf("  bitwise identical points: %d of %d; beyond tolerance: %d\n",
         n_bitwise, n, n_bad);
  if (n_bad) fail = 1;

#if defined(CUBIC_SPLINE_KERNEL)
  /* 3. New device evaluator versus the evaluator hard-coded at 2424726 */
  if (test_gpu_kernel_eval(u, w_o, dw_o, n, /*use_old=*/1)) return 2;
  int n_diff = 0;
  for (int i = 0; i < n; i++)
    if (memcmp(&w_d[i], &w_o[i], 4) != 0 || memcmp(&dw_d[i], &dw_o[i], 4) != 0)
      n_diff++;
  printf(
      "new device cubic vs 2424726 device cubic: %d of %d points differ "
      "bitwise\n",
      n_diff, n);
  if (n_diff) fail = 1;
#else
  (void)w_o;
  (void)dw_o;
  printf("new device vs 2424726 device cubic: not applicable to this kernel\n");
#endif

  printf(fail ? "TEST_GPU_KERNEL_FAILED\n" : "TEST_GPU_KERNEL_PASSED\n");
  return fail;
}
