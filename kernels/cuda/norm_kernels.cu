// RMSNorm and LayerNorm+adaLN-modulate, forward + backward, CUDA C++.
//
// Layout: one warp per row, each lane handles pairs of columns (vectorized float2 / bf16x2 loads),
// row statistics reduced with warp shuffles. Parameter grads (dweight / dshift / dscale) are
// accumulated per warp in shared memory, reduced across the block's warps, and written as one
// partial per block; torch sums the partials (deterministic, no atomics).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARPS = 8;
constexpr int THREADS = WARPS * 32;

template <typename T> struct V2;
template <> struct V2<float> {
  using t = float2;
  static __device__ __forceinline__ float2 load(const float* p) { return *reinterpret_cast<const float2*>(p); }
  static __device__ __forceinline__ void store(float* p, float2 v) { *reinterpret_cast<float2*>(p) = v; }
};
template <> struct V2<__nv_bfloat16> {
  static __device__ __forceinline__ float2 load(const __nv_bfloat16* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  }
  static __device__ __forceinline__ void store(__nv_bfloat16* p, float2 v) {
    *reinterpret_cast<__nv_bfloat162*>(p) = __float22bfloat162_rn(v);
  }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

// --------------------------------------------------------------------------------- RMSNorm
template <typename T>
__global__ void rms_fwd_k(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ y,
                          float* __restrict__ rstd_out, int n_rows, int D, float eps) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (row >= n_rows) return;
  const T* xr = x + (size_t)row * D;
  float ss = 0.f;
  for (int c = lane * 2; c < D; c += 64) {
    float2 v = V2<T>::load(xr + c);
    ss += v.x * v.x + v.y * v.y;
  }
  const float rstd = rsqrtf(warp_sum(ss) / D + eps);
  T* yr = y + (size_t)row * D;
  for (int c = lane * 2; c < D; c += 64) {
    float2 v = V2<T>::load(xr + c), ww = V2<T>::load(w + c);
    V2<T>::store(yr + c, make_float2(v.x * rstd * ww.x, v.y * rstd * ww.y));
  }
  if (lane == 0) rstd_out[row] = rstd;
}

template <typename T>
__global__ void rms_bwd_k(const T* __restrict__ dy, const T* __restrict__ x, const T* __restrict__ w,
                          const float* __restrict__ rstd, T* __restrict__ dx, float* __restrict__ dw_part,
                          int n_rows, int D) {
  extern __shared__ float sm[];  // [WARPS][D]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float* acc = sm + warp * D;
  for (int c = lane; c < D; c += 32) acc[c] = 0.f;
  __syncwarp();
  for (int row = blockIdx.x * WARPS + warp; row < n_rows; row += gridDim.x * WARPS) {
    const T* xr = x + (size_t)row * D;
    const T* dr = dy + (size_t)row * D;
    const float r = rstd[row];
    float dot = 0.f;
    for (int c = lane * 2; c < D; c += 64) {
      float2 xv = V2<T>::load(xr + c), dv = V2<T>::load(dr + c), wv = V2<T>::load(w + c);
      dot += xv.x * r * dv.x * wv.x + xv.y * r * dv.y * wv.y;
    }
    dot = warp_sum(dot) / D;
    T* dxr = dx + (size_t)row * D;
    for (int c = lane * 2; c < D; c += 64) {
      float2 xv = V2<T>::load(xr + c), dv = V2<T>::load(dr + c), wv = V2<T>::load(w + c);
      float h0 = xv.x * r, h1 = xv.y * r;
      V2<T>::store(dxr + c, make_float2((dv.x * wv.x - h0 * dot) * r, (dv.y * wv.y - h1 * dot) * r));
      acc[c] += dv.x * h0;
      acc[c + 1] += dv.y * h1;
    }
  }
  __syncthreads();
  for (int c = threadIdx.x; c < D; c += THREADS) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < WARPS; ++i) s += sm[i * D + c];
    dw_part[(size_t)blockIdx.x * D + c] = s;
  }
}

// --------------------------------------------------------------------------------- LN + modulate
template <typename T>
__global__ void lnmod_fwd_k(const T* __restrict__ x, const T* __restrict__ sh, const T* __restrict__ sc,
                            T* __restrict__ y, float* __restrict__ mean_out, float* __restrict__ rstd_out,
                            int n_rows, int N, int D, long s_sh, long s_sc, float eps) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (row >= n_rows) return;
  const T* xr = x + (size_t)row * D;
  float s = 0.f;
  for (int c = lane * 2; c < D; c += 64) {
    float2 v = V2<T>::load(xr + c);
    s += v.x + v.y;
  }
  const float mean = warp_sum(s) / D;
  float vs = 0.f;
  for (int c = lane * 2; c < D; c += 64) {
    float2 v = V2<T>::load(xr + c);
    float a = v.x - mean, b = v.y - mean;
    vs += a * a + b * b;
  }
  const float rstd = rsqrtf(warp_sum(vs) / D + eps);
  const int b = row / N;
  const T* shb = sh + b * s_sh;
  const T* scb = sc + b * s_sc;
  T* yr = y + (size_t)row * D;
  for (int c = lane * 2; c < D; c += 64) {
    float2 v = V2<T>::load(xr + c), h = V2<T>::load(shb + c), k = V2<T>::load(scb + c);
    V2<T>::store(yr + c, make_float2((v.x - mean) * rstd * (1.f + k.x) + h.x,
                                     (v.y - mean) * rstd * (1.f + k.y) + h.y));
  }
  if (lane == 0) { mean_out[row] = mean; rstd_out[row] = rstd; }
}

// grid (G, B): block g of batch b handles rows g*WARPS + warp, strided by G*WARPS, within batch b
template <typename T>
__global__ void lnmod_bwd_k(const T* __restrict__ dy, const T* __restrict__ x, const T* __restrict__ sc,
                            const float* __restrict__ mean, const float* __restrict__ rstd, T* __restrict__ dx,
                            float* __restrict__ dsh_part, float* __restrict__ dsc_part, int N, int D, long s_sc) {
  extern __shared__ float sm[];  // [2][WARPS][D]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int b = blockIdx.y, g = blockIdx.x, G = gridDim.x;
  float* ash = sm + warp * D;
  float* asc = sm + (WARPS + warp) * D;
  for (int c = lane; c < D; c += 32) { ash[c] = 0.f; asc[c] = 0.f; }
  __syncwarp();
  const T* scb = sc + b * s_sc;
  for (int rl = g * WARPS + warp; rl < N; rl += G * WARPS) {
    const size_t row = (size_t)b * N + rl;
    const T* xr = x + row * D;
    const T* dr = dy + row * D;
    const float m = mean[row], r = rstd[row];
    float c1 = 0.f, c2 = 0.f;
    for (int c = lane * 2; c < D; c += 64) {
      float2 xv = V2<T>::load(xr + c), dv = V2<T>::load(dr + c), k = V2<T>::load(scb + c);
      float h0 = (xv.x - m) * r, h1 = (xv.y - m) * r;
      float g0 = dv.x * (1.f + k.x), g1 = dv.y * (1.f + k.y);
      c1 += h0 * g0 + h1 * g1;
      c2 += g0 + g1;
      ash[c] += dv.x; ash[c + 1] += dv.y;
      asc[c] += dv.x * h0; asc[c + 1] += dv.y * h1;
    }
    c1 = warp_sum(c1) / D;
    c2 = warp_sum(c2) / D;
    T* dxr = dx + row * D;
    for (int c = lane * 2; c < D; c += 64) {
      float2 xv = V2<T>::load(xr + c), dv = V2<T>::load(dr + c), k = V2<T>::load(scb + c);
      float h0 = (xv.x - m) * r, h1 = (xv.y - m) * r;
      float g0 = dv.x * (1.f + k.x), g1 = dv.y * (1.f + k.y);
      V2<T>::store(dxr + c, make_float2((g0 - c2 - h0 * c1) * r, (g1 - c2 - h1 * c1) * r));
    }
  }
  __syncthreads();
  const size_t po = ((size_t)b * G + g) * D;
  for (int c = threadIdx.x; c < D; c += THREADS) {
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int i = 0; i < WARPS; ++i) { s1 += sm[i * D + c]; s2 += sm[(WARPS + i) * D + c]; }
    dsh_part[po + c] = s1;
    dsc_part[po + c] = s2;
  }
}

#define DISPATCH(TYPE, ...)                                                       \
  if (TYPE == at::kFloat) { using T = float; __VA_ARGS__(); }                     \
  else if (TYPE == at::kBFloat16) { using T = __nv_bfloat16; __VA_ARGS__(); }      \
  else TORCH_CHECK(false, "unsupported dtype ", TYPE);

template <typename T> T* P(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

void check_in(const torch::Tensor& t, const char* n) {
  TORCH_CHECK(t.is_cuda(), n, " must be CUDA");
  TORCH_CHECK(t.stride(-1) == 1, n, " must have contiguous columns");
}

int num_sms() {
  static int n = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  return n;
}

}  // namespace

std::vector<torch::Tensor> rms_fwd(torch::Tensor x, torch::Tensor w, double eps) {
  check_in(x, "x");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && x.size(-1) % 2 == 0);
  const int D = x.size(-1), n = x.numel() / D;
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({n}, x.options().dtype(at::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH(x.scalar_type(), [&] {
    rms_fwd_k<T><<<(n + WARPS - 1) / WARPS, THREADS, 0, stream>>>(P<T>(x), P<T>(w), P<T>(y),
                                                                   rstd.data_ptr<float>(), n, D, (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, rstd};
}

std::vector<torch::Tensor> rms_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor rstd) {
  TORCH_CHECK(dy.is_contiguous() && x.is_contiguous());
  const int D = x.size(-1), n = x.numel() / D;
  const int G = std::max(1, std::min((n + WARPS - 1) / WARPS, num_sms() * 4));
  auto dx = torch::empty_like(x);
  auto part = torch::empty({G, D}, x.options().dtype(at::kFloat));
  const size_t smem = sizeof(float) * WARPS * D;
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH(x.scalar_type(), [&] {
    rms_bwd_k<T><<<G, THREADS, smem, stream>>>(P<T>(dy), P<T>(x), P<T>(w), rstd.data_ptr<float>(), P<T>(dx),
                                               part.data_ptr<float>(), n, D);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, part};
}

std::vector<torch::Tensor> lnmod_fwd(torch::Tensor x, torch::Tensor sh, torch::Tensor sc, double eps) {
  check_in(sh, "shift");
  check_in(sc, "scale");
  TORCH_CHECK(x.is_contiguous() && x.dim() == 3 && x.size(-1) % 2 == 0);
  const int B = x.size(0), N = x.size(1), D = x.size(2), n = B * N;
  auto y = torch::empty_like(x);
  auto mean = torch::empty({n}, x.options().dtype(at::kFloat));
  auto rstd = torch::empty({n}, x.options().dtype(at::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH(x.scalar_type(), [&] {
    lnmod_fwd_k<T><<<(n + WARPS - 1) / WARPS, THREADS, 0, stream>>>(
        P<T>(x), P<T>(sh), P<T>(sc), P<T>(y), mean.data_ptr<float>(), rstd.data_ptr<float>(), n, N, D,
        sh.stride(0), sc.stride(0), (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, mean, rstd};
}

std::vector<torch::Tensor> lnmod_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor sc, torch::Tensor mean,
                                     torch::Tensor rstd) {
  TORCH_CHECK(dy.is_contiguous() && x.is_contiguous());
  const int B = x.size(0), N = x.size(1), D = x.size(2);
  const int G = std::max(1, std::min((N + WARPS - 1) / WARPS, std::max(1, num_sms() * 4 / B)));
  auto dx = torch::empty_like(x);
  auto psh = torch::empty({B, G, D}, x.options().dtype(at::kFloat));
  auto psc = torch::empty({B, G, D}, x.options().dtype(at::kFloat));
  const size_t smem = sizeof(float) * 2 * WARPS * D;
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH(x.scalar_type(), [&] {
    lnmod_bwd_k<T><<<dim3(G, B), THREADS, smem, stream>>>(P<T>(dy), P<T>(x), P<T>(sc), mean.data_ptr<float>(),
                                                          rstd.data_ptr<float>(), P<T>(dx), psh.data_ptr<float>(),
                                                          psc.data_ptr<float>(), N, D, sc.stride(0));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, psh, psc};
}
