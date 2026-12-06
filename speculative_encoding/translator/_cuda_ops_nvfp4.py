"""JIT-compiled CUDA C++ kernels for speculative-encoding (sm80+ portable, optional sm90+ PDL)."""

from __future__ import annotations

import os
import threading

import torch

_LOCK = threading.Lock()
_MOD = None
_FAILED = False

_CPP_SRC = r"""
#include <torch/extension.h>

void inplace_gelu_bf16(torch::Tensor x, bool use_pdl);
void moe_gather_bf16(torch::Tensor z, torch::Tensor order, torch::Tensor out, int64_t top_k, bool use_pdl);
void moe_combine_add_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor out,
    bool has_residual,
    bool use_pdl);
void qknorm_rope_inplace_bf16(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    int64_t head_dim,
    int64_t mode,
    bool use_pdl);
void depth_readout_unit_rms_bf16(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out,
    double eps,
    bool has_readout,
    bool use_pdl);
void kv_epilogue_rope_store_bf16(
    torch::Tensor proj,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor k_norm,
    torch::Tensor bias_r,
    torch::Tensor bias_k,
    torch::Tensor bias_v,
    torch::Tensor perp_sq,
    torch::Tensor out,
    int64_t h_off,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t r_dim,
    int64_t target_width,
    double eps_h,
    double eps_k,
    bool has_knorm,
    bool has_bias,
    bool use_pdl);
torch::Tensor cublaslt_gemm_gelu(torch::Tensor a, torch::Tensor b_t);
void moe_cublaslt_ffn_bf16(
    torch::Tensor z_sorted,
    torch::Tensor up_t,
    torch::Tensor down_t,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams);
void rmsnorm_bf16(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    bool use_pdl);
void expand_init_norm_d768_bf16(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_shifted,
    double eps,
    int64_t streams,
    bool use_pdl);
void rope_tables_cuda(
    torch::Tensor positions,
    torch::Tensor cos_out,
    torch::Tensor sin_out,
    int64_t half_dim,
    double theta,
    bool use_pdl);
void preshift_rmsnorm_d768_bf16(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    int64_t streams,
    bool use_pdl);
void residual_rmsnorm_shift_d768_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_shifted,
    torch::Tensor out_content,
    double eps,
    int64_t streams,
    bool has_add,
    bool write_content,
    bool use_pdl);
void moe_combine_next_norm_d768_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_next_shifted,
    double eps,
    int64_t streams,
    bool use_pdl);
void router_top2_bf16(
    torch::Tensor logits,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    int64_t streams,
    bool use_pdl);
void residual_rmsnorm_shift_router_d768_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    bool use_pdl);
void nvfp4_quantize_bf16(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_gelu_quantize_bf16(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_moe_gather_quantize_bf16(
    torch::Tensor z,
    torch::Tensor order,
    torch::Tensor q_out,
    torch::Tensor s_out,
    std::vector<int64_t> ends,
    int64_t top_k,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_gemm_bf16(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor c_in,
    torch::Tensor out,
    double alpha,
    double beta,
    bool gelu);
void nvfp4_gemm_fp8out(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor d_fp8,
    double alpha);
void nvfp4_qknorm_rope_fp8_inplace_d96(
    torch::Tensor buf_fp8,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    int64_t mode,
    bool use_pdl);
void nvfp4_gemm_fp4out_gelu(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor d_q,
    torch::Tensor d_s,
    torch::Tensor d_scale,
    double alpha,
    bool gelu);
void nvfp4_moe_dispatch_e8(
    torch::Tensor chosen,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl);
void nvfp4_moe_dispatch_e8_fto(
    torch::Tensor chosen,
    torch::Tensor offs_out,
    torch::Tensor fto_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl);
void nvfp4_moe_ffn_fp4out_bf16(
    torch::Tensor z_q,
    torch::Tensor z_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    torch::Tensor d_scale,
    std::vector<int64_t> ends,
    int64_t nstreams);
void nvfp4_moe_experts_bf16_gelu_quant(
    torch::Tensor z_q,
    torch::Tensor z_s_lin,
    torch::Tensor order,
    torch::Tensor z_sorted_q,
    torch::Tensor z_sorted_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    double inv_h_global_scale,
    std::vector<int64_t> ends,
    int64_t nstreams,
    bool use_pdl);
void nvfp4_moe_dense_and_experts_fp4out(
    torch::Tensor z_q,
    torch::Tensor z_s_lin,
    torch::Tensor order,
    torch::Tensor z_sorted_q,
    torch::Tensor z_sorted_s,
    torch::Tensor dense_dn_q,
    torch::Tensor dense_dn_s,
    double dense_dn_alpha,
    torch::Tensor x_in,
    torch::Tensor dense_plus_x,
    torch::Tensor dense_hq,
    torch::Tensor dense_hs,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    torch::Tensor d_scale,
    std::vector<int64_t> ends,
    int64_t nstreams,
    bool use_pdl);
void nvfp4_fused_qknorm_rope_self_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    bool use_pdl);
void nvfp4_fused_qknorm_rope_cross_q_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    bool use_pdl);
void nvfp4_depth_readout_rms_fp8_d768(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    bool use_pdl);
void nvfp4_fp8_bmm_bf16(
    torch::Tensor a_fp8,
    torch::Tensor b_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out);
void nvfp4_qknorm_rope_to_fp8_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    torch::Tensor out_q_fp8,
    torch::Tensor out_k_fp8,
    torch::Tensor out_v_fp8,
    int64_t streams,
    int64_t num_heads,
    int64_t mode,
    double v_inv_scale,
    bool use_pdl);
void nvfp4_depth_readout_rms_quant_d768(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_bmm_strided_bf16(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    double alpha,
    torch::Tensor out);
void nvfp4_moe_ffn_bf16(
    torch::Tensor z_q,
    torch::Tensor z_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    double inv_h_global_scale,
    int64_t nstreams,
    bool use_pdl);
void nvfp4_preshift_rmsnorm_quant_d768(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_residual_rmsnorm_shift_quant_d768(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    int64_t streams,
    bool has_add,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_expand_init_norm_quant_d768(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_residual_rmsnorm_shift_router_quant_d768(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z_q,
    torch::Tensor out_z_s,
    torch::Tensor out_z_s_linear,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool has_add,
    bool use_pdl);
void nvfp4_moe_gather_packed_d768(
    torch::Tensor z_q,
    torch::Tensor z_s_linear,
    torch::Tensor order,
    torch::Tensor q_out,
    torch::Tensor s_out,
    std::vector<int64_t> ends,
    int64_t top_k,
    bool use_pdl);
void nvfp4_moe_gather_packed_device_d768(
    torch::Tensor z_q,
    torch::Tensor z_s_linear,
    torch::Tensor order,
    torch::Tensor offs,
    torch::Tensor q_out,
    torch::Tensor s_out,
    int64_t top_k,
    bool use_pdl);
void nvfp4_qknorm_rope_bf16_coal_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t mode,
    bool use_pdl);
void nvfp4_moe_combine_add_x_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor out_x,
    bool use_pdl);
void nvfp4_moe_combine_next_norm_quant_d768(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor x_in,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_q,
    torch::Tensor out_s,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_gelu_quant_16b(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_qknorm_rope_fp8_nosmem_d96(
    torch::Tensor buf_fp8,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t streams,
    int64_t mode,
    bool use_pdl);
void nvfp4_preshift_rmsnorm_d768_fp8(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl);
void nvfp4_residual_rmsnorm_shift_d768_fp8(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_add,
    bool use_pdl);
void nvfp4_expand_init_norm_d768_fp8(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl);
void nvfp4_moe_combine_next_norm_d768_fp8(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor x_in,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_res,
    bool use_pdl);
void nvfp4_fp8_gemm_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out_fp8,
    torch::Tensor scale_d);
void nvfp4_fp8_gemm_bf16_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out_bf16,
    torch::Tensor c_in,
    bool has_c);
void nvfp4_moe_fp8_dn_bf16_s(
    torch::Tensor h_fp8,
    torch::Tensor scale_h,
    torch::Tensor dn_t_fp8,
    torch::Tensor dn_scale,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cmath>
#include <mutex>
#include <unordered_map>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define SPECENC_PDL_WAIT() cudaGridDependencySynchronize()
#define SPECENC_PDL_TRIGGER() cudaTriggerProgrammaticLaunchCompletion()
#else
#define SPECENC_PDL_WAIT() ((void)0)
#define SPECENC_PDL_TRIGGER() ((void)0)
#endif

template <typename Kernel, typename... Args>
static inline void launch_maybe_pdl(
    Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, Args... args) {
#if CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaFuncAttributes attr_fn{};
        if (cudaFuncGetAttributes(&attr_fn, (const void*)kernel) == cudaSuccess && attr_fn.binaryVersion >= 90) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = 0;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            TORCH_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess, "cudaLaunchKernelEx failed");
            return;
        }
    }
#endif
    kernel<<<grid, block, 0, stream>>>(args...);
}

__device__ __forceinline__ float fast_gelu(float x) {
    float u = x * (0.7978845608f + 0.035677408136f * x * x);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(u));
#else
    float t = tanhf(u);
#endif
    return 0.5f * x * (1.0f + t);
}

__global__ void inplace_gelu_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t n8) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n8) {
        uint4 v = reinterpret_cast<uint4*>(x)[idx];
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            f.x = fast_gelu(f.x);
            f.y = fast_gelu(f.y);
            p[i] = __float22bfloat162_rn(f);
        }
        reinterpret_cast<uint4*>(x)[idx] = v;
    }
    SPECENC_PDL_TRIGGER();
}

void inplace_gelu_bf16(torch::Tensor x, bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int64_t n = x.numel();
    TORCH_CHECK(n % 8 == 0 && x.is_contiguous() && x.scalar_type() == at::kBFloat16);
    if (n == 0) return;
    int64_t n8 = n / 8;
    int threads = 256;
    int blocks = (int)((n8 + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        inplace_gelu_bf16_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), n8);
}

__global__ void moe_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int32_t* __restrict__ order,
    __nv_bfloat16* __restrict__ out,
    int64_t total_rows,
    int32_t width8,
    int32_t top_k) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vec = total_rows * width8;
    if (idx < total_vec) {
        int64_t pos = idx / width8;
        int32_t col8 = (int32_t)(idx - pos * width8);
        int64_t src_row = (int64_t)(order[pos] / top_k);
        uint4 v = reinterpret_cast<const uint4*>(z)[src_row * width8 + col8];
        reinterpret_cast<uint4*>(out)[idx] = v;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_gather_bf16(torch::Tensor z, torch::Tensor order, torch::Tensor out, int64_t top_k, bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z.device());
    TORCH_CHECK(z.is_contiguous() && order.is_contiguous() && out.is_contiguous());
    TORCH_CHECK(z.scalar_type() == at::kBFloat16 && order.scalar_type() == at::kInt && out.scalar_type() == at::kBFloat16);
    int64_t width = z.size(1);
    TORCH_CHECK(width % 8 == 0);
    int64_t total_rows = order.numel();
    if (total_rows == 0) return;
    int32_t width8 = (int32_t)(width / 8);
    int64_t total_vec = total_rows * width8;
    int threads = 256;
    int blocks = (int)((total_vec + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        moe_gather_bf16_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()),
        order.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_rows, width8, (int32_t)top_k);
}

__global__ void moe_combine_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int32_t width8,
    bool has_residual) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vec = rows * width8;
    if (idx < total_vec) {
        int64_t row = idx / width8;
        int32_t col8 = (int32_t)(idx - row * width8);
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];
        uint4 v0 = reinterpret_cast<const uint4*>(y_sorted)[p0 * width8 + col8];
        uint4 v1 = reinterpret_cast<const uint4*>(y_sorted)[p1 * width8 + col8];
        uint4 vd = reinterpret_cast<const uint4*>(dense)[idx];
        uint4 vr;
        if (has_residual) {
            vr = reinterpret_cast<const uint4*>(residual)[idx];
        }
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&vd);
        const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&vr);
        uint4 vout;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vout);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            float2 fd = __bfloat1622float2(bd[i]);
            float2 acc;
            acc.x = fd.x + w0 * f0.x + w1 * f1.x;
            acc.y = fd.y + w0 * f0.y + w1 * f1.y;
            if (has_residual) {
                float2 fr = __bfloat1622float2(br[i]);
                acc.x += fr.x;
                acc.y += fr.y;
            }
            bo[i] = __float22bfloat162_rn(acc);
        }
        reinterpret_cast<uint4*>(out)[idx] = vout;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_combine_add_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor out,
    bool has_residual,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    TORCH_CHECK(y_sorted.is_contiguous() && inv_order.is_contiguous() && weights.is_contiguous() && dense.is_contiguous() && out.is_contiguous());
    if (has_residual) {
        TORCH_CHECK(residual.is_contiguous());
    }
    int64_t rows = dense.size(0);
    int64_t width = dense.size(1);
    TORCH_CHECK(width % 8 == 0);
    if (rows == 0) return;
    int32_t width8 = (int32_t)(width / 8);
    int64_t total_vec = rows * width8;
    int threads = 256;
    int blocks = (int)((total_vec + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        moe_combine_add_bf16_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
        inv_order.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(has_residual ? residual.data_ptr() : dense.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows, width8, has_residual);
}

// Fast templated uint4 kernel for head_dim == 96 (48 pairs = 12 uint4 per head, 4 threads/head).
template <int KIND>
__global__ void qknorm_rope_d96_inplace_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    int32_t rows,
    int32_t streams,
    int32_t num_heads) {
    SPECENC_PDL_WAIT();
    int32_t lane = threadIdx.x & 3;
    int32_t head_in_blk = threadIdx.x >> 2;
    int32_t heads_per_row = (KIND == 0) ? (num_heads * 2) : num_heads;
    int32_t task_id = blockIdx.x * 64 + head_in_blk;
    if (task_id < rows * heads_per_row) {
        int32_t row = task_id / heads_per_row;
        int32_t rem = task_id - row * heads_per_row;
        int32_t slot = 0, h = rem;
        bool apply_scale = (KIND == 1);
        if constexpr (KIND == 0) {
            if (rem >= num_heads) {
                slot = 1;
                h = rem - num_heads;
            }
            apply_scale = (slot == 0);
        }
        int32_t tok = (streams == 8) ? (row >> 3) : (row / streams);
        constexpr int32_t SLOTS = (KIND == 0) ? 3 : ((KIND == 2) ? 2 : 1);
        int64_t base_u4 = ((int64_t)row * SLOTS + slot) * (num_heads * 12) + h * 12;
        uint4* hptr = reinterpret_cast<uint4*>(buf) + base_u4;
        const float4* cptr = reinterpret_cast<const float4*>(cos_tbl + (int64_t)tok * 48);
        const float4* sptr = reinterpret_cast<const float4*>(sin_tbl + (int64_t)tok * 48);

        uint4 v0 = hptr[lane];
        uint4 v1 = hptr[lane + 4];
        uint4 v2 = hptr[lane + 8];
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v2);
        float2 f0[4], f1[4], f2[4];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(b0[i]);
            f1[i] = __bfloat1622float2(b1[i]);
            f2[i] = __bfloat1622float2(b2[i]);
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f));
        if (apply_scale) {
            inv *= expf(scale_tbl[h]);
        }
        float4 c0 = cptr[lane],     s0 = sptr[lane];
        float4 c1 = cptr[lane + 4], s1 = sptr[lane + 4];
        float4 c2 = cptr[lane + 8], s2 = sptr[lane + 8];
        const float* cf0 = &c0.x; const float* sf0 = &s0.x;
        const float* cf1 = &c1.x; const float* sf1 = &s1.x;
        const float* cf2 = &c2.x; const float* sf2 = &s2.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[lane] = v0;
        hptr[lane + 4] = v1;
        hptr[lane + 8] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

// Generic fallback for head_dim != 96 (e.g. 64, 128).
__global__ void qknorm_rope_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    int32_t rows,
    int32_t streams,
    int32_t num_heads,
    int32_t half_dim,
    int32_t row_stride_pairs,
    int32_t slot_stride_pairs,
    int32_t mode) {
    SPECENC_PDL_WAIT();
    int32_t lane = threadIdx.x & 15;
    int32_t task_in_block = threadIdx.x >> 4;
    int32_t heads_per_row = (mode == 0) ? (num_heads * 2) : num_heads;
    int32_t task_id = blockIdx.x * 16 + task_in_block;
    if (task_id < rows * heads_per_row) {
        int32_t row = task_id / heads_per_row;
        int32_t rem = task_id - row * heads_per_row;
        int32_t slot = 0, h = rem;
        bool apply_scale = (mode == 1);
        if (mode == 0) {
            slot = (rem >= num_heads) ? 1 : 0;
            h = (rem >= num_heads) ? (rem - num_heads) : rem;
            apply_scale = (slot == 0);
        }
        int32_t tok = row / streams;
        __nv_bfloat162* head_ptr = reinterpret_cast<__nv_bfloat162*>(buf)
            + (int64_t)row * row_stride_pairs + (int64_t)slot * slot_stride_pairs + (int64_t)h * half_dim;
        const float* c_ptr = cos_tbl + (int64_t)tok * half_dim;
        const float* s_ptr = sin_tbl + (int64_t)tok * half_dim;

        float sum_sq = 0.0f;
        for (int32_t p = lane; p < half_dim; p += 16) {
            float2 f = __bfloat1622float2(head_ptr[p]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset, 16);
        }
        float inv_norm = rsqrtf(fmaxf(sum_sq, 1e-24f));
        if (apply_scale) {
            inv_norm *= expf(scale_tbl[h]);
        }
        for (int32_t p = lane; p < half_dim; p += 16) {
            float2 f = __bfloat1622float2(head_ptr[p]);
            float e = f.x * inv_norm;
            float o = f.y * inv_norm;
            float c = c_ptr[p];
            float s = s_ptr[p];
            head_ptr[p] = __float22bfloat162_rn(make_float2(e * c - o * s, e * s + o * c));
        }
    }
    SPECENC_PDL_TRIGGER();
}

// Zero-division SMEM-cos kernel for cross-attn K (kind == 2, head_dim == 96):
// 1 CTA per source token tok: loads cos/sin[tok, 0..47] once into SMEM, 64 head-workers process Sk * H heads.
__global__ void qknorm_rope_d96_cross_k_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t streams,
    int32_t num_heads) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    __syncthreads();

    int32_t lane = tid & 3;
    int32_t worker = tid >> 2;
    int32_t total_heads = streams * num_heads;
    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[lane],     s0 = sptr[lane];
    float4 c1 = cptr[lane + 4], s1 = sptr[lane + 4];
    float4 c2 = cptr[lane + 8], s2 = sptr[lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    int64_t tok_base_row = (int64_t)tok * streams;
    int32_t row_stride_u4 = 2 * num_heads * 12;

    for (int32_t idx = worker; idx < total_heads; idx += 64) {
        int32_t s = idx / num_heads;
        int32_t h = idx - s * num_heads;
        int64_t base_u4 = (tok_base_row + s) * row_stride_u4 + h * 12;
        uint4* hptr = reinterpret_cast<uint4*>(buf) + base_u4;

        uint4 v0 = hptr[lane];
        uint4 v1 = hptr[lane + 4];
        uint4 v2 = hptr[lane + 8];
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v2);
        float2 f0[4], f1[4], f2[4];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(b0[i]);
            f1[i] = __bfloat1622float2(b1[i]);
            f2[i] = __bfloat1622float2(b2[i]);
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[lane] = v0;
        hptr[lane + 4] = v1;
        hptr[lane + 8] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

void qknorm_rope_inplace_bf16(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    int64_t head_dim,
    int64_t mode,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf.device());
    TORCH_CHECK(buf.is_contiguous() && buf.scalar_type() == at::kBFloat16);
    TORCH_CHECK(head_dim % 2 == 0);
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf.numel() / ((int64_t)slots * num_heads * head_dim);
    if (rows == 0) return;
    int64_t heads_per_row = (mode == 0) ? (num_heads * 2) : num_heads;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (head_dim == 96) {
        if (mode == 2 && (rows % streams == 0)) {
            int32_t tokens = (int32_t)(rows / streams);
            launch_maybe_pdl(
                qknorm_rope_d96_cross_k_kernel, dim3(tokens), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(),
                (int32_t)streams, (int32_t)num_heads);
            return;
        }
        int blocks = (int)((rows * heads_per_row + 63) / 64);
        if (mode == 0) {
            launch_maybe_pdl(
                qknorm_rope_d96_inplace_kernel<0>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                (int32_t)rows, (int32_t)streams, (int32_t)num_heads);
        } else if (mode == 1) {
            launch_maybe_pdl(
                qknorm_rope_d96_inplace_kernel<1>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                (int32_t)rows, (int32_t)streams, (int32_t)num_heads);
        } else {
            launch_maybe_pdl(
                qknorm_rope_d96_inplace_kernel<2>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                (int32_t)rows, (int32_t)streams, (int32_t)num_heads);
        }
        return;
    }
    int32_t half_dim = (int32_t)(head_dim / 2);
    int32_t slot_stride_pairs = (int32_t)(num_heads * half_dim);
    int32_t row_stride_pairs = slots * slot_stride_pairs;
    int blocks = (int)((rows * heads_per_row + 15) / 16);
    launch_maybe_pdl(
        qknorm_rope_inplace_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
        cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
        (int32_t)rows, (int32_t)streams, (int32_t)num_heads, half_dim,
        row_stride_pairs, slot_stride_pairs, (int32_t)mode);
}

// Fast shared-memory depth readout + unit RMSNorm for D == 768, S <= 16:
// 1 CTA per token t, loads states[t, 0..S-1, 0..767] once into SMEM, 8 warps compute all L layers!
template <int S_MAX>
__global__ void depth_readout_rms_d768_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    __nv_bfloat16* __restrict__ out,
    int32_t T,
    int32_t L,
    int32_t S,
    float eps) {
    SPECENC_PDL_WAIT();
    extern __shared__ uint4 smem_u4[];  // S * 96 uint4s (for S=8: 12 KB)
    int32_t t = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t total_u4 = S * 96;
    const uint4* src = reinterpret_cast<const uint4*>(states + (int64_t)t * S * 768);
    for (int32_t i = tid; i < total_u4; i += blockDim.x) {
        smem_u4[i] = src[i];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    for (int32_t l = warp; l < L; l += 8) {
        float ro[S_MAX];
        #pragma unroll
        for (int s = 0; s < S_MAX; ++s) {
            ro[s] = (s < S) ? readout[l * S + s] : 0.0f;
        }
        float2 acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        for (int s = 0; s < S; ++s) {
            float w = ro[s];
            uint4 v0 = smem_u4[s * 96 + lane];
            uint4 v1 = smem_u4[s * 96 + lane + 32];
            uint4 v2 = smem_u4[s * 96 + lane + 64];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                float2 f2 = __bfloat1622float2(b2[i]);
                acc0[i].x += w * f0.x; acc0[i].y += w * f0.y;
                acc1[i].x += w * f1.x; acc1[i].y += w * f1.y;
                acc2[i].x += w * f2.x; acc2[i].y += w * f2.y;
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Round to bf16 before RMS to match UnifiedHead's einsum->norm boundary
            acc0[i] = __bfloat1622float2(__float22bfloat162_rn(acc0[i]));
            acc1[i] = __bfloat1622float2(__float22bfloat162_rn(acc1[i]));
            acc2[i] = __bfloat1622float2(__float22bfloat162_rn(acc2[i]));
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 o0, o1, o2;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bo0[i] = __float22bfloat162_rn(make_float2(acc0[i].x * scale, acc0[i].y * scale));
            bo1[i] = __float22bfloat162_rn(make_float2(acc1[i].x * scale, acc1[i].y * scale));
            bo2[i] = __float22bfloat162_rn(make_float2(acc2[i].x * scale, acc2[i].y * scale));
        }
        uint4* dst = reinterpret_cast<uint4*>(out + ((int64_t)l * T + t) * 768);
        dst[lane] = o0;
        dst[lane + 32] = o1;
        dst[lane + 64] = o2;
    }
    SPECENC_PDL_TRIGGER();
}

void depth_readout_unit_rms_bf16(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out,
    double eps,
    bool has_readout,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(states.device());
    int32_t T = (int32_t)states.size(0);
    int32_t S = (int32_t)states.size(1);
    int32_t D = (int32_t)states.size(2);
    int32_t L = (int32_t)out.size(0);
    TORCH_CHECK(has_readout && D == 768 && S <= 16 && states.is_contiguous() && out.is_contiguous());
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    size_t smem = (size_t)S * 96 * sizeof(uint4);
#if CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaFuncAttributes attr_fn{};
        if (cudaFuncGetAttributes(&attr_fn, (const void*)depth_readout_rms_d768_kernel<16>) == cudaSuccess && attr_fn.binaryVersion >= 90) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(T);
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = smem;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            TORCH_CHECK(
                cudaLaunchKernelEx(
                    &cfg, depth_readout_rms_d768_kernel<16>,
                    reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
                    readout.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                    T, L, S, (float)eps) == cudaSuccess,
                "cudaLaunchKernelEx failed");
            return;
        }
    }
#endif
    depth_readout_rms_d768_kernel<16><<<T, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
        readout.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        T, L, S, (float)eps);
}

// Vectorized 16-byte uint4 KV epilogue + K-norm + half-split RoPE + direct [L, 2, H+T, kv_heads, 128] store.
// 128 threads (4 warps) per CTA, 1 warp per token t: zero __syncthreads() across the entire kernel!
template <bool HAS_KNORM, bool HAS_BIAS>
__global__ void kv_epilogue_rope_store_d128_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const __nv_bfloat16* __restrict__ k_norm,
    const float* __restrict__ bias_r,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    const float* __restrict__ perp_sq,
    __nv_bfloat16* __restrict__ out,
    int32_t L,
    int32_t T,
    int32_t H_off,
    int64_t p_l,
    int64_t p_t,
    int64_t o_l,
    int64_t o_kv,
    int64_t o_t,
    int64_t o_h,
    int32_t kv_heads,
    int32_t r_dim,
    float inv_D,
    float eps_h,
    float eps_k) {
    SPECENC_PDL_WAIT();
    int32_t l = blockIdx.y;
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t t = blockIdx.x * 4 + warp;
    if (t >= T) {
        SPECENC_PDL_TRIGGER();
        return;
    }
    int32_t kv_dim = kv_heads * 128;
    const __nv_bfloat16* p_base = proj + (int64_t)l * p_l + (int64_t)t * p_t;

    const uint4* r_u4 = reinterpret_cast<const uint4*>(p_base + 2 * kv_dim);
    int32_t r_u4_n = r_dim >> 3;
    float local_sq = 0.0f;
    for (int32_t i = lane; i < r_u4_n; i += 32) {
        uint4 v = r_u4[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(bp[j]);
            if constexpr (HAS_BIAS) {
                int32_t col = i * 8 + j * 2;
                f.x += bias_r[(int64_t)l * r_dim + col];
                f.y += bias_r[(int64_t)l * r_dim + col + 1];
            }
            local_sq += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, off);
    }
    if constexpr (HAS_BIAS) local_sq += perp_sq[l];
    float inv_rms_h = rsqrtf(local_sq * inv_D + eps_h);

    int32_t g = lane & 7;
    int32_t h0 = lane >> 3;
    const float4* c0_p = reinterpret_cast<const float4*>(cos_tbl + (int64_t)t * 128 + g * 8);
    const float4* c1_p = reinterpret_cast<const float4*>(cos_tbl + (int64_t)t * 128 + 64 + g * 8);
    const float4* s0_p = reinterpret_cast<const float4*>(sin_tbl + (int64_t)t * 128 + g * 8);
    const float4* s1_p = reinterpret_cast<const float4*>(sin_tbl + (int64_t)t * 128 + 64 + g * 8);
    float4 c0a = c0_p[0], c0b = c0_p[1];
    float4 c1a = c1_p[0], c1b = c1_p[1];
    float4 s0a = s0_p[0], s0b = s0_p[1];
    float4 s1a = s1_p[0], s1b = s1_p[1];
    float c0[8] = {c0a.x, c0a.y, c0a.z, c0a.w, c0b.x, c0b.y, c0b.z, c0b.w};
    float c1[8] = {c1a.x, c1a.y, c1a.z, c1a.w, c1b.x, c1b.y, c1b.z, c1b.w};
    float s0[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
    float s1[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};

    float2 kn0[4], kn1[4];
    if constexpr (HAS_KNORM) {
        uint4 knu0 = reinterpret_cast<const uint4*>(k_norm + (int64_t)l * 128)[g];
        uint4 knu1 = reinterpret_cast<const uint4*>(k_norm + (int64_t)l * 128)[g + 8];
        const __nv_bfloat162* knb0 = reinterpret_cast<const __nv_bfloat162*>(&knu0);
        const __nv_bfloat162* knb1 = reinterpret_cast<const __nv_bfloat162*>(&knu1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kn0[i] = __bfloat1622float2(knb0[i]);
            kn1[i] = __bfloat1622float2(knb1[i]);
        }
    }

    __nv_bfloat16* out_t_base = out + (int64_t)l * o_l + (int64_t)(H_off + t) * o_t;
    for (int32_t h = h0; h < kv_heads; h += 4) {
        int32_t h_off_el = h * 128;
        const uint4* k_u4 = reinterpret_cast<const uint4*>(p_base + h_off_el);
        const uint4* v_u4 = reinterpret_cast<const uint4*>(p_base + kv_dim + h_off_el);
        uint4 ku0 = k_u4[g], ku1 = k_u4[g + 8];
        uint4 vu0 = v_u4[g], vu1 = v_u4[g + 8];
        __nv_bfloat162* kb0 = reinterpret_cast<__nv_bfloat162*>(&ku0);
        __nv_bfloat162* kb1 = reinterpret_cast<__nv_bfloat162*>(&ku1);
        __nv_bfloat162* vb0 = reinterpret_cast<__nv_bfloat162*>(&vu0);
        __nv_bfloat162* vb1 = reinterpret_cast<__nv_bfloat162*>(&vu1);

        float2 kf0[4], kf1[4];
        float ksq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v0 = __bfloat1622float2(vb0[i]);
            float2 v1 = __bfloat1622float2(vb1[i]);
            float2 k0 = __bfloat1622float2(kb0[i]);
            float2 k1 = __bfloat1622float2(kb1[i]);
            if constexpr (HAS_BIAS) {
                int32_t col0 = h_off_el + g * 8 + i * 2;
                int32_t col1 = col0 + 64;
                k0.x += bias_k[(int64_t)l * kv_dim + col0]; k0.y += bias_k[(int64_t)l * kv_dim + col0 + 1];
                k1.x += bias_k[(int64_t)l * kv_dim + col1]; k1.y += bias_k[(int64_t)l * kv_dim + col1 + 1];
                v0.x += bias_v[(int64_t)l * kv_dim + col0]; v0.y += bias_v[(int64_t)l * kv_dim + col0 + 1];
                v1.x += bias_v[(int64_t)l * kv_dim + col1]; v1.y += bias_v[(int64_t)l * kv_dim + col1 + 1];
            }
            vb0[i] = __float22bfloat162_rn(make_float2(v0.x * inv_rms_h, v0.y * inv_rms_h));
            vb1[i] = __float22bfloat162_rn(make_float2(v1.x * inv_rms_h, v1.y * inv_rms_h));
            kf0[i] = __bfloat1622float2(__float22bfloat162_rn(make_float2(k0.x * inv_rms_h, k0.y * inv_rms_h)));
            kf1[i] = __bfloat1622float2(__float22bfloat162_rn(make_float2(k1.x * inv_rms_h, k1.y * inv_rms_h)));
            if constexpr (HAS_KNORM) {
                ksq += kf0[i].x * kf0[i].x + kf0[i].y * kf0[i].y + kf1[i].x * kf1[i].x + kf1[i].y * kf1[i].y;
            }
        }
        uint4* ov_u4 = reinterpret_cast<uint4*>(out_t_base + o_kv + (int64_t)h * o_h);
        ov_u4[g] = vu0;
        ov_u4[g + 8] = vu1;

        float kscale = 1.0f;
        if constexpr (HAS_KNORM) {
            unsigned mask8 = 0xFFu << (lane & 24);
            ksq += __shfl_xor_sync(mask8, ksq, 4, 8);
            ksq += __shfl_xor_sync(mask8, ksq, 2, 8);
            ksq += __shfl_xor_sync(mask8, ksq, 1, 8);
            kscale = rsqrtf(ksq * (1.0f / 128.0f) + eps_k);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 k0 = kf0[i], k1 = kf1[i];
            if constexpr (HAS_KNORM) {
                k0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(k0.x * kscale, k0.y * kscale)));
                k1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(k1.x * kscale, k1.y * kscale)));
                k0.x *= kn0[i].x; k0.y *= kn0[i].y;
                k1.x *= kn1[i].x; k1.y *= kn1[i].y;
            }
            int j = 2 * i;
            kb0[i] = __float22bfloat162_rn(make_float2(k0.x * c0[j] - k1.x * s0[j], k0.y * c0[j + 1] - k1.y * s0[j + 1]));
            kb1[i] = __float22bfloat162_rn(make_float2(k1.x * c1[j] + k0.x * s1[j], k1.y * c1[j + 1] + k0.y * s1[j + 1]));
        }
        uint4* ok_u4 = reinterpret_cast<uint4*>(out_t_base + (int64_t)h * o_h);
        ok_u4[g] = ku0;
        ok_u4[g + 8] = ku1;
    }
    SPECENC_PDL_TRIGGER();
}

void kv_epilogue_rope_store_bf16(
    torch::Tensor proj,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor k_norm,
    torch::Tensor bias_r,
    torch::Tensor bias_k,
    torch::Tensor bias_v,
    torch::Tensor perp_sq,
    torch::Tensor out,
    int64_t h_off,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t r_dim,
    int64_t target_width,
    double eps_h,
    double eps_k,
    bool has_knorm,
    bool has_bias,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(proj.device());
    TORCH_CHECK(head_dim == 128 && r_dim % 8 == 0 && proj.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    int32_t L = (int32_t)proj.size(0);
    int32_t T = (int32_t)proj.size(1);
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((T + 3) / 4, L);
    dim3 block(128);
    float inv_D = 1.0f / (float)target_width;
    const __nv_bfloat16* p_ptr = reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr());
    const float* c_ptr = cos.data_ptr<float>();
    const float* s_ptr = sin.data_ptr<float>();
    const __nv_bfloat16* kn_ptr = has_knorm ? reinterpret_cast<const __nv_bfloat16*>(k_norm.data_ptr()) : p_ptr;
    const float* br_ptr = has_bias ? bias_r.data_ptr<float>() : c_ptr;
    const float* bk_ptr = has_bias ? bias_k.data_ptr<float>() : c_ptr;
    const float* bv_ptr = has_bias ? bias_v.data_ptr<float>() : c_ptr;
    const float* ps_ptr = has_bias ? perp_sq.data_ptr<float>() : c_ptr;
    __nv_bfloat16* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    auto launch = [&](auto fn) {
        launch_maybe_pdl(
            fn, grid, block, stream, use_pdl,
            p_ptr, c_ptr, s_ptr, kn_ptr, br_ptr, bk_ptr, bv_ptr, ps_ptr, o_ptr,
            L, T, (int32_t)h_off,
            proj.stride(0), proj.stride(1),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            (int32_t)kv_heads, (int32_t)r_dim, inv_D, (float)eps_h, (float)eps_k);
    };
    if (has_knorm && has_bias) launch(kv_epilogue_rope_store_d128_kernel<true, true>);
    else if (has_knorm && !has_bias) launch(kv_epilogue_rope_store_d128_kernel<true, false>);
    else if (!has_knorm && has_bias) launch(kv_epilogue_rope_store_d128_kernel<false, true>);
    else launch(kv_epilogue_rope_store_d128_kernel<false, false>);
}

struct AlgoKey {
    int device;
    int epilogue;
    int64_t N, K, M_bucket;
    bool operator==(const AlgoKey& o) const {
        return device == o.device && epilogue == o.epilogue && N == o.N && K == o.K && M_bucket == o.M_bucket;
    }
};

struct AlgoHash {
    size_t operator()(const AlgoKey& k) const {
        size_t h = (size_t)k.device * 31u + (size_t)k.epilogue;
        h = h * 1315423911u ^ (size_t)k.N;
        h = h * 1315423911u ^ (size_t)k.K;
        h = h * 1315423911u ^ (size_t)k.M_bucket;
        return h;
    }
};

struct AuxStreams {
    cudaStream_t streams[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_done[4] = {nullptr, nullptr, nullptr, nullptr};
    void* ws[4] = {nullptr, nullptr, nullptr, nullptr};
    void* hq_buf = nullptr;
    size_t hq_bytes = 0;
    void* hs_buf = nullptr;
    size_t hs_bytes = 0;
    void* disp_buf = nullptr;
    size_t disp_bytes = 0;
    void* hb_buf = nullptr;
    size_t hb_bytes = 0;
};
static std::mutex g_lt_mu;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_lt_algos;
static std::unordered_map<int, cublasLtMatmulDesc_t> g_lt_desc_gelu;
static std::unordered_map<int, cublasLtMatmulDesc_t> g_lt_desc_none;
static thread_local std::unordered_map<int, AuxStreams> tl_lt_aux;
static constexpr size_t g_lt_ws_bytes = 32 * 1024 * 1024;

static AuxStreams& get_tl_aux(int dev) {
    auto it = tl_lt_aux.find(dev);
    if (it != tl_lt_aux.end()) return it->second;
    AuxStreams a{};
    TORCH_CHECK(cudaEventCreateWithFlags(&a.ev_start, cudaEventDisableTiming) == cudaSuccess, "cudaEventCreateWithFlags failed");
    for (int i = 0; i < 4; ++i) {
        if (i > 0) {
            TORCH_CHECK(cudaStreamCreateWithFlags(&a.streams[i], cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreateWithFlags failed");
        }
        TORCH_CHECK(cudaEventCreateWithFlags(&a.ev_done[i], cudaEventDisableTiming) == cudaSuccess, "cudaEventCreateWithFlags failed");
        TORCH_CHECK(cudaMalloc(&a.ws[i], g_lt_ws_bytes) == cudaSuccess, "cudaMalloc workspace failed");
    }
    auto res = tl_lt_aux.emplace(dev, a);
    return res.first->second;
}

static inline int64_t bucket_m(int64_t m) {
    if (m <= 256) return 256;
    int64_t p = 256;
    while ((p << 1) <= m && p < (1LL << 20)) p <<= 1;
    int64_t step = p >> 2;
    return ((m + step - 1) / step) * step;
}

static void run_cublaslt_gemm_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* a_ptr,
    const void* b_t_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    bool gelu) {
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, gelu ? 1 : 0, N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto& dmap = gelu ? g_lt_desc_gelu : g_lt_desc_none;
        auto dit = dmap.find(dev);
        if (dit == dmap.end()) {
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (gelu) {
                cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            }
            dmap[dev] = desc;
        } else {
            desc = dit->second;
        }
        auto ait = g_lt_algos.find(akey);
        if (ait != g_lt_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    cublasLtMatrixLayout_t aDesc, bDesc, cDesc;
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N);

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            b_t_ptr, aDesc,
            a_ptr, bDesc,
            &beta,
            out_ptr, cDesc,
            out_ptr, cDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        TORCH_CHECK(returned > 0, "cublasLtMatmulAlgoGetHeuristic returned 0 algorithms");
        st = cublasLtMatmul(
            handle, desc, &alpha,
            b_t_ptr, aDesc,
            a_ptr, bDesc,
            &beta,
            out_ptr, cDesc,
            out_ptr, cDesc,
            &heur.algo, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed");
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_lt_algos[akey] = heur.algo;
        }
    }
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
}

void moe_cublaslt_ffn_bf16(
    torch::Tensor z_sorted,
    torch::Tensor up_t,
    torch::Tensor down_t,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams) {
    c10::cuda::CUDAGuard device_guard(z_sorted.device());
    TORCH_CHECK(z_sorted.is_contiguous() && up_t.is_contiguous() && down_t.is_contiguous() && y_sorted.is_contiguous());
    int64_t E = up_t.size(0);
    int64_t ffn = up_t.size(1);
    int64_t d = up_t.size(2);
    TORCH_CHECK((int64_t)ends.size() == E);
    int64_t max_m = 0, prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        prev = ends[e];
    }
    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    auto h_buf = torch::empty({ns, max_m, ffn}, z_sorted.options());
    int dev = z_sorted.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    const __nv_bfloat16* z_base = reinterpret_cast<const __nv_bfloat16*>(z_sorted.data_ptr());
    const __nv_bfloat16* up_base = reinterpret_cast<const __nv_bfloat16*>(up_t.data_ptr());
    const __nv_bfloat16* dn_base = reinterpret_cast<const __nv_bfloat16*>(down_t.data_ptr());
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    __nv_bfloat16* h_base = reinterpret_cast<__nv_bfloat16*>(h_buf.data_ptr());

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }
    prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int si = (int)(e % ns);
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            void* hp = h_base + (int64_t)si * max_m * ffn;
            run_cublaslt_gemm_ptr(
                handle, st, dev, aux.ws[si],
                z_base + prev * d,
                up_base + e * ffn * d,
                hp,
                cnt, ffn, d, true);
            run_cublaslt_gemm_ptr(
                handle, st, dev, aux.ws[si],
                hp,
                dn_base + e * d * ffn,
                y_base + prev * d,
                cnt, d, ffn, false);
        }
        prev = ends[e];
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

// General vectorized uint4 RMSNorm for any width divisible by 8 (e.g. target embed_norm width=4096/5120/3840).
// 1 CTA (256 threads = 8 warps) per row.
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t width8,
    float inv_width,
    float eps) {
    SPECENC_PDL_WAIT();
    __shared__ float smem[8];
    int32_t row = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    const uint4* xp = reinterpret_cast<const uint4*>(x) + (int64_t)row * width8;
    const uint4* wp = reinterpret_cast<const uint4*>(weight);
    uint4* op = reinterpret_cast<uint4*>(out) + (int64_t)row * width8;

    float local_sq = 0.0f;
    for (int32_t i = tid; i < width8; i += 256) {
        uint4 v = xp[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(bp[j]);
            local_sq += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, off);
    }
    if (lane == 0) smem[warp] = local_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrtf(tot * inv_width + eps);
    }
    __syncthreads();
    float scale = smem[0];

    for (int32_t i = tid; i < width8; i += 256) {
        uint4 xv = xp[i];
        uint4 wv = wp[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            __nv_bfloat162 xn = __float22bfloat162_rn(make_float2(xf.x * scale, xf.y * scale));
            float2 xnf = __bfloat1622float2(xn);
            ob[j] = __float22bfloat162_rn(make_float2(xnf.x * wf.x, xnf.y * wf.y));
        }
        op[i] = ov;
    }
    SPECENC_PDL_TRIGGER();
}

void rmsnorm_bf16(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int64_t width = x.size(-1);
    TORCH_CHECK(width % 8 == 0 && x.is_contiguous() && weight.is_contiguous() && out.is_contiguous());
    int32_t rows = (int32_t)(x.numel() / width);
    if (rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        rmsnorm_bf16_kernel, dim3(rows), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        (int32_t)(width / 8), 1.0f / (float)width, (float)eps);
}

// Fuses start.expand(T, Sq, 768) + x init + Block 0 norm_self(x) + self_shift[s]:
// 1 warp per token t (8 warps/CTA -> 8 tokens/CTA), normalizes start_tok[t] ONCE and writes all Sq streams!
__global__ void expand_init_norm_d768_bf16_kernel(
    const __nv_bfloat16* __restrict__ start_tok,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_shifted,
    int32_t tokens,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t t = blockIdx.x * 8 + warp;
    if (t < tokens) {
        const uint4* tp = reinterpret_cast<const uint4*>(start_tok + (int64_t)t * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
        uint4 xv0 = tp[lane], xv1 = tp[lane + 32], xv2 = tp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(xb0[i]);
            f1[i] = __bfloat1622float2(xb1[i]);
            f2[i] = __bfloat1622float2(xb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        float2 n0[4], n1[4], n2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            n0[i] = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            n1[i] = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            n2[i] = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
        }
        for (int32_t s = 0; s < streams; ++s) {
            int64_t row = (int64_t)t * streams + s;
            uint4* oxp = reinterpret_cast<uint4*>(out_x + row * 768);
            oxp[lane] = xv0;
            oxp[lane + 32] = xv1;
            oxp[lane + 64] = xv2;

            const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
            uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
            const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
            const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
            const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
            uint4 ov0, ov1, ov2;
            __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sh0 = __bfloat1622float2(sb0[i]);
                float2 sh1 = __bfloat1622float2(sb1[i]);
                float2 sh2 = __bfloat1622float2(sb2[i]);
                ob0[i] = __float22bfloat162_rn(make_float2(n0[i].x + sh0.x, n0[i].y + sh0.y));
                ob1[i] = __float22bfloat162_rn(make_float2(n1[i].x + sh1.x, n1[i].y + sh1.y));
                ob2[i] = __float22bfloat162_rn(make_float2(n2[i].x + sh2.x, n2[i].y + sh2.y));
            }
            uint4* osp = reinterpret_cast<uint4*>(out_shifted + row * 768);
            osp[lane] = ov0;
            osp[lane + 32] = ov1;
            osp[lane + 64] = ov2;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void expand_init_norm_d768_bf16(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_shifted,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(start_tok.device());
    int32_t tokens = (int32_t)(start_tok.numel() / 768);
    if (tokens == 0) return;
    int blocks = (tokens + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        expand_init_norm_d768_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(start_tok.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_shifted.data_ptr()),
        tokens, (int32_t)streams, (float)eps);
}

__global__ void rope_tables_cuda_kernel(
    const int64_t* __restrict__ positions,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int32_t tokens,
    int32_t half_dim,
    double neg_log_theta_over_half) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)tokens * half_dim;
    if (idx < total) {
        int32_t t = (int32_t)(idx / half_dim);
        int32_t j = (int32_t)(idx - (int64_t)t * half_dim);
        double freq = exp((double)j * neg_log_theta_over_half);
        double angle = (double)positions[t] * freq;
        double s, c;
        sincos(angle, &s, &c);
        cos_out[idx] = (float)c;
        sin_out[idx] = (float)s;
    }
    SPECENC_PDL_TRIGGER();
}

void rope_tables_cuda(
    torch::Tensor positions,
    torch::Tensor cos_out,
    torch::Tensor sin_out,
    int64_t half_dim,
    double theta,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(positions.device());
    int32_t tokens = (int32_t)positions.numel();
    if (tokens == 0) return;
    int64_t total = (int64_t)tokens * half_dim;
    int blocks = (int)((total + 255) / 256);
    double neg_log = -std::log(theta) / (double)half_dim;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        rope_tables_cuda_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        positions.data_ptr<int64_t>(),
        cos_out.data_ptr<float>(),
        sin_out.data_ptr<float>(),
        tokens, (int32_t)half_dim, neg_log);
}

// 1 warp (32 threads) per row of width 768 (96 uint4s = 3 uint4s/thread).
// 8 warps = 256 threads per CTA -> 8 rows per CTA.
__global__ void preshift_rmsnorm_d768_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = row % streams;
        const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)row * 768);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);
        uint4* op = reinterpret_cast<uint4*>(out + (int64_t)row * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a0 = __bfloat1622float2(xb0[i]), b0 = __bfloat1622float2(sb0[i]);
            float2 a1 = __bfloat1622float2(xb1[i]), b1 = __bfloat1622float2(sb1[i]);
            float2 a2 = __bfloat1622float2(xb2[i]), b2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(a0.x + b0.x, a0.y + b0.y);
            f1[i] = make_float2(a1.x + b1.x, a1.y + b1.y);
            f2[i] = make_float2(a2.x + b2.x, a2.y + b2.y);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 ov0, ov1, ov2;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            ob0[i] = __float22bfloat162_rn(make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y));
            ob1[i] = __float22bfloat162_rn(make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y));
            ob2[i] = __float22bfloat162_rn(make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y));
        }
        op[lane] = ov0;
        op[lane + 32] = ov1;
        op[lane + 64] = ov2;
    }
    SPECENC_PDL_TRIGGER();
}

void preshift_rmsnorm_d768_bf16(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        preshift_rmsnorm_d768_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows, (int32_t)streams, (float)eps);
}

template <bool HAS_ADD, bool WRITE_CONTENT>
__global__ void residual_rmsnorm_shift_d768_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_shifted,
    __nv_bfloat16* __restrict__ out_content,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = row % streams;
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        uint4* osp = reinterpret_cast<uint4*>(out_shifted + (int64_t)row * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        if constexpr (HAS_ADD) {
            const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
            uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
            uint4 ux0, ux1, ux2;
            __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
            __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
            __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x0 = __bfloat1622float2(xb0[i]), d0 = __bfloat1622float2(ab0[i]);
                float2 x1 = __bfloat1622float2(xb1[i]), d1 = __bfloat1622float2(ab1[i]);
                float2 x2 = __bfloat1622float2(xb2[i]), d2 = __bfloat1622float2(ab2[i]);
                f0[i] = make_float2(x0.x + d0.x, x0.y + d0.y);
                f1[i] = make_float2(x1.x + d1.x, x1.y + d1.y);
                f2[i] = make_float2(x2.x + d2.x, x2.y + d2.y);
                uxb0[i] = __float22bfloat162_rn(f0[i]);
                uxb1[i] = __float22bfloat162_rn(f1[i]);
                uxb2[i] = __float22bfloat162_rn(f2[i]);
                f0[i] = __bfloat1622float2(uxb0[i]);
                f1[i] = __bfloat1622float2(uxb1[i]);
                f2[i] = __bfloat1622float2(uxb2[i]);
                sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                        + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                        + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
            xp[lane] = ux0;
            xp[lane + 32] = ux1;
            xp[lane + 64] = ux2;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f0[i] = __bfloat1622float2(xb0[i]);
                f1[i] = __bfloat1622float2(xb1[i]);
                f2[i] = __bfloat1622float2(xb2[i]);
                sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                        + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                        + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

        uint4 ov0, ov1, ov2;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
        uint4 cv0, cv1, cv2;
        __nv_bfloat162* cb0 = reinterpret_cast<__nv_bfloat162*>(&cv0);
        __nv_bfloat162* cb1 = reinterpret_cast<__nv_bfloat162*>(&cv1);
        __nv_bfloat162* cb2 = reinterpret_cast<__nv_bfloat162*>(&cv2);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            float2 c0 = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            float2 c1 = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            float2 c2 = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
            if constexpr (WRITE_CONTENT) {
                cb0[i] = __float22bfloat162_rn(c0);
                cb1[i] = __float22bfloat162_rn(c1);
                cb2[i] = __float22bfloat162_rn(c2);
            }
            ob0[i] = __float22bfloat162_rn(make_float2(c0.x + sh0.x, c0.y + sh0.y));
            ob1[i] = __float22bfloat162_rn(make_float2(c1.x + sh1.x, c1.y + sh1.y));
            ob2[i] = __float22bfloat162_rn(make_float2(c2.x + sh2.x, c2.y + sh2.y));
        }
        osp[lane] = ov0;
        osp[lane + 32] = ov1;
        osp[lane + 64] = ov2;
        if constexpr (WRITE_CONTENT) {
            uint4* ocp = reinterpret_cast<uint4*>(out_content + (int64_t)row * 768);
            ocp[lane] = cv0;
            ocp[lane + 32] = cv1;
            ocp[lane + 64] = cv2;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void residual_rmsnorm_shift_d768_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_shifted,
    torch::Tensor out_content,
    double eps,
    int64_t streams,
    bool has_add,
    bool write_content,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_ptr = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_ptr = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_ptr;
    const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    const __nv_bfloat16* s_ptr = reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr());
    __nv_bfloat16* os_ptr = reinterpret_cast<__nv_bfloat16*>(out_shifted.data_ptr());
    __nv_bfloat16* oc_ptr = write_content ? reinterpret_cast<__nv_bfloat16*>(out_content.data_ptr()) : os_ptr;
    auto go = [&](auto fn) {
        launch_maybe_pdl(
            fn, dim3(blocks), dim3(256), stream, use_pdl,
            x_ptr, a_ptr, w_ptr, s_ptr, os_ptr, oc_ptr,
            rows, (int32_t)streams, (float)eps);
    };
    if (has_add && write_content) go(residual_rmsnorm_shift_d768_bf16_kernel<true, true>);
    else if (has_add && !write_content) go(residual_rmsnorm_shift_d768_bf16_kernel<true, false>);
    else if (!has_add && write_content) go(residual_rmsnorm_shift_d768_bf16_kernel<false, true>);
    else go(residual_rmsnorm_shift_d768_bf16_kernel<false, false>);
}

// Fuses MoE combine (dense_plus_x + w0*y0 + w1*y1) with NEXT block's norm_self(x_new) + next_self_shift!
__global__ void moe_combine_next_norm_d768_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_shift,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_next_shifted,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = row % streams;
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];

        const uint4* y0p = reinterpret_cast<const uint4*>(y_sorted + p0 * 768);
        const uint4* y1p = reinterpret_cast<const uint4*>(y_sorted + p1 * 768);
        const uint4* dp = reinterpret_cast<const uint4*>(dense + (int64_t)row * 768);
        uint4* oxp = reinterpret_cast<uint4*>(out_x + (int64_t)row * 768);

        uint4 a0 = y0p[lane], a1 = y0p[lane + 32], a2 = y0p[lane + 64];
        uint4 b0 = y1p[lane], b1 = y1p[lane + 32], b2 = y1p[lane + 64];
        uint4 d0 = dp[lane],  d1 = dp[lane + 32],  d2 = dp[lane + 64];

        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
        const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
        const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
        const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&b2);
        const __nv_bfloat162* db0 = reinterpret_cast<const __nv_bfloat162*>(&d0);
        const __nv_bfloat162* db1 = reinterpret_cast<const __nv_bfloat162*>(&d1);
        const __nv_bfloat162* db2 = reinterpret_cast<const __nv_bfloat162*>(&d2);

        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa0 = __bfloat1622float2(ab0[i]), fb0 = __bfloat1622float2(bb0[i]), fd0 = __bfloat1622float2(db0[i]);
            float2 fa1 = __bfloat1622float2(ab1[i]), fb1 = __bfloat1622float2(bb1[i]), fd1 = __bfloat1622float2(db1[i]);
            float2 fa2 = __bfloat1622float2(ab2[i]), fb2 = __bfloat1622float2(bb2[i]), fd2 = __bfloat1622float2(db2[i]);
            uxb0[i] = __float22bfloat162_rn(make_float2(fd0.x + w0 * fa0.x + w1 * fb0.x, fd0.y + w0 * fa0.y + w1 * fb0.y));
            uxb1[i] = __float22bfloat162_rn(make_float2(fd1.x + w0 * fa1.x + w1 * fb1.x, fd1.y + w0 * fa1.y + w1 * fb1.y));
            uxb2[i] = __float22bfloat162_rn(make_float2(fd2.x + w0 * fa2.x + w1 * fb2.x, fd2.y + w0 * fa2.y + w1 * fb2.y));
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        oxp[lane] = ux0;
        oxp[lane + 32] = ux1;
        oxp[lane + 64] = ux2;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        const uint4* wp = reinterpret_cast<const uint4*>(next_norm_w);
        const uint4* sp = reinterpret_cast<const uint4*>(next_shift + (int64_t)s * 768);
        uint4* onp = reinterpret_cast<uint4*>(out_next_shifted + (int64_t)row * 768);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        uint4 ov0, ov1, ov2;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 nw0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 nw1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 nw2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            ob0[i] = __float22bfloat162_rn(make_float2(f0[i].x * scale * nw0.x + sh0.x, f0[i].y * scale * nw0.y + sh0.y));
            ob1[i] = __float22bfloat162_rn(make_float2(f1[i].x * scale * nw1.x + sh1.x, f1[i].y * scale * nw1.y + sh1.y));
            ob2[i] = __float22bfloat162_rn(make_float2(f2[i].x * scale * nw2.x + sh2.x, f2[i].y * scale * nw2.y + sh2.y));
        }
        onp[lane] = ov0;
        onp[lane + 32] = ov1;
        onp[lane + 64] = ov2;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_combine_next_norm_d768_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_next_shifted,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    int32_t rows = (int32_t)(dense.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        moe_combine_next_norm_d768_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
        inv_order.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_next_shifted.data_ptr()),
        rows, (int32_t)streams, (float)eps);
}

// Single-kernel top-2 router for E == 8 experts: softmax(logits + shift_logits), top2(logits + shift_logits + bias), renormalize.
__global__ void router_top2_e8_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ shift_logits,
    const float* __restrict__ sel_bias,
    int32_t* __restrict__ chosen_out,
    float* __restrict__ weights_out,
    int32_t rows,
    int32_t streams) {
    SPECENC_PDL_WAIT();
    int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        int32_t s = row % streams;
        uint4 lv = reinterpret_cast<const uint4*>(logits)[row];
        const __nv_bfloat162* lb = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const float* sl = shift_logits + s * 8;
        float v[8];
        float max_v = -1e30f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(lb[i]);
            v[2 * i] = f.x + sl[2 * i];
            v[2 * i + 1] = f.y + sl[2 * i + 1];
            max_v = fmaxf(max_v, fmaxf(v[2 * i], v[2 * i + 1]));
        }
        int32_t e0 = 0, e1 = 1;
        float b0 = -1e30f, b1 = -1e30f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float sc = v[e] + sel_bias[e];
            if (sc > b0) {
                b1 = b0; e1 = e0;
                b0 = sc; e0 = e;
            } else if (sc > b1) {
                b1 = sc; e1 = e;
            }
        }
        float m2 = fmaxf(v[e0], v[e1]);
        float p0 = expf(v[e0] - m2);
        float p1 = expf(v[e1] - m2);
        float inv_s = 1.0f / (p0 + p1);
        chosen_out[row * 2] = e0;
        chosen_out[row * 2 + 1] = e1;
        weights_out[row * 2] = p0 * inv_s;
        weights_out[row * 2 + 1] = p1 * inv_s;
    }
    SPECENC_PDL_TRIGGER();
}

void router_top2_bf16(
    torch::Tensor logits,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(logits.device());
    TORCH_CHECK(logits.is_contiguous() && logits.size(1) == 8 && logits.scalar_type() == at::kBFloat16);
    int32_t rows = (int32_t)logits.size(0);
    if (rows == 0) return;
    int blocks = (rows + 255) / 256;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        router_top2_e8_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        shift_logits.data_ptr<float>(),
        sel_bias.data_ptr<float>(),
        chosen_out.data_ptr<int32_t>(),
        weights_out.data_ptr<float>(),
        rows, (int32_t)streams);
}

// 5-in-1 fused FFN pre-pass for width=768, experts=8:
// x += add; content = RMSNorm(x) * norm_w; z = content + shift;
// logits = content @ router_w^T + shift_logits; chosen, weights = top2_softmax(logits, sel_bias).
// Loads router_w [8, 768] (12 KB) once into SMEM per CTA of 32 rows (8 warps x 4 rows/warp).
__global__ void residual_rmsnorm_shift_router_d768_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ router_w,
    const float* __restrict__ shift_logits,
    const float* __restrict__ sel_bias,
    __nv_bfloat16* __restrict__ out_z,
    int32_t* __restrict__ chosen_out,
    float* __restrict__ weights_out,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_rw[8 * 96];  // 12 KB
    __shared__ uint4 smem_nw[96];      // 1.5 KB
    __shared__ float smem_bias[8];

    int32_t tid = threadIdx.x;
    const uint4* rw_g = reinterpret_cast<const uint4*>(router_w);
    #pragma unroll
    for (int i = tid; i < 8 * 96; i += 256) {
        smem_rw[i] = rw_g[i];
    }
    if (tid < 96) {
        smem_nw[tid] = reinterpret_cast<const uint4*>(norm_w)[tid];
    }
    if (tid < 8) {
        smem_bias[tid] = sel_bias[tid];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    uint4 wv0 = smem_nw[lane], wv1 = smem_nw[lane + 32], wv2 = smem_nw[lane + 64];
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
    float2 wf0[4], wf1[4], wf2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf0[i] = __bfloat1622float2(wb0[i]);
        wf1[i] = __bfloat1622float2(wb1[i]);
        wf2[i] = __bfloat1622float2(wb2[i]);
    }

    int32_t base_row = blockIdx.x * 32 + warp * 4;
    for (int32_t r = 0; r < 4; ++r) {
        int32_t row = base_row + r;
        if (row >= rows) break;
        int32_t s = row % streams;
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        uint4* ozp = reinterpret_cast<uint4*>(out_z + (int64_t)row * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 x0 = __bfloat1622float2(xb0[i]), d0 = __bfloat1622float2(ab0[i]);
            float2 x1 = __bfloat1622float2(xb1[i]), d1 = __bfloat1622float2(ab1[i]);
            float2 x2 = __bfloat1622float2(xb2[i]), d2 = __bfloat1622float2(ab2[i]);
            uxb0[i] = __float22bfloat162_rn(make_float2(x0.x + d0.x, x0.y + d0.y));
            uxb1[i] = __float22bfloat162_rn(make_float2(x1.x + d1.x, x1.y + d1.y));
            uxb2[i] = __float22bfloat162_rn(make_float2(x2.x + d2.x, x2.y + d2.y));
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        xp[lane] = ux0;
        xp[lane + 32] = ux1;
        xp[lane + 64] = ux2;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);

        // Compute content in registers (rounded to bf16->fp32) & write z = content + shift
        float2 c0[4], c1[4], c2[4];
        uint4 zv0, zv1, zv2;
        __nv_bfloat162* zb0 = reinterpret_cast<__nv_bfloat162*>(&zv0);
        __nv_bfloat162* zb1 = reinterpret_cast<__nv_bfloat162*>(&zv1);
        __nv_bfloat162* zb2 = reinterpret_cast<__nv_bfloat162*>(&zv2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 sh0 = __bfloat1622float2(sb0[i]);
            float2 sh1 = __bfloat1622float2(sb1[i]);
            float2 sh2 = __bfloat1622float2(sb2[i]);
            c0[i] = make_float2(f0[i].x * scale * wf0[i].x, f0[i].y * scale * wf0[i].y);
            c1[i] = make_float2(f1[i].x * scale * wf1[i].x, f1[i].y * scale * wf1[i].y);
            c2[i] = make_float2(f2[i].x * scale * wf2[i].x, f2[i].y * scale * wf2[i].y);
            zb0[i] = __float22bfloat162_rn(make_float2(c0[i].x + sh0.x, c0[i].y + sh0.y));
            zb1[i] = __float22bfloat162_rn(make_float2(c1[i].x + sh1.x, c1[i].y + sh1.y));
            zb2[i] = __float22bfloat162_rn(make_float2(c2[i].x + sh2.x, c2[i].y + sh2.y));
        }
        ozp[lane] = zv0;
        ozp[lane + 32] = zv1;
        ozp[lane + 64] = zv2;

        // Compute all 8 router logits directly from content in registers + smem_rw!
        float lg[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint4 r0 = smem_rw[e * 96 + lane];
            uint4 r1 = smem_rw[e * 96 + lane + 32];
            uint4 r2 = smem_rw[e * 96 + lane + 64];
            const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 w0 = __bfloat1622float2(rb0[i]);
                float2 w1 = __bfloat1622float2(rb1[i]);
                float2 w2 = __bfloat1622float2(rb2[i]);
                dot += c0[i].x * w0.x + c0[i].y * w0.y
                     + c1[i].x * w1.x + c1[i].y * w1.y
                     + c2[i].x * w2.x + c2[i].y * w2.y;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, off);
            }
            lg[e] = dot;
        }
        if (lane == 0) {
            const float* sl = shift_logits + s * 8;
            int32_t e0 = 0, e1 = 1;
            float b0 = -1e30f, b1 = -1e30f;
            float v[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = lg[e] + sl[e];
                float sc = v[e] + smem_bias[e];
                if (sc > b0) {
                    b1 = b0; e1 = e0;
                    b0 = sc; e0 = e;
                } else if (sc > b1) {
                    b1 = sc; e1 = e;
                }
            }
            float m2 = fmaxf(v[e0], v[e1]);
            float p0 = expf(v[e0] - m2);
            float p1 = expf(v[e1] - m2);
            float inv_s = 1.0f / (p0 + p1);
            chosen_out[row * 2] = e0;
            chosen_out[row * 2 + 1] = e1;
            weights_out[row * 2] = p0 * inv_s;
            weights_out[row * 2 + 1] = p1 * inv_s;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void residual_rmsnorm_shift_router_d768_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 31) / 32;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        residual_rmsnorm_shift_router_d768_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(router_w.data_ptr()),
        shift_logits.data_ptr<float>(),
        sel_bias.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_z.data_ptr()),
        chosen_out.data_ptr<int32_t>(),
        weights_out.data_ptr<float>(),
        rows, (int32_t)streams, (float)eps);
}

torch::Tensor cublaslt_gemm_gelu(torch::Tensor a, torch::Tensor b_t) {
    c10::cuda::CUDAGuard device_guard(a.device());
    TORCH_CHECK(a.is_contiguous() && b_t.is_contiguous());
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b_t.scalar_type() == at::kBFloat16);
    int64_t M = a.size(0), K = a.size(1), N = b_t.size(0);
    auto out = torch::empty({M, N}, a.options());
    if (M == 0 || N == 0) return out;
    int dev = a.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    run_cublaslt_gemm_ptr(
        handle, stream, dev, aux.ws[0],
        a.data_ptr(), b_t.data_ptr(), out.data_ptr(),
        M, N, K, true);
    return out;
}

#if CUDART_VERSION >= 12080

__device__ __forceinline__ uint8_t cvt_f32x2_to_fp4x2(float a, float b) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000)
    unsigned short out;
    asm("{ .reg .b8 tmp;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
        "  mov.b16 %0, {tmp, 0}; }\n"
        : "=h"(out) : "f"(a), "f"(b));
    return (uint8_t)out;
#else
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
#endif
}

__device__ __forceinline__ int64_t nvfp4_sf_offset(int64_t r, int64_t c, int64_t n_col_blocks) {
    int64_t rb = r >> 7;
    int64_t cb = c >> 2;
    int64_t r_in = r & 127;
    int64_t c_in = c & 3;
    return ((rb * n_col_blocks + cb) << 9) + ((r_in & 31) << 4) + ((r_in >> 5) << 2) + c_in;
}

// Helper: warp-cooperatively quantize 16-element blocks held across pairs of lanes (lane0=elem0..7, lane1=elem8..15)
// where each thread holds 4 float2s (8 consecutive elements for one 8-element half of a 16-element block).
// Even lanes (lane & 1 == 0) own elems 0..7; odd lanes (lane & 1 == 1) own elems 8..15.
// For d=768: 32 lanes * 8 = 256 elems per pass, 3 passes (k_off = 0, 256, 512) -> 48 blocks (c = 0..47, n_col_blocks = 12).
__device__ __forceinline__ void warp_store_sf3_u32(
    uint8_t* s_out, int64_t row, int32_t lane, uint8_t sf0, uint8_t sf1, uint8_t sf2) {
    uint32_t b0_0 = (uint32_t)sf0;
    uint32_t b0_1 = __shfl_down_sync(0xffffffff, b0_0, 2);
    uint32_t b0_2 = __shfl_down_sync(0xffffffff, b0_0, 4);
    uint32_t b0_3 = __shfl_down_sync(0xffffffff, b0_0, 6);
    uint32_t b1_0 = (uint32_t)sf1;
    uint32_t b1_1 = __shfl_down_sync(0xffffffff, b1_0, 2);
    uint32_t b1_2 = __shfl_down_sync(0xffffffff, b1_0, 4);
    uint32_t b1_3 = __shfl_down_sync(0xffffffff, b1_0, 6);
    uint32_t b2_0 = (uint32_t)sf2;
    uint32_t b2_1 = __shfl_down_sync(0xffffffff, b2_0, 2);
    uint32_t b2_2 = __shfl_down_sync(0xffffffff, b2_0, 4);
    uint32_t b2_3 = __shfl_down_sync(0xffffffff, b2_0, 6);
    if ((lane & 7) == 0) {
        int32_t c4 = lane >> 1;
        *reinterpret_cast<uint32_t*>(s_out + nvfp4_sf_offset(row, c4, 12)) = b0_0 | (b0_1 << 8) | (b0_2 << 16) | (b0_3 << 24);
        *reinterpret_cast<uint32_t*>(s_out + nvfp4_sf_offset(row, c4 + 16, 12)) = b1_0 | (b1_1 << 8) | (b1_2 << 16) | (b1_3 << 24);
        *reinterpret_cast<uint32_t*>(s_out + nvfp4_sf_offset(row, c4 + 32, 12)) = b2_0 | (b2_1 << 8) | (b2_2 << 16) | (b2_3 << 24);
    }
}

__device__ __forceinline__ void warp_quant_8_to_fp4(
    const float2 f[4],
    float inv_global_scale,
    uint32_t& packed4_out,
    uint8_t& sf_byte_out) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
    }
    float partner = __shfl_xor_sync(0xffffffff, amax, 1);
    amax = fmaxf(amax, partner);
    float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_global_scale, 448.0f);
    __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(raw_sf);
    float sf_f = (float)sf8;
    float inv_s = (sf_f > 0.0f) ? (inv_global_scale / sf_f) : 0.0f;
    uint8_t p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = cvt_f32x2_to_fp4x2(f[i].x * inv_s, f[i].y * inv_s);
    }
    packed4_out = *reinterpret_cast<const uint32_t*>(p);
    sf_byte_out = *reinterpret_cast<const uint8_t*>(&sf8);
}

// Zeroes tail scale rows [M, round_up(M, 128)) for n_col_blocks * 4 columns.
__global__ void nvfp4_zero_sf_tail_kernel(
    uint8_t* __restrict__ s_out,
    int64_t M,
    int64_t M_pad,
    int32_t n_col_blocks) {
    int32_t K16_pad = n_col_blocks * 4;
    int64_t tail_rows = M_pad - M;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = tail_rows * K16_pad;
    if (idx < total) {
        int64_t r = M + idx / K16_pad;
        int32_t c = (int32_t)(idx % K16_pad);
        s_out[nvfp4_sf_offset(r, c, n_col_blocks)] = 0;
    }
}

static inline void zero_sf_tail(uint8_t* s_out, int64_t M, int32_t n_col_blocks, cudaStream_t stream) {
    int64_t M_pad = ((M + 127) / 128) * 128;
    if (M_pad > M) {
        int64_t total = (M_pad - M) * (int64_t)(n_col_blocks * 4);
        int blocks = (int)((total + 255) / 256);
        nvfp4_zero_sf_tail_kernel<<<blocks, 256, 0, stream>>>(s_out, M, M_pad, n_col_blocks);
    }
}

// 1D coalesced preshift + RMSNorm + NVFP4 quantize for d=768 (1 warp per row, 8 rows/CTA, 100% coalesced global loads/stores).
__global__ void nvfp4_preshift_rmsnorm_quant_d768_1d_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_q[8][24];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = row % streams;
        const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)row * 768);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a0 = __bfloat1622float2(xb0[i]), b0 = __bfloat1622float2(sb0[i]);
            float2 a1 = __bfloat1622float2(xb1[i]), b1 = __bfloat1622float2(sb1[i]);
            float2 a2 = __bfloat1622float2(xb2[i]), b2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(a0.x + b0.x, a0.y + b0.y);
            f1[i] = make_float2(a1.x + b1.x, a1.y + b1.y);
            f2[i] = make_float2(a2.x + b2.x, a2.y + b2.y);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            f0[i].x *= scale * w0.x; f0[i].y *= scale * w0.y;
            f1[i].x *= scale * w1.x; f1[i].y *= scale * w1.y;
            f2[i].x *= scale * w2.x; f2[i].y *= scale * w2.y;
        }
        uint32_t q0, q1, q2;
        uint8_t sf0, sf1, sf2;
        warp_quant_8_to_fp4(f0, inv_global_scale, q0, sf0);
        warp_quant_8_to_fp4(f1, inv_global_scale, q1, sf1);
        warp_quant_8_to_fp4(f2, inv_global_scale, q2, sf2);

        uint32_t* sq = reinterpret_cast<uint32_t*>(smem_q[warp]);
        sq[lane] = q0;
        sq[lane + 32] = q1;
        sq[lane + 64] = q2;
        __syncwarp();
        if (lane < 24) {
            reinterpret_cast<uint4*>(q_out + (int64_t)row * 384)[lane] = smem_q[warp][lane];
        }
        warp_store_sf3_u32(s_out, row, lane, sf0, sf1, sf2);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_preshift_rmsnorm_quant_d768(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_preshift_rmsnorm_quant_d768_1d_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        rows, (int32_t)streams, (float)eps, (float)inv_global_scale);
    zero_sf_tail(reinterpret_cast<uint8_t*>(s_out.data_ptr()), rows, 12, stream);
}

template <bool HAS_ADD>
__global__ void nvfp4_residual_rmsnorm_shift_quant_d768_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_q[8][24];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = row % streams;
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        if constexpr (HAS_ADD) {
            const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
            uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
            uint4 ux0, ux1, ux2;
            __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
            __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
            __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x0 = __bfloat1622float2(xb0[i]), d0 = __bfloat1622float2(ab0[i]);
                float2 x1 = __bfloat1622float2(xb1[i]), d1 = __bfloat1622float2(ab1[i]);
                float2 x2 = __bfloat1622float2(xb2[i]), d2 = __bfloat1622float2(ab2[i]);
                uxb0[i] = __float22bfloat162_rn(make_float2(x0.x + d0.x, x0.y + d0.y));
                uxb1[i] = __float22bfloat162_rn(make_float2(x1.x + d1.x, x1.y + d1.y));
                uxb2[i] = __float22bfloat162_rn(make_float2(x2.x + d2.x, x2.y + d2.y));
                f0[i] = __bfloat1622float2(uxb0[i]);
                f1[i] = __bfloat1622float2(uxb1[i]);
                f2[i] = __bfloat1622float2(uxb2[i]);
                sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                        + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                        + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
            xp[lane] = ux0; xp[lane + 32] = ux1; xp[lane + 64] = ux2;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f0[i] = __bfloat1622float2(xb0[i]);
                f1[i] = __bfloat1622float2(xb1[i]);
                f2[i] = __bfloat1622float2(xb2[i]);
                sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                        + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                        + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(f0[i].x * scale * w0.x + sh0.x, f0[i].y * scale * w0.y + sh0.y);
            f1[i] = make_float2(f1[i].x * scale * w1.x + sh1.x, f1[i].y * scale * w1.y + sh1.y);
            f2[i] = make_float2(f2[i].x * scale * w2.x + sh2.x, f2[i].y * scale * w2.y + sh2.y);
        }
        uint32_t q0, q1, q2;
        uint8_t sf0, sf1, sf2;
        warp_quant_8_to_fp4(f0, inv_global_scale, q0, sf0);
        warp_quant_8_to_fp4(f1, inv_global_scale, q1, sf1);
        warp_quant_8_to_fp4(f2, inv_global_scale, q2, sf2);

        uint32_t* sq = reinterpret_cast<uint32_t*>(smem_q[warp]);
        sq[lane] = q0; sq[lane + 32] = q1; sq[lane + 64] = q2;
        __syncwarp();
        if (lane < 24) {
            reinterpret_cast<uint4*>(q_out + (int64_t)row * 384)[lane] = smem_q[warp][lane];
        }
        warp_store_sf3_u32(s_out, row, lane, sf0, sf1, sf2);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_residual_rmsnorm_shift_quant_d768(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    int64_t streams,
    bool has_add,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_ptr = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_ptr = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_ptr;
    auto go = [&](auto fn) {
        launch_maybe_pdl(
            fn, dim3(blocks), dim3(256), stream, use_pdl,
            x_ptr, a_ptr,
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<uint8_t*>(q_out.data_ptr()),
            reinterpret_cast<uint8_t*>(s_out.data_ptr()),
            rows, (int32_t)streams, (float)eps, (float)inv_global_scale);
    };
    if (has_add) go(nvfp4_residual_rmsnorm_shift_quant_d768_kernel<true>);
    else go(nvfp4_residual_rmsnorm_shift_quant_d768_kernel<false>);
    zero_sf_tail(reinterpret_cast<uint8_t*>(s_out.data_ptr()), rows, 12, stream);
}

__global__ void nvfp4_expand_init_norm_quant_d768_kernel(
    const __nv_bfloat16* __restrict__ start_tok,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int32_t tokens,
    int32_t streams,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t t = blockIdx.x * 8 + warp;
    if (t < tokens) {
        const uint4* tp = reinterpret_cast<const uint4*>(start_tok + (int64_t)t * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
        uint4 xv0 = tp[lane], xv1 = tp[lane + 32], xv2 = tp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(xb0[i]);
            f1[i] = __bfloat1622float2(xb1[i]);
            f2[i] = __bfloat1622float2(xb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        float2 n0[4], n1[4], n2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            n0[i] = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            n1[i] = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            n2[i] = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
        }
        for (int32_t s = 0; s < streams; ++s) {
            int64_t row = (int64_t)t * streams + s;
            uint4* oxp = reinterpret_cast<uint4*>(out_x + row * 768);
            oxp[lane] = xv0; oxp[lane + 32] = xv1; oxp[lane + 64] = xv2;

            const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
            uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
            const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
            const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
            const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
            float2 o0[4], o1[4], o2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sh0 = __bfloat1622float2(sb0[i]);
                float2 sh1 = __bfloat1622float2(sb1[i]);
                float2 sh2 = __bfloat1622float2(sb2[i]);
                o0[i] = make_float2(n0[i].x + sh0.x, n0[i].y + sh0.y);
                o1[i] = make_float2(n1[i].x + sh1.x, n1[i].y + sh1.y);
                o2[i] = make_float2(n2[i].x + sh2.x, n2[i].y + sh2.y);
            }
            uint32_t q0, q1, q2;
            uint8_t sf0, sf1, sf2;
            warp_quant_8_to_fp4(o0, inv_global_scale, q0, sf0);
            warp_quant_8_to_fp4(o1, inv_global_scale, q1, sf1);
            warp_quant_8_to_fp4(o2, inv_global_scale, q2, sf2);
            uint32_t* qp = reinterpret_cast<uint32_t*>(q_out + row * 384);
            qp[lane] = q0; qp[lane + 32] = q1; qp[lane + 64] = q2;
            warp_store_sf3_u32(s_out, row, lane, sf0, sf1, sf2);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_expand_init_norm_quant_d768(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(start_tok.device());
    int32_t tokens = (int32_t)(start_tok.numel() / 768);
    if (tokens == 0) return;
    int blocks = (tokens + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_expand_init_norm_quant_d768_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(start_tok.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        tokens, (int32_t)streams, (float)eps, (float)inv_global_scale);
    zero_sf_tail(reinterpret_cast<uint8_t*>(s_out.data_ptr()), (int64_t)tokens * streams, 12, stream);
}

// 6-in-1 fused FFN pre-pass: x += add; content = RMSNorm(x)*w; z = content + shift;
// quantize z directly to NVFP4 (out_z_q [rows, 384] + swizzled out_z_s for dense_up + linear out_z_s_linear [rows, 48] for MoE gather);
// AND compute top-2 router from content in registers!
template <bool HAS_ADD>
__global__ void nvfp4_residual_rmsnorm_shift_router_quant_d768_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ router_w,
    const float* __restrict__ shift_logits,
    const float* __restrict__ sel_bias,
    uint8_t* __restrict__ out_z_q,
    uint8_t* __restrict__ out_z_s,
    uint8_t* __restrict__ out_z_s_linear,
    int32_t* __restrict__ chosen_out,
    float* __restrict__ weights_out,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_rw[8 * 96];
    __shared__ uint4 smem_nw[96];
    __shared__ float smem_bias[8];

    int32_t tid = threadIdx.x;
    const uint4* rw_g = reinterpret_cast<const uint4*>(router_w);
    #pragma unroll
    for (int i = tid; i < 8 * 96; i += 256) {
        smem_rw[i] = rw_g[i];
    }
    if (tid < 96) smem_nw[tid] = reinterpret_cast<const uint4*>(norm_w)[tid];
    if (tid < 8) smem_bias[tid] = sel_bias[tid];
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row >= rows) {
        SPECENC_PDL_TRIGGER();
        return;
    }

    uint4 wv0 = smem_nw[lane], wv1 = smem_nw[lane + 32], wv2 = smem_nw[lane + 64];
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
    float2 wf0[4], wf1[4], wf2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf0[i] = __bfloat1622float2(wb0[i]);
        wf1[i] = __bfloat1622float2(wb1[i]);
        wf2[i] = __bfloat1622float2(wb2[i]);
    }

    int32_t s = (streams == 8) ? (row & 7) : (row % streams);
    uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
    const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);

    uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
    uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
    const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
    const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

    float2 f0[4], f1[4], f2[4];
    float sum_sq = 0.0f;
    if constexpr (HAS_ADD) {
        const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
        uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 x0 = __bfloat1622float2(xb0[i]), d0 = __bfloat1622float2(ab0[i]);
            float2 x1 = __bfloat1622float2(xb1[i]), d1 = __bfloat1622float2(ab1[i]);
            float2 x2 = __bfloat1622float2(xb2[i]), d2 = __bfloat1622float2(ab2[i]);
            uxb0[i] = __float22bfloat162_rn(make_float2(x0.x + d0.x, x0.y + d0.y));
            uxb1[i] = __float22bfloat162_rn(make_float2(x1.x + d1.x, x1.y + d1.y));
            uxb2[i] = __float22bfloat162_rn(make_float2(x2.x + d2.x, x2.y + d2.y));
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        xp[lane] = ux0; xp[lane + 32] = ux1; xp[lane + 64] = ux2;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(xb0[i]);
            f1[i] = __bfloat1622float2(xb1[i]);
            f2[i] = __bfloat1622float2(xb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
    }
    float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);

    __nv_bfloat162 cb0[4], cb1[4], cb2[4];
    float2 z0[4], z1[4], z2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 sh0 = __bfloat1622float2(sb0[i]);
        float2 sh1 = __bfloat1622float2(sb1[i]);
        float2 sh2 = __bfloat1622float2(sb2[i]);
        float2 c0 = make_float2(f0[i].x * scale * wf0[i].x, f0[i].y * scale * wf0[i].y);
        float2 c1 = make_float2(f1[i].x * scale * wf1[i].x, f1[i].y * scale * wf1[i].y);
        float2 c2 = make_float2(f2[i].x * scale * wf2[i].x, f2[i].y * scale * wf2[i].y);
        cb0[i] = __float22bfloat162_rn(c0);
        cb1[i] = __float22bfloat162_rn(c1);
        cb2[i] = __float22bfloat162_rn(c2);
        z0[i] = make_float2(c0.x + sh0.x, c0.y + sh0.y);
        z1[i] = make_float2(c1.x + sh1.x, c1.y + sh1.y);
        z2[i] = make_float2(c2.x + sh2.x, c2.y + sh2.y);
    }
    uint32_t q0, q1, q2;
    uint8_t sf0, sf1, sf2;
    warp_quant_8_to_fp4(z0, inv_global_scale, q0, sf0);
    warp_quant_8_to_fp4(z1, inv_global_scale, q1, sf1);
    warp_quant_8_to_fp4(z2, inv_global_scale, q2, sf2);

    uint32_t* qp = reinterpret_cast<uint32_t*>(out_z_q + (int64_t)row * 384);
    qp[lane] = q0; qp[lane + 32] = q1; qp[lane + 64] = q2;
    {
        uint32_t b0_0 = (uint32_t)sf0;
        uint32_t b0_1 = __shfl_down_sync(0xffffffff, b0_0, 2);
        uint32_t b0_2 = __shfl_down_sync(0xffffffff, b0_0, 4);
        uint32_t b0_3 = __shfl_down_sync(0xffffffff, b0_0, 6);
        uint32_t b1_0 = (uint32_t)sf1;
        uint32_t b1_1 = __shfl_down_sync(0xffffffff, b1_0, 2);
        uint32_t b1_2 = __shfl_down_sync(0xffffffff, b1_0, 4);
        uint32_t b1_3 = __shfl_down_sync(0xffffffff, b1_0, 6);
        uint32_t b2_0 = (uint32_t)sf2;
        uint32_t b2_1 = __shfl_down_sync(0xffffffff, b2_0, 2);
        uint32_t b2_2 = __shfl_down_sync(0xffffffff, b2_0, 4);
        uint32_t b2_3 = __shfl_down_sync(0xffffffff, b2_0, 6);
        if ((lane & 7) == 0) {
            int32_t c4 = lane >> 1;
            uint32_t p0 = b0_0 | (b0_1 << 8) | (b0_2 << 16) | (b0_3 << 24);
            uint32_t p1 = b1_0 | (b1_1 << 8) | (b1_2 << 16) | (b1_3 << 24);
            uint32_t p2 = b2_0 | (b2_1 << 8) | (b2_2 << 16) | (b2_3 << 24);
            *reinterpret_cast<uint32_t*>(out_z_s + nvfp4_sf_offset(row, c4, 12)) = p0;
            *reinterpret_cast<uint32_t*>(out_z_s + nvfp4_sf_offset(row, c4 + 16, 12)) = p1;
            *reinterpret_cast<uint32_t*>(out_z_s + nvfp4_sf_offset(row, c4 + 32, 12)) = p2;
            uint32_t* slp4 = reinterpret_cast<uint32_t*>(out_z_s_linear + (int64_t)row * 48);
            int32_t idx4 = lane >> 3;
            slp4[idx4] = p0;
            slp4[idx4 + 4] = p1;
            slp4[idx4 + 8] = p2;
        }
    }

    float lg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint4 r0 = smem_rw[e * 96 + lane];
        uint4 r1 = smem_rw[e * 96 + lane + 32];
        uint4 r2 = smem_rw[e * 96 + lane + 64];
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        __nv_bfloat162 acc = __hmul2(cb0[0], rb0[0]);
        acc = __hfma2(cb1[0], rb1[0], acc);
        acc = __hfma2(cb2[0], rb2[0], acc);
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            acc = __hfma2(cb0[i], rb0[i], acc);
            acc = __hfma2(cb1[i], rb1[i], acc);
            acc = __hfma2(cb2[i], rb2[i], acc);
        }
        float2 af = __bfloat1622float2(acc);
        float dot = af.x + af.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        lg[e] = dot;
    }
    if (lane == 0) {
        const float* sl = shift_logits + s * 8;
        int32_t e0 = 0, e1 = 1;
        float b0 = -1e30f, b1 = -1e30f;
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = lg[e] + sl[e];
            float sc = v[e] + smem_bias[e];
            if (sc > b0) {
                b1 = b0; e1 = e0;
                b0 = sc; e0 = e;
            } else if (sc > b1) {
                b1 = sc; e1 = e;
            }
        }
        float m2 = fmaxf(v[e0], v[e1]);
        float p0 = expf(v[e0] - m2);
        float p1 = expf(v[e1] - m2);
        float inv_s = 1.0f / (p0 + p1);
        chosen_out[row * 2] = e0;
        chosen_out[row * 2 + 1] = e1;
        weights_out[row * 2] = p0 * inv_s;
        weights_out[row * 2 + 1] = p1 * inv_s;
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_residual_rmsnorm_shift_router_quant_d768(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z_q,
    torch::Tensor out_z_s,
    torch::Tensor out_z_s_linear,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool has_add,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_p = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_p = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_p;
    auto go = [&](auto fn) {
        launch_maybe_pdl(
            fn, dim3(blocks), dim3(256), stream, use_pdl,
            x_p, a_p,
            reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(router_w.data_ptr()),
            shift_logits.data_ptr<float>(),
            sel_bias.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_z_q.data_ptr()),
            reinterpret_cast<uint8_t*>(out_z_s.data_ptr()),
            reinterpret_cast<uint8_t*>(out_z_s_linear.data_ptr()),
            chosen_out.data_ptr<int32_t>(),
            weights_out.data_ptr<float>(),
            rows, (int32_t)streams, (float)eps, (float)inv_global_scale);
    };
    if (has_add) go(nvfp4_residual_rmsnorm_shift_router_quant_d768_kernel<true>);
    else go(nvfp4_residual_rmsnorm_shift_router_quant_d768_kernel<false>);
    zero_sf_tail(reinterpret_cast<uint8_t*>(out_z_s.data_ptr()), rows, 12, stream);
}

// Ultra-fast packed gather for already-quantized z_q [rows, 384] + z_s_linear [rows, 48]!
// 1 warp per row (384 bytes = 24 uint4s, 48 scale bytes = 12 uint32s -> 4x less HBM traffic & zero re-quant!).
__global__ void nvfp4_moe_gather_packed_d768_kernel(
    const uint8_t* __restrict__ z_q,
    const uint8_t* __restrict__ z_s_linear,
    const int32_t* __restrict__ order,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int64_t start_row,
    int64_t cnt_rows,
    int64_t cnt_pad,
    int64_t sf_byte_off,
    int32_t top_k) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int64_t r_loc = (int64_t)blockIdx.x * 8 + warp;
    if (r_loc < cnt_pad) {
        if (r_loc < cnt_rows) {
            int64_t pos = start_row + r_loc;
            int64_t src_row = (int64_t)(order[pos] / top_k);
            if (lane < 24) {
                reinterpret_cast<uint4*>(q_out + pos * 384)[lane] =
                    reinterpret_cast<const uint4*>(z_q + src_row * 384)[lane];
            }
            const uint32_t* sl = reinterpret_cast<const uint32_t*>(z_s_linear + src_row * 48);
            if (lane < 12) {
                // 4 consecutive scale columns c = lane*4 .. lane*4+3 land in 4 consecutive bytes in swizzled layout!
                int64_t off = sf_byte_off + nvfp4_sf_offset(r_loc, lane * 4, 12);
                *reinterpret_cast<uint32_t*>(s_out + off) = sl[lane];
            }
        } else if (lane < 12) {
            int64_t off = sf_byte_off + nvfp4_sf_offset(r_loc, lane * 4, 12);
            *reinterpret_cast<uint32_t*>(s_out + off) = 0u;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_gather_packed_d768(
    torch::Tensor z_q,
    torch::Tensor z_s_linear,
    torch::Tensor order,
    torch::Tensor q_out,
    torch::Tensor s_out,
    std::vector<int64_t> ends,
    int64_t top_k,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t prev = 0;
    int64_t sf_off = 0;
    for (size_t e = 0; e < ends.size(); ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int64_t rb = (cnt + 127) / 128;
            int64_t cnt_pad = rb * 128;
            int blocks = (int)((cnt_pad + 7) / 8);
            launch_maybe_pdl(
                nvfp4_moe_gather_packed_d768_kernel, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<const uint8_t*>(z_q.data_ptr()),
                reinterpret_cast<const uint8_t*>(z_s_linear.data_ptr()),
                order.data_ptr<int32_t>(),
                reinterpret_cast<uint8_t*>(q_out.data_ptr()),
                reinterpret_cast<uint8_t*>(s_out.data_ptr()),
                prev, cnt, cnt_pad, sf_off, (int32_t)top_k);
            sf_off += rb * 12 * 512;
        }
        prev = ends[e];
    }
}

__global__ void nvfp4_moe_gather_packed_device_d768_kernel(
    const uint8_t* __restrict__ z_q,
    const uint8_t* __restrict__ z_s_linear,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ offs,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int32_t top_k) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_start[8];
    __shared__ int32_t s_cnt[8];
    __shared__ int32_t s_pad_start[8];
    __shared__ int32_t s_pad_end[8];
    __shared__ int64_t s_sf_off[8];

    if (threadIdx.x == 0) {
        int32_t prev = 0;
        int32_t pad_run = 0;
        int64_t sf_run = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int32_t end_e = offs[e];
            int32_t cnt = end_e - prev;
            int32_t rb = (cnt > 0) ? ((cnt + 127) >> 7) : 0;
            int32_t pad = rb << 7;
            s_start[e] = prev;
            s_cnt[e] = cnt;
            s_pad_start[e] = pad_run;
            pad_run += pad;
            s_pad_end[e] = pad_run;
            s_sf_off[e] = sf_run;
            sf_run += (int64_t)rb * (12 * 512);
            prev = end_e;
        }
    }
    __syncthreads();

    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t g_pad = blockIdx.x * 8 + warp;
    if (g_pad >= s_pad_end[7]) {
        SPECENC_PDL_TRIGGER();
        return;
    }

    int32_t e = 0;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        if (g_pad >= s_pad_end[j]) e = j + 1;
    }
    int32_t r_loc = g_pad - s_pad_start[e];
    int64_t sf_base = s_sf_off[e];
    if (r_loc < s_cnt[e]) {
        int64_t pos = (int64_t)s_start[e] + r_loc;
        int64_t src_row = (int64_t)(order[pos] / top_k);
        if (lane < 24) {
            reinterpret_cast<uint4*>(q_out + pos * 384)[lane] =
                reinterpret_cast<const uint4*>(z_q + src_row * 384)[lane];
        }
        const uint32_t* sl = reinterpret_cast<const uint32_t*>(z_s_linear + src_row * 48);
        if (lane < 12) {
            int64_t off = sf_base + nvfp4_sf_offset(r_loc, lane * 4, 12);
            *reinterpret_cast<uint32_t*>(s_out + off) = sl[lane];
        }
    } else if (lane < 12) {
        int64_t off = sf_base + nvfp4_sf_offset(r_loc, lane * 4, 12);
        *reinterpret_cast<uint32_t*>(s_out + off) = 0u;
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_gather_packed_device_d768(
    torch::Tensor z_q,
    torch::Tensor z_s_linear,
    torch::Tensor order,
    torch::Tensor offs,
    torch::Tensor q_out,
    torch::Tensor s_out,
    int64_t top_k,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t total_rows = order.numel();
    if (total_rows == 0) return;
    int64_t max_pad_rows = total_rows + 8 * 128;
    int blocks = (int)((max_pad_rows + 7) / 8);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_moe_gather_packed_device_d768_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const uint8_t*>(z_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(z_s_linear.data_ptr()),
        order.data_ptr<int32_t>(),
        offs.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        (int32_t)top_k);
}

// Fuses MoE combine (x + dense + w0*y0 + w1*y1) with next block norm_self + shift + NVFP4 quantize!
// Allows dense_dn GEMM to run with beta=0 (18% faster on Blackwell NVFP4) instead of beta=1!
__global__ void nvfp4_moe_combine_next_norm_quant_d768_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_shift,
    __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_q[8][24];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = row % streams;
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];

        const uint4* y0p = reinterpret_cast<const uint4*>(y_sorted + p0 * 768);
        const uint4* y1p = reinterpret_cast<const uint4*>(y_sorted + p1 * 768);
        const uint4* dp = reinterpret_cast<const uint4*>(dense + (int64_t)row * 768);
        const uint4* xp = reinterpret_cast<const uint4*>(x_in + (int64_t)row * 768);
        uint4* oxp = reinterpret_cast<uint4*>(out_x + (int64_t)row * 768);

        uint4 a0 = y0p[lane], a1 = y0p[lane + 32], a2 = y0p[lane + 64];
        uint4 b0 = y1p[lane], b1 = y1p[lane + 32], b2 = y1p[lane + 64];
        uint4 d0 = dp[lane],  d1 = dp[lane + 32],  d2 = dp[lane + 64];
        uint4 x0 = xp[lane],  x1 = xp[lane + 32],  x2 = xp[lane + 64];
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
        const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
        const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
        const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&b2);
        const __nv_bfloat162* db0 = reinterpret_cast<const __nv_bfloat162*>(&d0);
        const __nv_bfloat162* db1 = reinterpret_cast<const __nv_bfloat162*>(&d1);
        const __nv_bfloat162* db2 = reinterpret_cast<const __nv_bfloat162*>(&d2);
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&x2);

        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa0 = __bfloat1622float2(ab0[i]), fb0 = __bfloat1622float2(bb0[i]), fd0 = __bfloat1622float2(db0[i]), fx0 = __bfloat1622float2(xb0[i]);
            float2 fa1 = __bfloat1622float2(ab1[i]), fb1 = __bfloat1622float2(bb1[i]), fd1 = __bfloat1622float2(db1[i]), fx1 = __bfloat1622float2(xb1[i]);
            float2 fa2 = __bfloat1622float2(ab2[i]), fb2 = __bfloat1622float2(bb2[i]), fd2 = __bfloat1622float2(db2[i]), fx2 = __bfloat1622float2(xb2[i]);
            uxb0[i] = __float22bfloat162_rn(make_float2(fx0.x + fd0.x + w0 * fa0.x + w1 * fb0.x, fx0.y + fd0.y + w0 * fa0.y + w1 * fb0.y));
            uxb1[i] = __float22bfloat162_rn(make_float2(fx1.x + fd1.x + w0 * fa1.x + w1 * fb1.x, fx1.y + fd1.y + w0 * fa1.y + w1 * fb1.y));
            uxb2[i] = __float22bfloat162_rn(make_float2(fx2.x + fd2.x + w0 * fa2.x + w1 * fb2.x, fx2.y + fd2.y + w0 * fa2.y + w1 * fb2.y));
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        oxp[lane] = ux0; oxp[lane + 32] = ux1; oxp[lane + 64] = ux2;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        const uint4* wp = reinterpret_cast<const uint4*>(next_norm_w);
        const uint4* sp = reinterpret_cast<const uint4*>(next_shift + (int64_t)s * 768);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 nw0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 nw1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 nw2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(f0[i].x * scale * nw0.x + sh0.x, f0[i].y * scale * nw0.y + sh0.y);
            f1[i] = make_float2(f1[i].x * scale * nw1.x + sh1.x, f1[i].y * scale * nw1.y + sh1.y);
            f2[i] = make_float2(f2[i].x * scale * nw2.x + sh2.x, f2[i].y * scale * nw2.y + sh2.y);
        }
        uint32_t q0, q1, q2;
        uint8_t sf0, sf1, sf2;
        warp_quant_8_to_fp4(f0, inv_global_scale, q0, sf0);
        warp_quant_8_to_fp4(f1, inv_global_scale, q1, sf1);
        warp_quant_8_to_fp4(f2, inv_global_scale, q2, sf2);
        uint32_t* sq = reinterpret_cast<uint32_t*>(smem_q[warp]);
        sq[lane] = q0; sq[lane + 32] = q1; sq[lane + 64] = q2;
        __syncwarp();
        if (lane < 24) {
            reinterpret_cast<uint4*>(out_q + (int64_t)row * 384)[lane] = smem_q[warp][lane];
        }
        warp_store_sf3_u32(out_s, row, lane, sf0, sf1, sf2);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_combine_next_norm_quant_d768(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor x_in,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_q,
    torch::Tensor out_s,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    int32_t rows = (int32_t)(dense.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_moe_combine_next_norm_quant_d768_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
        inv_order.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<uint8_t*>(out_q.data_ptr()),
        reinterpret_cast<uint8_t*>(out_s.data_ptr()),
        rows, (int32_t)streams, (float)eps, (float)inv_global_scale);
    zero_sf_tail(reinterpret_cast<uint8_t*>(out_s.data_ptr()), rows, 12, stream);
}

// Fast 100%-coalesced warp-cooperative GELU + NVFP4 quantize for K divisible by 64 (e.g. ffn=3072 -> K16=192, n_col_blocks=48).
// Each thread processes 64 elements (4 consecutive 16-element blocks = 8 uint4 loads -> 1 uint4 x 2 packed FP4 stores + 1 uint32 swizzled scale store)!
__global__ void nvfp4_gelu_quant_64e_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int64_t M,
    int32_t n_col_blocks,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_groups = M * (int64_t)n_col_blocks;
    if (idx < total_groups) {
        int64_t r = idx / n_col_blocks;
        int32_t cb = (int32_t)(idx - r * n_col_blocks);
        const uint4* xp = reinterpret_cast<const uint4*>(x) + idx * 8;
        uint8_t sf_bytes[4];
        uint2 q_vals[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint4 v0 = xp[b * 2];
            uint4 v1 = xp[b * 2 + 1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = __bfloat1622float2(b0[i]);
                f[i + 4] = __bfloat1622float2(b1[i]);
                f[i].x = fast_gelu(f[i].x); f[i].y = fast_gelu(f[i].y);
                f[i + 4].x = fast_gelu(f[i + 4].x); f[i + 4].y = fast_gelu(f[i + 4].y);
                amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
            }
            float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_global_scale, 448.0f);
            __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(raw_sf);
            float sf_f = (float)sf8;
            float inv_s = (sf_f > 0.0f) ? (inv_global_scale / sf_f) : 0.0f;
            uint8_t packed[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                packed[i] = cvt_f32x2_to_fp4x2(f[i].x * inv_s, f[i].y * inv_s);
            }
            q_vals[b] = *reinterpret_cast<const uint2*>(packed);
            sf_bytes[b] = *reinterpret_cast<const uint8_t*>(&sf8);
        }
        uint4* qp = reinterpret_cast<uint4*>(q_out) + idx * 2;
        qp[0] = make_uint4(q_vals[0].x, q_vals[0].y, q_vals[1].x, q_vals[1].y);
        qp[1] = make_uint4(q_vals[2].x, q_vals[2].y, q_vals[3].x, q_vals[3].y);
        int64_t sf_off = nvfp4_sf_offset(r, cb * 4, n_col_blocks);
        *reinterpret_cast<uint32_t*>(s_out + sf_off) = *reinterpret_cast<const uint32_t*>(sf_bytes);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_gelu_quant_16b(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int64_t M = x.size(0), K = x.size(1);
    TORCH_CHECK(K % 64 == 0 && x.is_contiguous() && q_out.is_contiguous() && s_out.is_contiguous());
    if (M == 0) return;
    int32_t n_col_blocks = (int32_t)(K / 64);
    int64_t total_groups = M * n_col_blocks;
    int blocks = (int)((total_groups + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_gelu_quant_64e_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        M, n_col_blocks, (float)inv_global_scale);
    zero_sf_tail(reinterpret_cast<uint8_t*>(s_out.data_ptr()), M, n_col_blocks, stream);
}

// 100%-coalesced 128-bit uint4 SMEM-staged QK-norm + RoPE for head_dim == 96, num_heads == 8.
template <int MODE, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
qknorm_rope_d96_h8_coal_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ logit_scale,
    int32_t streams) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    __shared__ float smem_scale[8];
    __shared__ uint4 smem_row[WARPS][96];

    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    if constexpr (MODE != 2) {
        if (tid < 8) smem_scale[tid] = expf(logit_scale[tid]) * 1.4426950408889634f;
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t wlane = tid & 31;
    int32_t h = wlane >> 2;
    int32_t hlane = wlane & 3;

    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[hlane],     s0 = sptr[hlane];
    float4 c1 = cptr[hlane + 4], s1 = sptr[hlane + 4];
    float4 c2 = cptr[hlane + 8], s2 = sptr[hlane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;
    float q_sc = 1.0f;
    if constexpr (MODE != 2) q_sc = smem_scale[h];

    constexpr int32_t SLOTS = (MODE == 0) ? 3 : ((MODE == 2) ? 2 : 1);
    int64_t tok_base_u4 = (int64_t)tok * streams * SLOTS * 96;
    uint4* sbuf = smem_row[warp];

    auto process_slot = [&](uint4* gptr, bool apply_scale) {
        sbuf[wlane]      = gptr[wlane];
        sbuf[wlane + 32] = gptr[wlane + 32];
        sbuf[wlane + 64] = gptr[wlane + 64];
        __syncwarp();

        uint4* hptr = sbuf + h * 12;
        uint4 v0 = hptr[hlane], v1 = hptr[hlane + 4], v2 = hptr[hlane + 8];
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v2);
        float2 f0[4], f1[4], f2[4];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(b0[i]);
            f1[i] = __bfloat1622float2(b1[i]);
            f2[i] = __bfloat1622float2(b2[i]);
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f));
        if (apply_scale) inv *= q_sc;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[hlane] = v0; hptr[hlane + 4] = v1; hptr[hlane + 8] = v2;
        __syncwarp();

        gptr[wlane]      = sbuf[wlane];
        gptr[wlane + 32] = sbuf[wlane + 32];
        gptr[wlane + 64] = sbuf[wlane + 64];
    };

    for (int32_t s = warp; s < streams; s += WARPS) {
        uint4* row_u4 = reinterpret_cast<uint4*>(buf) + tok_base_u4 + (int64_t)s * SLOTS * 96;
        if constexpr (MODE == 0) {
            process_slot(row_u4, true);
            process_slot(row_u4 + 96, false);
        } else if constexpr (MODE == 1) {
            process_slot(row_u4, true);
        } else {
            process_slot(row_u4, false);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_qknorm_rope_bf16_coal_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t mode,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf.device());
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf.numel() / ((int64_t)slots * 8 * 96);
    int32_t tokens = (int32_t)(rows / streams);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (mode == 0) {
        launch_maybe_pdl(qknorm_rope_d96_h8_coal_kernel<0, 4>, dim3(tokens), dim3(128), stream, use_pdl,
            reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
            cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(), (int32_t)streams);
    } else if (mode == 1) {
        launch_maybe_pdl(qknorm_rope_d96_h8_coal_kernel<1, 8>, dim3(tokens), dim3(256), stream, use_pdl,
            reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
            cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(), (int32_t)streams);
    } else {
        launch_maybe_pdl(qknorm_rope_d96_h8_coal_kernel<2, 4>, dim3(tokens), dim3(128), stream, use_pdl,
            reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
            cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(), (int32_t)streams);
    }
}

void nvfp4_moe_combine_add_x_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor out_x,
    bool use_pdl) {
    moe_combine_add_bf16(y_sorted, inv_order, weights, dense, out_x, out_x, true, use_pdl);
}

// Quantizes a 16-element block (2 uint4 = 16 BF16s) into 8 packed FP4 bytes (uint2) + 1 E4M3 scale byte.
// Also zeros scale padding rows [M, round_up(M, 128)) and padding cols [K16, n_col_blocks*4) so no NaNs leak.
template <bool DO_GELU>
__global__ void nvfp4_quantize_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int64_t M,
    int64_t M_pad,
    int32_t K16,
    int32_t K16_pad,
    int32_t n_col_blocks,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pad = M_pad * (int64_t)K16_pad;
    if (idx < total_pad) {
        int64_t r = idx / K16_pad;
        int32_t c = (int32_t)(idx - r * K16_pad);
        if (r >= M || c >= K16) {
            s_out[nvfp4_sf_offset(r, c, n_col_blocks)] = 0;
        } else {
            int64_t blk = r * K16 + c;
            const uint4* xp = reinterpret_cast<const uint4*>(x) + blk * 2;
            uint4 v0 = xp[0];
            uint4 v1 = xp[1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = __bfloat1622float2(b0[i]);
                f[i + 4] = __bfloat1622float2(b1[i]);
                if constexpr (DO_GELU) {
                    f[i].x = fast_gelu(f[i].x);
                    f[i].y = fast_gelu(f[i].y);
                    f[i + 4].x = fast_gelu(f[i + 4].x);
                    f[i + 4].y = fast_gelu(f[i + 4].y);
                }
                amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
            }
            float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_global_scale, 448.0f);
            __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(raw_sf);
            float sf_f = (float)sf8;
            float inv_s = (sf_f > 0.0f) ? (inv_global_scale / sf_f) : 0.0f;

            uint8_t packed[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                packed[i] = cvt_f32x2_to_fp4x2(f[i].x * inv_s, f[i].y * inv_s);
            }
            reinterpret_cast<uint2*>(q_out)[blk] = *reinterpret_cast<const uint2*>(packed);
            s_out[nvfp4_sf_offset(r, c, n_col_blocks)] = *reinterpret_cast<const uint8_t*>(&sf8);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_quantize_bf16(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    TORCH_CHECK(x.is_contiguous() && q_out.is_contiguous() && s_out.is_contiguous());
    int64_t M = x.size(0), K = x.size(1);
    TORCH_CHECK(K % 16 == 0 && x.scalar_type() == at::kBFloat16);
    if (M == 0) return;
    int32_t K16 = (int32_t)(K / 16);
    int32_t n_col_blocks = (K16 + 3) / 4;
    int32_t K16_pad = n_col_blocks * 4;
    int64_t M_pad = ((M + 127) / 128) * 128;
    int64_t total_pad = M_pad * K16_pad;
    int blocks = (int)((total_pad + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_quantize_bf16_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        M, M_pad, K16, K16_pad, n_col_blocks, (float)inv_global_scale);
}

void nvfp4_gelu_quantize_bf16(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    TORCH_CHECK(x.is_contiguous() && q_out.is_contiguous() && s_out.is_contiguous());
    int64_t M = x.size(0), K = x.size(1);
    TORCH_CHECK(K % 16 == 0 && x.scalar_type() == at::kBFloat16);
    if (M == 0) return;
    int32_t K16 = (int32_t)(K / 16);
    int32_t n_col_blocks = (K16 + 3) / 4;
    int32_t K16_pad = n_col_blocks * 4;
    int64_t M_pad = ((M + 127) / 128) * 128;
    int64_t total_pad = M_pad * K16_pad;
    int blocks = (int)((total_pad + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_quantize_bf16_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        M, M_pad, K16, K16_pad, n_col_blocks, (float)inv_global_scale);
}

// Per-expert gather + NVFP4 quantize into contiguous q_out [total_rows, K/2] and per-expert aligned s_out.
__global__ void nvfp4_moe_gather_quantize_bf16_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int32_t* __restrict__ order,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int64_t start_row,
    int64_t cnt_rows,
    int64_t cnt_pad,
    int64_t sf_byte_off,
    int32_t K16,
    int32_t K16_pad,
    int32_t n_col_blocks,
    int32_t top_k,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pad = cnt_pad * (int64_t)K16_pad;
    if (idx < total_pad) {
        int64_t r_loc = idx / K16_pad;
        int32_t c = (int32_t)(idx - r_loc * K16_pad);
        if (r_loc >= cnt_rows || c >= K16) {
            s_out[sf_byte_off + nvfp4_sf_offset(r_loc, c, n_col_blocks)] = 0;
        } else {
            int64_t pos = start_row + r_loc;
            int64_t src_row = (int64_t)(order[pos] / top_k);
            const uint4* xp = reinterpret_cast<const uint4*>(z) + (src_row * K16 + c) * 2;
            uint4 v0 = xp[0];
            uint4 v1 = xp[1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = __bfloat1622float2(b0[i]);
                f[i + 4] = __bfloat1622float2(b1[i]);
                amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
            }
            float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_global_scale, 448.0f);
            __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(raw_sf);
            float sf_f = (float)sf8;
            float inv_s = (sf_f > 0.0f) ? (inv_global_scale / sf_f) : 0.0f;
            uint8_t packed[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                packed[i] = cvt_f32x2_to_fp4x2(f[i].x * inv_s, f[i].y * inv_s);
            }
            reinterpret_cast<uint2*>(q_out)[pos * K16 + c] = *reinterpret_cast<const uint2*>(packed);
            s_out[sf_byte_off + nvfp4_sf_offset(r_loc, c, n_col_blocks)] = *reinterpret_cast<const uint8_t*>(&sf8);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_gather_quantize_bf16(
    torch::Tensor z,
    torch::Tensor order,
    torch::Tensor q_out,
    torch::Tensor s_out,
    std::vector<int64_t> ends,
    int64_t top_k,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z.device());
    int64_t K = z.size(1);
    TORCH_CHECK(K % 16 == 0 && z.is_contiguous() && order.is_contiguous() && q_out.is_contiguous() && s_out.is_contiguous());
    int32_t K16 = (int32_t)(K / 16);
    int32_t n_col_blocks = (K16 + 3) / 4;
    int32_t K16_pad = n_col_blocks * 4;
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t prev = 0;
    int64_t sf_off = 0;
    for (size_t e = 0; e < ends.size(); ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int64_t rb = (cnt + 127) / 128;
            int64_t cnt_pad = rb * 128;
            int64_t total_pad = cnt_pad * K16_pad;
            int blocks = (int)((total_pad + 255) / 256);
            launch_maybe_pdl(
                nvfp4_moe_gather_quantize_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()),
                order.data_ptr<int32_t>(),
                reinterpret_cast<uint8_t*>(q_out.data_ptr()),
                reinterpret_cast<uint8_t*>(s_out.data_ptr()),
                prev, cnt, cnt_pad, sf_off, K16, K16_pad, n_col_blocks, (int32_t)top_k, (float)inv_global_scale);
            sf_off += rb * n_col_blocks * 512;
        }
        prev = ends[e];
    }
}

static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4_algos;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4out_algos;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4_fp8out_algos;

static bool run_cublaslt_nvfp4_fp8out_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    void* d_fp8,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    if (cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_s, sizeof(wt_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_s, sizeof(act_s));

    cublasLtMatrixLayoutOpaque_t a_buf, b_buf, c_buf, d_buf;
    cublasLtMatrixLayout_t aDesc = &a_buf, bDesc = &b_buf, cDesc = &c_buf, dDesc = &d_buf;
    cublasLtMatrixLayoutInit(aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutInit(bDesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutInit(cDesc, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutInit(dDesc, CUDA_R_8F_E4M3, N, M, N);
    // Note: cuBLASLt VEC16_UE4M3 does not support CUDA_R_8F_E4M3 output directly; keep BF16 output
    // and use our fused qknorm_rope_to_fp8_d96 kernel (with top-8 cuBLASLt autotuning on all NVFP4 GEMMs!).

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, 20, N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_fp4_fp8out_algos.find(akey);
        if (ait != g_fp4_fp8out_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    float beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            nullptr, cDesc,
            d_fp8, dDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreference_t pref = &pref_buf;
        cublasLtMatmulPreferenceInit(pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, dDesc, pref, 8, heur, &returned);
        if (hst != CUBLAS_STATUS_SUCCESS || returned == 0) return false;
        int best = -1;
        float best_ms = 1e30f;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int i = 0; i < returned; ++i) {
            st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_fp8, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(ev0, stream);
            for (int r = 0; r < 3; ++r) {
                cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_fp8, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            if (ms < best_ms) { best_ms = ms; best = i; }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        if (best < 0) return false;
        st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_fp8, dDesc, &heur[best].algo, ws, g_lt_ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        std::lock_guard<std::mutex> lock(g_lt_mu);
        g_fp4_fp8out_algos[akey] = heur[best].algo;
    }
    return true;
}

void nvfp4_gemm_fp8out(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor d_fp8,
    double alpha) {
    c10::cuda::CUDAGuard device_guard(a_q.device());
    int64_t M = a_q.size(0);
    int64_t K = a_q.size(1) * 2;
    int64_t N = b_q.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    bool ok = run_cublaslt_nvfp4_fp8out_ptr(
        handle, stream, dev, aux.ws[0],
        a_q.data_ptr(), a_s.data_ptr(),
        b_q.data_ptr(), b_s.data_ptr(),
        d_fp8.data_ptr(), M, N, K, (float)alpha);
    TORCH_CHECK(ok, "nvfp4_gemm_fp8out unsupported M=", M, " N=", N, " K=", K);
}

template <int MODE>
__global__ void qknorm_rope_fp8_inplace_d96_kernel(
    uint8_t* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    int32_t streams,
    int32_t num_heads) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    __shared__ float smem_exp_scale[16];
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    if constexpr (MODE != 2) {
        if (tid < num_heads) smem_exp_scale[tid] = expf(scale_tbl[tid]) * (1.4426950408889634f / 16.0f);
    }
    __syncthreads();

    int32_t lane = tid & 3;
    int32_t worker = tid >> 2;
    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[lane],     s0 = sptr[lane];
    float4 c1 = cptr[lane + 4], s1 = sptr[lane + 4];
    float4 c2 = cptr[lane + 8], s2 = sptr[lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    constexpr int32_t SLOTS = (MODE == 0) ? 3 : ((MODE == 2) ? 2 : 1);
    int32_t heads_per_row = (MODE == 0) ? (num_heads * 2) : num_heads;
    int32_t total = streams * heads_per_row;
    int64_t tok_base_row = (int64_t)tok * streams;
    int32_t row_stride_u2 = SLOTS * num_heads * 12;

    for (int32_t idx = worker; idx < total; idx += 64) {
        int32_t s = idx / heads_per_row;
        int32_t rem = idx - s * heads_per_row;
        int32_t slot = 0, h = rem;
        bool is_q = (MODE != 2);
        if constexpr (MODE == 0) {
            if (rem >= num_heads) { slot = 1; h = rem - num_heads; is_q = false; }
        }
        int64_t base_u2 = (tok_base_row + s) * row_stride_u2 + (slot * num_heads + h) * 12;
        uint2* hptr = reinterpret_cast<uint2*>(buf) + base_u2;
        uint2 u0 = hptr[lane], u1 = hptr[lane + 4], u2 = hptr[lane + 8];
        const __nv_fp8_e4m3* p0 = reinterpret_cast<const __nv_fp8_e4m3*>(&u0);
        const __nv_fp8_e4m3* p1 = reinterpret_cast<const __nv_fp8_e4m3*>(&u1);
        const __nv_fp8_e4m3* p2 = reinterpret_cast<const __nv_fp8_e4m3*>(&u2);
        float f0[8], f1[8], f2[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f0[i] = (float)p0[i]; f1[i] = (float)p1[i]; f2[i] = (float)p2[i];
            sum += f0[i] * f0[i] + f1[i] * f1[i] + f2[i] * f2[i];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f)) * (is_q ? smem_exp_scale[h] : 16.0f);
        uint8_t o0[8], o1[8], o2[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[2 * i] * inv, r0 = f0[2 * i + 1] * inv;
            __nv_fp8_e4m3 a0(fminf(fmaxf(e0 * cf0[i] - r0 * sf0[i], -448.0f), 448.0f));
            __nv_fp8_e4m3 b0(fminf(fmaxf(e0 * sf0[i] + r0 * cf0[i], -448.0f), 448.0f));
            o0[2 * i] = *reinterpret_cast<const uint8_t*>(&a0);
            o0[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b0);
            float e1 = f1[2 * i] * inv, r1 = f1[2 * i + 1] * inv;
            __nv_fp8_e4m3 a1(fminf(fmaxf(e1 * cf1[i] - r1 * sf1[i], -448.0f), 448.0f));
            __nv_fp8_e4m3 b1(fminf(fmaxf(e1 * sf1[i] + r1 * cf1[i], -448.0f), 448.0f));
            o1[2 * i] = *reinterpret_cast<const uint8_t*>(&a1);
            o1[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b1);
            float e2 = f2[2 * i] * inv, r2 = f2[2 * i + 1] * inv;
            __nv_fp8_e4m3 a2(fminf(fmaxf(e2 * cf2[i] - r2 * sf2[i], -448.0f), 448.0f));
            __nv_fp8_e4m3 b2(fminf(fmaxf(e2 * sf2[i] + r2 * cf2[i], -448.0f), 448.0f));
            o2[2 * i] = *reinterpret_cast<const uint8_t*>(&a2);
            o2[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b2);
        }
        hptr[lane] = *reinterpret_cast<const uint2*>(o0);
        hptr[lane + 4] = *reinterpret_cast<const uint2*>(o1);
        hptr[lane + 8] = *reinterpret_cast<const uint2*>(o2);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_qknorm_rope_fp8_inplace_d96(
    torch::Tensor buf_fp8,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    int64_t mode,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf_fp8.device());
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf_fp8.numel() / ((int64_t)slots * num_heads * 96);
    int32_t tokens = (int32_t)(rows / streams);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* bp = reinterpret_cast<uint8_t*>(buf_fp8.data_ptr());
    if (mode == 0) {
        launch_maybe_pdl(qknorm_rope_fp8_inplace_d96_kernel<0>, dim3(tokens), dim3(256), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
            (int32_t)streams, (int32_t)num_heads);
    } else if (mode == 1) {
        launch_maybe_pdl(qknorm_rope_fp8_inplace_d96_kernel<1>, dim3(tokens), dim3(256), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
            (int32_t)streams, (int32_t)num_heads);
    } else {
        launch_maybe_pdl(qknorm_rope_fp8_inplace_d96_kernel<2>, dim3(tokens), dim3(256), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
            (int32_t)streams, (int32_t)num_heads);
    }
}

static void run_cublaslt_nvfp4_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    const void* c_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float beta,
    bool gelu);

static bool run_cublaslt_nvfp4_fp4out_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    void* d_q,
    void* d_s,
    const void* d_scale_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    bool gelu) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    if (cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_s, sizeof(wt_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_s, sizeof(act_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &d_s, sizeof(d_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_scale_ptr, sizeof(d_scale_ptr));
    if (gelu) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    }

    cublasLtMatrixLayoutOpaque_t a_buf, b_buf, c_buf, d_buf;
    cublasLtMatrixLayout_t aDesc = &a_buf, bDesc = &b_buf, cDesc = &c_buf, dDesc = &d_buf;
    cublasLtMatrixLayoutInit(aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutInit(bDesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutInit(cDesc, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutInit(dDesc, CUDA_R_4F_E2M1, N, M, N);

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, gelu ? 11 : 10, N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_fp4out_algos.find(akey);
        if (ait != g_fp4out_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    float beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            nullptr, cDesc,
            d_q, dDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreference_t pref = &pref_buf;
        cublasLtMatmulPreferenceInit(pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int MAX_A = 16;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, dDesc, pref, MAX_A, heur, &returned);
        if (hst != CUBLAS_STATUS_SUCCESS || returned == 0) return false;
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto ait = g_fp4out_algos.find(akey);
            if (ait != g_fp4out_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &ait->second, ws, g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return true;
            }
            float best_ms = 1e30f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int i = 0; i < returned; ++i) {
                cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                if (tst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) return false;
            g_fp4out_algos[akey] = heur[best_idx].algo;
            return true;
        }
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            nullptr, cDesc,
            d_q, dDesc,
            &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_fp4out_algos[akey] = heur[best_idx].algo;
        }
    }
    return true;
}

void nvfp4_gemm_fp4out_gelu(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor d_q,
    torch::Tensor d_s,
    torch::Tensor d_scale,
    double alpha,
    bool gelu) {
    c10::cuda::CUDAGuard device_guard(a_q.device());
    int64_t M = a_q.size(0);
    int64_t K = a_q.size(1) * 2;
    int64_t N = b_q.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    bool ok = run_cublaslt_nvfp4_fp4out_ptr(
        handle, stream, dev, aux.ws[0],
        a_q.data_ptr(), a_s.data_ptr(),
        b_q.data_ptr(), b_s.data_ptr(),
        d_q.data_ptr(), d_s.data_ptr(), d_scale.data_ptr(),
        M, N, K, (float)alpha, gelu);
    TORCH_CHECK(ok, "nvfp4_gemm_fp4out_gelu unsupported for gelu=", gelu, " M=", M, " N=", N, " K=", K);
}

void nvfp4_moe_ffn_fp4out_bf16(
    torch::Tensor z_q,
    torch::Tensor z_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    torch::Tensor d_scale,
    std::vector<int64_t> ends,
    int64_t nstreams) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t E = up_q.size(0);
    int64_t ffn = up_q.size(1);
    int64_t d = up_q.size(2) * 2;
    TORCH_CHECK((int64_t)ends.size() == E && (int64_t)up_alphas.size() == E && (int64_t)dn_alphas.size() == E);
    int64_t max_m = 0, prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        prev = ends[e];
    }
    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int64_t h_rb = (max_m + 127) / 128;
    int64_t h_cb = ((ffn / 16) + 3) / 4;
    int64_t h_sf_stride = h_rb * h_cb * 512;

    int dev = z_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    size_t need_hq = (size_t)ns * max_m * (ffn / 2);
    if (need_hq > aux.hq_bytes) {
        if (aux.hq_buf) cudaFree(aux.hq_buf);
        TORCH_CHECK(cudaMalloc(&aux.hq_buf, need_hq) == cudaSuccess, "cudaMalloc hq_buf failed");
        aux.hq_bytes = need_hq;
    }
    size_t need_hs = (size_t)ns * h_sf_stride;
    if (need_hs > aux.hs_bytes) {
        if (aux.hs_buf) cudaFree(aux.hs_buf);
        TORCH_CHECK(cudaMalloc(&aux.hs_buf, need_hs) == cudaSuccess, "cudaMalloc hs_buf failed");
        aux.hs_bytes = need_hs;
    }

    const uint8_t* zq_base = reinterpret_cast<const uint8_t*>(z_q.data_ptr());
    const uint8_t* zs_base = reinterpret_cast<const uint8_t*>(z_s.data_ptr());
    const uint8_t* upq_base = reinterpret_cast<const uint8_t*>(up_q.data_ptr());
    const uint8_t* ups_base = reinterpret_cast<const uint8_t*>(up_s.data_ptr());
    int64_t up_s_stride = up_s.stride(0);
    const uint8_t* dnq_base = reinterpret_cast<const uint8_t*>(dn_q.data_ptr());
    const uint8_t* dns_base = reinterpret_cast<const uint8_t*>(dn_s.data_ptr());
    int64_t dn_s_stride = dn_s.stride(0);
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    uint8_t* hq_base = reinterpret_cast<uint8_t*>(aux.hq_buf);
    uint8_t* hs_base = reinterpret_cast<uint8_t*>(aux.hs_buf);
    const void* ds_ptr = d_scale.data_ptr();

    int32_t d16 = (int32_t)(d / 16);
    int32_t d_cb = (d16 + 3) / 4;

    int64_t starts[8], cnts[8], z_sf_offs[8];
    int64_t z_sf_run = 0;
    prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        starts[e] = prev;
        cnts[e] = cnt;
        z_sf_offs[e] = z_sf_run;
        if (cnt > 0) z_sf_run += ((cnt + 127) / 128) * d_cb * 512;
        prev = ends[e];
    }

    int order_e[8];
    for (int64_t e = 0; e < E; ++e) order_e[e] = (int)e;
    // LPT order: schedule largest experts first onto the lightest stream
    for (int64_t i = 0; i < E; ++i) {
        for (int64_t j = i + 1; j < E; ++j) {
            if (cnts[order_e[j]] > cnts[order_e[i]]) std::swap(order_e[i], order_e[j]);
        }
    }
    int64_t stream_load[4] = {0, 0, 0, 0};

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }
    for (int64_t idx = 0; idx < E; ++idx) {
        int64_t e = order_e[idx];
        int64_t cnt = cnts[e];
        if (cnt > 0) {
            int si = 0;
            for (int i = 1; i < ns; ++i) {
                if (stream_load[i] < stream_load[si]) si = i;
            }
            stream_load[si] += cnt;
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            uint8_t* hq = hq_base + (int64_t)si * max_m * (ffn / 2);
            uint8_t* hs = hs_base + (int64_t)si * h_sf_stride;

            bool ok = run_cublaslt_nvfp4_fp4out_ptr(
                handle, st, dev, aux.ws[si],
                zq_base + starts[e] * (d / 2),
                zs_base + z_sf_offs[e],
                upq_base + e * ffn * (d / 2),
                ups_base + e * up_s_stride,
                hq, hs, ds_ptr,
                cnt, ffn, d, (float)up_alphas[e], true);
            TORCH_CHECK(ok, "nvfp4_moe_ffn_fp4out_bf16 failed for expert ", e, " cnt=", cnt);

            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                hq, hs,
                dnq_base + e * d * (ffn / 2),
                dns_base + e * dn_s_stride,
                y_base + starts[e] * d, y_base + starts[e] * d, cnt, d, ffn, (float)dn_alphas[e], 0.0f, false);
        }
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

static void run_cublaslt_nvfp4_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    const void* c_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float beta,
    bool gelu) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    TORCH_CHECK(cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "MatmulDescInit failed");
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_s, sizeof(wt_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_s, sizeof(act_s));
    if (gelu) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    }

    cublasLtMatrixLayoutOpaque_t a_buf, b_buf, c_buf;
    cublasLtMatrixLayout_t aDesc = &a_buf, bDesc = &b_buf, cDesc = &c_buf;
    cublasLtMatrixLayoutInit(aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutInit(bDesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutInit(cDesc, CUDA_R_16BF, N, M, N);

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, (gelu ? 2 : 0) + (beta != 0.0f ? 1 : 0), N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_fp4_algos.find(akey);
        if (ait != g_fp4_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            c_ptr, cDesc,
            out_ptr, cDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreference_t pref = &pref_buf;
        cublasLtMatmulPreferenceInit(pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        if (M == 0 || N == 0) return;
        constexpr int MAX_A = 16;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, cDesc, pref, MAX_A, heur, &returned);
        TORCH_CHECK(hst == CUBLAS_STATUS_SUCCESS && returned > 0, "NVFP4 cublasLtMatmulAlgoGetHeuristic failed: status=", (int)hst, " returned=", returned, " M=", M, " N=", N, " K=", K, " gelu=", gelu);
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto ait = g_fp4_algos.find(akey);
            if (ait != g_fp4_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, out_ptr, cDesc, &ait->second, ws, g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return;
            }
            void* tune_out = out_ptr;
            void* tmp_out = nullptr;
            if (beta != 0.0f && c_ptr == out_ptr) {
                if (cudaMalloc(&tmp_out, (size_t)M * N * sizeof(__nv_bfloat16)) == cudaSuccess) {
                    tune_out = tmp_out;
                }
            }
            if (beta == 0.0f || c_ptr != tune_out) {
                float best_ms = 1e30f;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int i = 0; i < returned; ++i) {
                    cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, tune_out, cDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                    if (tst != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, stream);
                    for (int r = 0; r < 2; ++r) {
                        cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, tune_out, cDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e30f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best_idx = i; }
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            if (tmp_out) cudaFree(tmp_out);
            st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, out_ptr, cDesc, &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "NVFP4 cublasLtMatmul failed: status=", (int)st, " M=", M, " N=", N, " K=", K, " gelu=", gelu);
            g_fp4_algos[akey] = heur[best_idx].algo;
            return;
        }
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            c_ptr, cDesc,
            out_ptr, cDesc,
            &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "NVFP4 cublasLtMatmul failed: status=", (int)st, " M=", M, " N=", N, " K=", K, " gelu=", gelu);
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_fp4_algos[akey] = heur[best_idx].algo;
        }
    }
}

void nvfp4_gemm_bf16(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor c_in,
    torch::Tensor out,
    double alpha,
    double beta,
    bool gelu) {
    c10::cuda::CUDAGuard device_guard(a_q.device());
    TORCH_CHECK(a_q.is_contiguous() && a_s.is_contiguous() && b_q.is_contiguous() && b_s.is_contiguous() && c_in.is_contiguous() && out.is_contiguous());
    int64_t M = a_q.size(0);
    int64_t K = a_q.size(1) * 2;
    int64_t N = b_q.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    run_cublaslt_nvfp4_ptr(
        handle, stream, dev, aux.ws[0],
        a_q.data_ptr(), a_s.data_ptr(),
        b_q.data_ptr(), b_s.data_ptr(),
        c_in.data_ptr(), out.data_ptr(),
        M, N, K, (float)alpha, (float)beta, gelu);
}

__global__ void moe_hist_e8_kernel(
    const int32_t* __restrict__ keys,
    int32_t* __restrict__ block_counts,
    int32_t N,
    int32_t nblocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_cnt[8][8];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t base = blockIdx.x * 1024 + warp * 128;
    int32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 32 + lane;
        int32_t k = (idx < N) ? keys[idx] : -1;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned mask = __ballot_sync(0xffffffff, k == e);
            c[e] += __popc(mask);
        }
    }
    if (lane < 8) s_cnt[warp][lane] = c[lane];
    __syncthreads();
    if (threadIdx.x < 8) {
        int32_t e = threadIdx.x;
        int32_t sum = s_cnt[0][e] + s_cnt[1][e] + s_cnt[2][e] + s_cnt[3][e]
                    + s_cnt[4][e] + s_cnt[5][e] + s_cnt[6][e] + s_cnt[7][e];
        block_counts[e * nblocks + blockIdx.x] = sum;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_scan_e8_kernel(
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ cu_base,
    int32_t* __restrict__ offs_out,
    int32_t nblocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t totals[8];
    int32_t e = threadIdx.x;
    if (e < 8) {
        int32_t* row = block_counts + e * nblocks;
        int32_t run = 0;
        for (int32_t b = 0; b < nblocks; ++b) {
            int32_t v = row[b];
            row[b] = run;
            run += v;
        }
        totals[e] = run;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t run = 0;
        for (int e = 0; e < 8; ++e) {
            cu_base[e] = run;
            run += totals[e];
            offs_out[e] = run;
        }
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_scatter_e8_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ block_offsets,
    const int32_t* __restrict__ cu_base,
    int32_t* __restrict__ order_out,
    int32_t* __restrict__ inv_order_out,
    int32_t N,
    int32_t nblocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_cnt[8][8];
    __shared__ int32_t s_base[8];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    if (threadIdx.x < 8) {
        s_base[threadIdx.x] = cu_base[threadIdx.x] + block_offsets[threadIdx.x * nblocks + blockIdx.x];
    }
    int32_t base = blockIdx.x * 1024 + warp * 128;
    int32_t ks[4];
    int32_t loc_rank[4];
    int32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned lane_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 32 + lane;
        int32_t k = (idx < N) ? keys[idx] : -1;
        ks[it] = k;
        int32_t r = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned mask = __ballot_sync(0xffffffff, k == e);
            if (k == e) r = c[e] + __popc(mask & lane_lt);
            c[e] += __popc(mask);
        }
        loc_rank[it] = r;
    }
    if (lane < 8) s_cnt[warp][lane] = c[lane];
    __syncthreads();
    if (threadIdx.x < 8) {
        int32_t e = threadIdx.x;
        int32_t run = s_base[e];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int32_t v = s_cnt[w][e];
            s_cnt[w][e] = run;
            run += v;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 32 + lane;
        int32_t k = ks[it];
        if (k >= 0) {
            int32_t dst = s_cnt[warp][k] + loc_rank[it];
            order_out[dst] = idx;
            inv_order_out[idx] = dst;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_dispatch_e8(
    torch::Tensor chosen,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(chosen.device());
    int32_t N = (int32_t)chosen.numel();
    if (N == 0) return;
    int32_t nblocks = (N + 1023) / 1024;
    int dev = chosen.device().index();
    AuxStreams& aux = get_tl_aux(dev);
    size_t need = (size_t)(8 * nblocks + 8) * sizeof(int32_t);
    if (need > aux.disp_bytes) {
        if (aux.disp_buf) cudaFree(aux.disp_buf);
        TORCH_CHECK(cudaMalloc(&aux.disp_buf, need) == cudaSuccess, "cudaMalloc disp_buf failed");
        aux.disp_bytes = need;
    }
    int32_t* blk_cnt = reinterpret_cast<int32_t*>(aux.disp_buf);
    int32_t* cu_base = blk_cnt + 8 * nblocks;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(moe_hist_e8_kernel, dim3(nblocks), dim3(256), stream, use_pdl,
        chosen.data_ptr<int32_t>(), blk_cnt, N, nblocks);
    launch_maybe_pdl(moe_scan_e8_kernel, dim3(1), dim3(32), stream, use_pdl,
        blk_cnt, cu_base, offs_out.data_ptr<int32_t>(), nblocks);
    launch_maybe_pdl(moe_scatter_e8_kernel, dim3(nblocks), dim3(256), stream, use_pdl,
        chosen.data_ptr<int32_t>(), blk_cnt, cu_base,
        order_out.data_ptr<int32_t>(), inv_order_out.data_ptr<int32_t>(), N, nblocks);
}

void nvfp4_moe_dispatch_e8_fto(
    torch::Tensor chosen,
    torch::Tensor offs_out,
    torch::Tensor fto_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(chosen.device());
    int32_t N = (int32_t)chosen.numel();
    if (N == 0) return;
    int32_t nblocks = (N + 1023) / 1024;
    int dev = chosen.device().index();
    AuxStreams& aux = get_tl_aux(dev);
    size_t need = (size_t)(8 * nblocks) * sizeof(int32_t);
    if (need > aux.disp_bytes) {
        if (aux.disp_buf) cudaFree(aux.disp_buf);
        TORCH_CHECK(cudaMalloc(&aux.disp_buf, need) == cudaSuccess, "cudaMalloc disp_buf failed");
        aux.disp_bytes = need;
    }
    int32_t* blk_cnt = reinterpret_cast<int32_t*>(aux.disp_buf);
    int32_t* cu_base = fto_out.data_ptr<int32_t>();
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(moe_hist_e8_kernel, dim3(nblocks), dim3(256), stream, use_pdl,
        chosen.data_ptr<int32_t>(), blk_cnt, N, nblocks);
    launch_maybe_pdl(moe_scan_e8_kernel, dim3(1), dim3(32), stream, use_pdl,
        blk_cnt, cu_base, offs_out.data_ptr<int32_t>(), nblocks);
    launch_maybe_pdl(moe_scatter_e8_kernel, dim3(nblocks), dim3(256), stream, use_pdl,
        chosen.data_ptr<int32_t>(), blk_cnt, cu_base,
        order_out.data_ptr<int32_t>(), inv_order_out.data_ptr<int32_t>(), N, nblocks);
}

void nvfp4_moe_experts_bf16_gelu_quant(
    torch::Tensor z_q,
    torch::Tensor z_s_lin,
    torch::Tensor order,
    torch::Tensor z_sorted_q,
    torch::Tensor z_sorted_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    double inv_h_global_scale,
    std::vector<int64_t> ends,
    int64_t nstreams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t d = z_q.size(1) * 2;
    int64_t ffn = up_q.size(1);
    int64_t E = up_q.size(0);
    int dev = z_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    int64_t prev = 0, sf_off = 0, max_m = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        if (cnt > 0) {
            int64_t rb = (cnt + 127) / 128;
            int64_t cnt_pad = rb * 128;
            int blocks = (int)((cnt_pad + 7) / 8);
            launch_maybe_pdl(
                nvfp4_moe_gather_packed_d768_kernel, dim3(blocks), dim3(256), main_s, use_pdl,
                reinterpret_cast<const uint8_t*>(z_q.data_ptr()),
                reinterpret_cast<const uint8_t*>(z_s_lin.data_ptr()),
                order.data_ptr<int32_t>(),
                reinterpret_cast<uint8_t*>(z_sorted_q.data_ptr()),
                reinterpret_cast<uint8_t*>(z_sorted_s.data_ptr()),
                prev, cnt, cnt_pad, sf_off, 2);
            sf_off += rb * 12 * 512;
        }
        prev = ends[e];
    }
    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int64_t h_rb = (max_m + 127) / 128;
    int32_t ffn_cb = (int32_t)(ffn / 64);
    int64_t h_sf_stride = h_rb * ffn_cb * 512;
    size_t need_hb = (size_t)ns * max_m * ffn * sizeof(__nv_bfloat16);
    if (need_hb > aux.hb_bytes) {
        if (aux.hb_buf) cudaFree(aux.hb_buf);
        TORCH_CHECK(cudaMalloc(&aux.hb_buf, need_hb) == cudaSuccess, "cudaMalloc hb_buf failed");
        aux.hb_bytes = need_hb;
    }
    size_t need_hq = (size_t)ns * max_m * (ffn / 2);
    if (need_hq > aux.hq_bytes) {
        if (aux.hq_buf) cudaFree(aux.hq_buf);
        TORCH_CHECK(cudaMalloc(&aux.hq_buf, need_hq) == cudaSuccess, "cudaMalloc hq_buf failed");
        aux.hq_bytes = need_hq;
    }
    size_t need_hs = (size_t)ns * h_sf_stride;
    if (need_hs > aux.hs_bytes) {
        if (aux.hs_buf) cudaFree(aux.hs_buf);
        TORCH_CHECK(cudaMalloc(&aux.hs_buf, need_hs) == cudaSuccess, "cudaMalloc hs_buf failed");
        aux.hs_bytes = need_hs;
    }

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
    }

    const uint8_t* zq_base = reinterpret_cast<const uint8_t*>(z_sorted_q.data_ptr());
    const uint8_t* zs_base = reinterpret_cast<const uint8_t*>(z_sorted_s.data_ptr());
    const uint8_t* upq_base = reinterpret_cast<const uint8_t*>(up_q.data_ptr());
    const uint8_t* ups_base = reinterpret_cast<const uint8_t*>(up_s.data_ptr());
    int64_t up_s_stride = up_s.stride(0);
    const uint8_t* dnq_base = reinterpret_cast<const uint8_t*>(dn_q.data_ptr());
    const uint8_t* dns_base = reinterpret_cast<const uint8_t*>(dn_s.data_ptr());
    int64_t dn_s_stride = dn_s.stride(0);
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    __nv_bfloat16* hb_base = reinterpret_cast<__nv_bfloat16*>(aux.hb_buf);
    uint8_t* hq_base = reinterpret_cast<uint8_t*>(aux.hq_buf);
    uint8_t* hs_base = reinterpret_cast<uint8_t*>(aux.hs_buf);
    int32_t d_cb = (int32_t)(((d / 16) + 3) / 4);

    prev = 0;
    int64_t z_sf_off = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int si = (int)(e % ns);
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            __nv_bfloat16* hb = hb_base + (int64_t)si * max_m * ffn;
            uint8_t* hq = hq_base + (int64_t)si * max_m * (ffn / 2);
            uint8_t* hs = hs_base + (int64_t)si * h_sf_stride;

            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                zq_base + prev * (d / 2), zs_base + z_sf_off,
                upq_base + e * ffn * (d / 2), ups_base + e * up_s_stride,
                hb, hb, cnt, ffn, d, (float)up_alphas[e], 0.0f, false);

            int64_t total_groups = cnt * (int64_t)ffn_cb;
            int blocks = (int)((total_groups + 255) / 256);
            launch_maybe_pdl(
                nvfp4_gelu_quant_64e_kernel, dim3(blocks), dim3(256), st, use_pdl,
                hb, hq, hs, cnt, ffn_cb, (float)inv_h_global_scale);
            zero_sf_tail(hs, cnt, ffn_cb, st);

            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                hq, hs,
                dnq_base + e * d * (ffn / 2), dns_base + e * dn_s_stride,
                y_base + prev * d, y_base + prev * d, cnt, d, ffn, (float)dn_alphas[e], 0.0f, false);

            z_sf_off += ((cnt + 127) / 128) * d_cb * 512;
        }
        prev = ends[e];
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

void nvfp4_moe_dense_and_experts_fp4out(
    torch::Tensor z_q,
    torch::Tensor z_s_lin,
    torch::Tensor order,
    torch::Tensor z_sorted_q,
    torch::Tensor z_sorted_s,
    torch::Tensor dense_dn_q,
    torch::Tensor dense_dn_s,
    double dense_dn_alpha,
    torch::Tensor x_in,
    torch::Tensor dense_plus_x,
    torch::Tensor dense_hq,
    torch::Tensor dense_hs,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    torch::Tensor d_scale,
    std::vector<int64_t> ends,
    int64_t nstreams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t rows = z_q.size(0);
    int64_t d = z_q.size(1) * 2;
    int64_t ffn = up_q.size(1);
    int64_t E = up_q.size(0);
    int dev = z_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    const void* ds_ptr = d_scale.data_ptr();

    // Launch packed MoE gather on main_s (zero event overhead) and run experts across ns streams!
    int64_t prev = 0, sf_off = 0, max_m = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        if (cnt > 0) {
            int64_t rb = (cnt + 127) / 128;
            int64_t cnt_pad = rb * 128;
            int blocks = (int)((cnt_pad + 7) / 8);
            launch_maybe_pdl(
                nvfp4_moe_gather_packed_d768_kernel, dim3(blocks), dim3(256), main_s, use_pdl,
                reinterpret_cast<const uint8_t*>(z_q.data_ptr()),
                reinterpret_cast<const uint8_t*>(z_s_lin.data_ptr()),
                order.data_ptr<int32_t>(),
                reinterpret_cast<uint8_t*>(z_sorted_q.data_ptr()),
                reinterpret_cast<uint8_t*>(z_sorted_s.data_ptr()),
                prev, cnt, cnt_pad, sf_off, 2);
            sf_off += rb * 12 * 512;
        }
        prev = ends[e];
    }

    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int64_t h_rb = (max_m + 127) / 128;
    int64_t h_cb = ((ffn / 16) + 3) / 4;
    int64_t h_sf_stride = h_rb * h_cb * 512;
    size_t need_hq = (size_t)ns * max_m * (ffn / 2);
    if (need_hq > aux.hq_bytes) {
        if (aux.hq_buf) cudaFree(aux.hq_buf);
        TORCH_CHECK(cudaMalloc(&aux.hq_buf, need_hq) == cudaSuccess, "cudaMalloc hq_buf failed");
        aux.hq_bytes = need_hq;
    }
    size_t need_hs = (size_t)ns * h_sf_stride;
    if (need_hs > aux.hs_bytes) {
        if (aux.hs_buf) cudaFree(aux.hs_buf);
        TORCH_CHECK(cudaMalloc(&aux.hs_buf, need_hs) == cudaSuccess, "cudaMalloc hs_buf failed");
        aux.hs_bytes = need_hs;
    }

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }

    const uint8_t* zq_base = reinterpret_cast<const uint8_t*>(z_sorted_q.data_ptr());
    const uint8_t* zs_base = reinterpret_cast<const uint8_t*>(z_sorted_s.data_ptr());
    const uint8_t* upq_base = reinterpret_cast<const uint8_t*>(up_q.data_ptr());
    const uint8_t* ups_base = reinterpret_cast<const uint8_t*>(up_s.data_ptr());
    int64_t up_s_stride = up_s.stride(0);
    const uint8_t* dnq_base = reinterpret_cast<const uint8_t*>(dn_q.data_ptr());
    const uint8_t* dns_base = reinterpret_cast<const uint8_t*>(dn_s.data_ptr());
    int64_t dn_s_stride = dn_s.stride(0);
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    uint8_t* hq_base = reinterpret_cast<uint8_t*>(aux.hq_buf);
    uint8_t* hs_base = reinterpret_cast<uint8_t*>(aux.hs_buf);
    int32_t d_cb = (int32_t)(((d / 16) + 3) / 4);

    prev = 0;
    int64_t z_sf_off = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int si = (int)(e % ns);
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            uint8_t* hq = hq_base + (int64_t)si * max_m * (ffn / 2);
            uint8_t* hs = hs_base + (int64_t)si * h_sf_stride;
            bool ok = run_cublaslt_nvfp4_fp4out_ptr(
                handle, st, dev, aux.ws[si],
                zq_base + prev * (d / 2),
                zs_base + z_sf_off,
                upq_base + e * ffn * (d / 2),
                ups_base + e * up_s_stride,
                hq, hs, ds_ptr,
                cnt, ffn, d, (float)up_alphas[e], true);
            TORCH_CHECK(ok, "moe expert up fp4out failed e=", e);
            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                hq, hs,
                dnq_base + e * d * (ffn / 2),
                dns_base + e * dn_s_stride,
                y_base + prev * d, y_base + prev * d, cnt, d, ffn, (float)dn_alphas[e], 0.0f, false);
            z_sf_off += ((cnt + 127) / 128) * d_cb * 512;
        }
        prev = ends[e];
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

template <int KIND>
__global__ void qknorm_rope_d96_smem_tok_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    int32_t streams,
    int32_t num_heads) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    __shared__ float smem_exp_scale[16];
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    if (tid < num_heads) {
        smem_exp_scale[tid] = expf(scale_tbl[tid]);
    }
    __syncthreads();

    int32_t lane = tid & 3;
    int32_t worker = tid >> 2;
    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[lane],     s0 = sptr[lane];
    float4 c1 = cptr[lane + 4], s1 = sptr[lane + 4];
    float4 c2 = cptr[lane + 8], s2 = sptr[lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    int32_t heads_per_row = (KIND == 0) ? (num_heads * 2) : num_heads;
    int32_t total = streams * heads_per_row;
    constexpr int32_t SLOTS = (KIND == 0) ? 3 : 1;
    int64_t tok_base_row = (int64_t)tok * streams;
    int32_t row_stride_u4 = SLOTS * num_heads * 12;

    for (int32_t idx = worker; idx < total; idx += 64) {
        int32_t s = idx / heads_per_row;
        int32_t rem = idx - s * heads_per_row;
        int32_t slot = 0, h = rem;
        bool apply_scale = true;
        if constexpr (KIND == 0) {
            if (rem >= num_heads) {
                slot = 1;
                h = rem - num_heads;
                apply_scale = false;
            }
        }
        int64_t base_u4 = (tok_base_row + s) * row_stride_u4 + (slot * num_heads + h) * 12;
        uint4* hptr = reinterpret_cast<uint4*>(buf) + base_u4;
        uint4 v0 = hptr[lane], v1 = hptr[lane + 4], v2 = hptr[lane + 8];
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v2);
        float2 f0[4], f1[4], f2[4];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(b0[i]);
            f1[i] = __bfloat1622float2(b1[i]);
            f2[i] = __bfloat1622float2(b2[i]);
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f));
        if (apply_scale) inv *= smem_exp_scale[h];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[lane] = v0; hptr[lane + 4] = v1; hptr[lane + 8] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_fused_qknorm_rope_self_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf.device());
    int64_t rows = buf.numel() / (3 * num_heads * 96);
    int32_t tokens = (int32_t)(rows / streams);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        qknorm_rope_d96_smem_tok_kernel<0>, dim3(tokens), dim3(256), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
        cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
        (int32_t)streams, (int32_t)num_heads);
}

void nvfp4_fused_qknorm_rope_cross_q_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf.device());
    int64_t rows = buf.numel() / (num_heads * 96);
    int32_t tokens = (int32_t)(rows / streams);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        qknorm_rope_d96_smem_tok_kernel<1>, dim3(tokens), dim3(256), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
        cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
        (int32_t)streams, (int32_t)num_heads);
}

// 100%-coalesced 128-bit uint4 SMEM-staged QK-norm + RoPE -> FP8 E4M3!
// Each warp loads/stores 768 BF16s (96 uint4s) -> 768 FP8s (48 uint4s) in 100% coalesced 128-bit transactions via SMEM!
template <int MODE>
__global__ void qknorm_rope_to_fp8_d96_kernel(
    const __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_k,
    uint8_t* __restrict__ out_v,
    int32_t streams,
    int32_t num_heads,
    float v_inv_scale) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    __shared__ float smem_exp_scale[8];
    __shared__ uint4 smem_in[8][96];   // 8 warps x 1536 B = 12 KB
    __shared__ uint4 smem_out[8][48];  // 8 warps x 768 B = 6 KB
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    if constexpr (MODE != 2) {
        if (tid < 8) smem_exp_scale[tid] = expf(scale_tbl[tid]) * (1.4426950408889634f / 16.0f);
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t h_in_row = lane >> 2;  // 0..7
    int32_t h_lane = lane & 3;     // 0..3

    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[h_lane],     s0 = sptr[h_lane];
    float4 c1 = cptr[h_lane + 4], s1 = sptr[h_lane + 4];
    float4 c2 = cptr[h_lane + 8], s2 = sptr[h_lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    constexpr int32_t SLOTS = (MODE == 0) ? 3 : ((MODE == 2) ? 2 : 1);
    int32_t total_tasks = streams * SLOTS;
    int64_t tok_base_row = (int64_t)tok * streams;
    int32_t in_row_u4 = SLOTS * 96;
    uint4* sin_u4 = smem_in[warp];
    uint4* sout_u4 = smem_out[warp];
    uint2* sout_u2 = reinterpret_cast<uint2*>(sout_u4);

    for (int32_t task = warp; task < total_tasks; task += 8) {
        int32_t s = task / SLOTS;
        int32_t slot = task - s * SLOTS;
        int64_t row = tok_base_row + s;
        const uint4* g_in = reinterpret_cast<const uint4*>(buf) + row * in_row_u4 + slot * 96;

        // 100% coalesced 128-bit load of 1536 bytes (96 uint4s = 3 per lane)
        sin_u4[lane] = g_in[lane];
        sin_u4[lane + 32] = g_in[lane + 32];
        sin_u4[lane + 64] = g_in[lane + 64];
        __syncwarp();

        bool is_v = (MODE == 0 && slot == 2) || (MODE == 2 && slot == 1);
        if (is_v) {
            // Fast 100% coalesced V cast: 24 elements per lane (3 uint4 -> 3 uint2 = 24 FP8 bytes)
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                int32_t idx_u4 = lane + k * 32;
                uint4 v = sin_u4[idx_u4];
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
                uint8_t o[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(bp[i]);
                    __nv_fp8_e4m3 a(fminf(fmaxf(f.x * v_inv_scale, -448.0f), 448.0f));
                    __nv_fp8_e4m3 b(fminf(fmaxf(f.y * v_inv_scale, -448.0f), 448.0f));
                    o[2 * i] = *reinterpret_cast<const uint8_t*>(&a);
                    o[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b);
                }
                sout_u2[idx_u4] = *reinterpret_cast<const uint2*>(o);
            }
            __syncwarp();
            uint4* g_out = reinterpret_cast<uint4*>(out_v) + row * 48;
            g_out[lane] = sout_u4[lane];
            if (lane < 16) g_out[lane + 32] = sout_u4[lane + 32];
        } else {
            // Q or K: 4 lanes per head in SMEM
            bool is_q = (MODE == 1) || (MODE == 0 && slot == 0);
            const uint4* hptr = sin_u4 + h_in_row * 12;
            uint4 v0 = hptr[h_lane], v1 = hptr[h_lane + 4], v2 = hptr[h_lane + 8];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            float2 f0[4], f1[4], f2[4];
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f0[i] = __bfloat1622float2(b0[i]);
                f1[i] = __bfloat1622float2(b1[i]);
                f2[i] = __bfloat1622float2(b2[i]);
                sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                     + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                     + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
            float inv = rsqrtf(fmaxf(sum, 1e-24f)) * (is_q ? smem_exp_scale[h_in_row] : 16.0f);
            uint8_t o0[8], o1[8], o2[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float e0 = f0[i].x * inv, r0 = f0[i].y * inv;
                __nv_fp8_e4m3 a0(fminf(fmaxf(e0 * cf0[i] - r0 * sf0[i], -448.0f), 448.0f));
                __nv_fp8_e4m3 q0b(fminf(fmaxf(e0 * sf0[i] + r0 * cf0[i], -448.0f), 448.0f));
                o0[2 * i] = *reinterpret_cast<const uint8_t*>(&a0);
                o0[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&q0b);
                float e1 = f1[i].x * inv, r1 = f1[i].y * inv;
                __nv_fp8_e4m3 a1(fminf(fmaxf(e1 * cf1[i] - r1 * sf1[i], -448.0f), 448.0f));
                __nv_fp8_e4m3 q1b(fminf(fmaxf(e1 * sf1[i] + r1 * cf1[i], -448.0f), 448.0f));
                o1[2 * i] = *reinterpret_cast<const uint8_t*>(&a1);
                o1[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&q1b);
                float e2 = f2[i].x * inv, r2 = f2[i].y * inv;
                __nv_fp8_e4m3 a2(fminf(fmaxf(e2 * cf2[i] - r2 * sf2[i], -448.0f), 448.0f));
                __nv_fp8_e4m3 q2b(fminf(fmaxf(e2 * sf2[i] + r2 * cf2[i], -448.0f), 448.0f));
                o2[2 * i] = *reinterpret_cast<const uint8_t*>(&a2);
                o2[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&q2b);
            }
            uint2* ohptr = sout_u2 + h_in_row * 12;
            ohptr[h_lane] = *reinterpret_cast<const uint2*>(o0);
            ohptr[h_lane + 4] = *reinterpret_cast<const uint2*>(o1);
            ohptr[h_lane + 8] = *reinterpret_cast<const uint2*>(o2);
            __syncwarp();
            uint4* g_out = reinterpret_cast<uint4*>(is_q ? out_q : out_k) + row * 48;
            g_out[lane] = sout_u4[lane];
            if (lane < 16) g_out[lane + 32] = sout_u4[lane + 32];
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_qknorm_rope_to_fp8_d96(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    torch::Tensor out_q_fp8,
    torch::Tensor out_k_fp8,
    torch::Tensor out_v_fp8,
    int64_t streams,
    int64_t num_heads,
    int64_t mode,
    double v_inv_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf.device());
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf.numel() / ((int64_t)slots * num_heads * 96);
    int32_t tokens = (int32_t)(rows / streams);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(buf.data_ptr());
    uint8_t* qp = reinterpret_cast<uint8_t*>(out_q_fp8.data_ptr());
    uint8_t* kp = reinterpret_cast<uint8_t*>(out_k_fp8.data_ptr());
    uint8_t* vp = reinterpret_cast<uint8_t*>(out_v_fp8.data_ptr());
    if (mode == 0) {
        launch_maybe_pdl(qknorm_rope_to_fp8_d96_kernel<0>, dim3(tokens), dim3(256), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
            qp, kp, vp, (int32_t)streams, (int32_t)num_heads, (float)v_inv_scale);
    } else if (mode == 1) {
        launch_maybe_pdl(qknorm_rope_to_fp8_d96_kernel<1>, dim3(tokens), dim3(256), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
            qp, kp, vp, (int32_t)streams, (int32_t)num_heads, (float)v_inv_scale);
    } else {
        launch_maybe_pdl(qknorm_rope_to_fp8_d96_kernel<2>, dim3(tokens), dim3(256), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
            qp, kp, vp, (int32_t)streams, (int32_t)num_heads, (float)v_inv_scale);
    }
}

template <int S_MAX>
__global__ void nvfp4_depth_readout_rms_quant_d768_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int32_t T,
    int32_t L,
    int32_t S,
    int64_t sf_stride,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    extern __shared__ uint4 smem_u4[];
    int32_t t = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t total_u4 = S * 96;
    const uint4* src = reinterpret_cast<const uint4*>(states + (int64_t)t * S * 768);
    for (int32_t i = tid; i < total_u4; i += blockDim.x) {
        smem_u4[i] = src[i];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    for (int32_t l = warp; l < L; l += 8) {
        float ro[S_MAX];
        #pragma unroll
        for (int s = 0; s < S_MAX; ++s) {
            ro[s] = (s < S) ? readout[l * S + s] : 0.0f;
        }
        float2 acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        for (int s = 0; s < S; ++s) {
            float w = ro[s];
            uint4 v0 = smem_u4[s * 96 + lane];
            uint4 v1 = smem_u4[s * 96 + lane + 32];
            uint4 v2 = smem_u4[s * 96 + lane + 64];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                float2 f2 = __bfloat1622float2(b2[i]);
                acc0[i].x += w * f0.x; acc0[i].y += w * f0.y;
                acc1[i].x += w * f1.x; acc1[i].y += w * f1.y;
                acc2[i].x += w * f2.x; acc2[i].y += w * f2.y;
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc0[i].x *= scale; acc0[i].y *= scale;
            acc1[i].x *= scale; acc1[i].y *= scale;
            acc2[i].x *= scale; acc2[i].y *= scale;
        }
        uint32_t q0, q1, q2;
        uint8_t sf0, sf1, sf2;
        warp_quant_8_to_fp4(acc0, inv_global_scale, q0, sf0);
        warp_quant_8_to_fp4(acc1, inv_global_scale, q1, sf1);
        warp_quant_8_to_fp4(acc2, inv_global_scale, q2, sf2);

        uint32_t* qp = reinterpret_cast<uint32_t*>(q_out + ((int64_t)l * T + t) * 384);
        qp[lane] = q0; qp[lane + 32] = q1; qp[lane + 64] = q2;
        if ((lane & 1) == 0) {
            int32_t c0 = lane >> 1;
            uint8_t* sp = s_out + (int64_t)l * sf_stride;
            sp[nvfp4_sf_offset(t, c0, 12)] = sf0;
            sp[nvfp4_sf_offset(t, c0 + 16, 12)] = sf1;
            sp[nvfp4_sf_offset(t, c0 + 32, 12)] = sf2;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_depth_readout_rms_quant_d768(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double eps,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(states.device());
    int32_t T = (int32_t)states.size(0);
    int32_t S = (int32_t)states.size(1);
    int32_t L = (int32_t)q_out.size(0);
    int64_t sf_stride = s_out.stride(0);
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    size_t smem = (size_t)S * 96 * sizeof(uint4);
    nvfp4_depth_readout_rms_quant_d768_kernel<16><<<T, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
        readout.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        T, L, S, sf_stride, (float)eps, (float)inv_global_scale);
    int64_t T_pad = ((T + 127) / 128) * 128;
    if (T_pad > T) {
        for (int32_t l = 0; l < L; ++l) {
            zero_sf_tail(reinterpret_cast<uint8_t*>(s_out.data_ptr()) + (int64_t)l * sf_stride, T, 12, stream);
        }
    }
}

template <int S_MAX>
__global__ void nvfp4_depth_readout_rms_fp8_d768_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    uint8_t* __restrict__ out_fp8,
    int32_t T,
    int32_t L,
    int32_t S,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    extern __shared__ uint4 smem_u4[];
    int32_t t = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t total_u4 = S * 96;
    const uint4* src = reinterpret_cast<const uint4*>(states + (int64_t)t * S * 768);
    for (int32_t i = tid; i < total_u4; i += blockDim.x) smem_u4[i] = src[i];
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    for (int32_t l = warp; l < L; l += 8) {
        float ro[S_MAX];
        #pragma unroll
        for (int s = 0; s < S_MAX; ++s) ro[s] = (s < S) ? readout[l * S + s] : 0.0f;
        float2 acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        for (int s = 0; s < S; ++s) {
            float w = ro[s];
            uint4 v0 = smem_u4[s * 96 + lane];
            uint4 v1 = smem_u4[s * 96 + lane + 32];
            uint4 v2 = smem_u4[s * 96 + lane + 64];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                float2 f2 = __bfloat1622float2(b2[i]);
                acc0[i].x += w * f0.x; acc0[i].y += w * f0.y;
                acc1[i].x += w * f1.x; acc1[i].y += w * f1.y;
                acc2[i].x += w * f2.x; acc2[i].y += w * f2.y;
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        float sc = rsqrtf(sum_sq * (1.0f / 768.0f) + eps) * inv_scale;
        uint8_t o0[8], o1[8], o2[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 a0(fminf(fmaxf(acc0[i].x * sc, -448.0f), 448.0f));
            __nv_fp8_e4m3 b0(fminf(fmaxf(acc0[i].y * sc, -448.0f), 448.0f));
            o0[2 * i] = *reinterpret_cast<const uint8_t*>(&a0);
            o0[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b0);
            __nv_fp8_e4m3 a1(fminf(fmaxf(acc1[i].x * sc, -448.0f), 448.0f));
            __nv_fp8_e4m3 b1(fminf(fmaxf(acc1[i].y * sc, -448.0f), 448.0f));
            o1[2 * i] = *reinterpret_cast<const uint8_t*>(&a1);
            o1[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b1);
            __nv_fp8_e4m3 a2(fminf(fmaxf(acc2[i].x * sc, -448.0f), 448.0f));
            __nv_fp8_e4m3 b2(fminf(fmaxf(acc2[i].y * sc, -448.0f), 448.0f));
            o2[2 * i] = *reinterpret_cast<const uint8_t*>(&a2);
            o2[2 * i + 1] = *reinterpret_cast<const uint8_t*>(&b2);
        }
        uint2* dst = reinterpret_cast<uint2*>(out_fp8 + ((int64_t)l * T + t) * 768);
        dst[lane] = *reinterpret_cast<const uint2*>(o0);
        dst[lane + 32] = *reinterpret_cast<const uint2*>(o1);
        dst[lane + 64] = *reinterpret_cast<const uint2*>(o2);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_depth_readout_rms_fp8_d768(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(states.device());
    int32_t T = (int32_t)states.size(0);
    int32_t S = (int32_t)states.size(1);
    int32_t L = (int32_t)out_fp8.size(0);
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    size_t smem = (size_t)S * 96 * sizeof(uint4);
    nvfp4_depth_readout_rms_fp8_d768_kernel<16><<<T, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
        readout.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        T, L, S, (float)eps, (float)inv_scale);
}

static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp8_bmm_algos;

void nvfp4_fp8_bmm_bf16(
    torch::Tensor a_fp8,
    torch::Tensor b_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out) {
    c10::cuda::CUDAGuard device_guard(a_fp8.device());
    int32_t B = (int32_t)a_fp8.size(0);
    int64_t M = a_fp8.size(1);
    int64_t K = a_fp8.size(2);
    int64_t N = b_fp8.size(1);
    if (B == 0 || M == 0 || N == 0) return;
    int dev = a_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int8_t fa = 1;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    const void* sa = scale_a.data_ptr();
    const void* sb = scale_b.data_ptr();
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));

    cublasLtMatrixLayoutOpaque_t a_b, b_b, c_b;
    cublasLtMatrixLayoutInit(&a_b, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutInit(&b_b, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutInit(&c_b, CUDA_R_16BF, N, M, N);
    int64_t sa_st = b_fp8.stride(0), sb_st = a_fp8.stride(0), sc_st = out.stride(0);
    cublasLtMatrixLayoutSetAttribute(&a_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
    cublasLtMatrixLayoutSetAttribute(&b_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
    cublasLtMatrixLayoutSetAttribute(&c_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
    cublasLtMatrixLayoutSetAttribute(&a_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa_st, sizeof(sa_st));
    cublasLtMatrixLayoutSetAttribute(&b_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb_st, sizeof(sb_st));
    cublasLtMatrixLayoutSetAttribute(&c_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc_st, sizeof(sc_st));

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    AlgoKey akey{dev, 30 + B, N, K, bucket_m(M)};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto it = g_fp8_bmm_algos.find(akey);
        if (it != g_fp8_bmm_algos.end()) { algo = it->second; have_algo = true; }
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(handle, desc, &alpha, b_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, out.data_ptr(), &c_b, out.data_ptr(), &c_b, &algo, aux.ws[0], g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreferenceInit(&pref_buf);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t heur;
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, &a_b, &b_b, &c_b, &c_b, &pref_buf, 1, &heur, &ret);
        TORCH_CHECK(ret > 0, "nvfp4_fp8_bmm_bf16 heuristic failed");
        st = cublasLtMatmul(handle, desc, &alpha, b_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, out.data_ptr(), &c_b, out.data_ptr(), &c_b, &heur.algo, aux.ws[0], g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "nvfp4_fp8_bmm_bf16 failed");
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_fp8_bmm_algos[akey] = heur.algo;
        }
    }
}

static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4_bmm_algos;

void nvfp4_bmm_strided_bf16(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    double alpha,
    torch::Tensor out) {
    c10::cuda::CUDAGuard device_guard(a_q.device());
    int64_t L = a_q.size(0);
    int64_t M = a_q.size(1);
    int64_t K = a_q.size(2) * 2;
    int64_t N = b_q.size(1);
    if (L == 0 || M == 0 || N == 0) return;
    int dev = a_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    // Note: VEC16_UE4M3 does not support strided-batched scale pointers, so launch L layers across 4 concurrent streams
    // with one uniform cached algo!
    const uint8_t* aq_base = reinterpret_cast<const uint8_t*>(a_q.data_ptr());
    const uint8_t* as_base = reinterpret_cast<const uint8_t*>(a_s.data_ptr());
    const uint8_t* bq_base = reinterpret_cast<const uint8_t*>(b_q.data_ptr());
    const uint8_t* bs_base = reinterpret_cast<const uint8_t*>(b_s.data_ptr());
    __nv_bfloat16* o_base = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    int64_t aq_st = a_q.stride(0), as_st = a_s.stride(0);
    int64_t bq_st = b_q.stride(0), bs_st = b_s.stride(0);
    int64_t o_st = out.stride(0);

    // First layer primes the algo cache on main_s before fanning out across 4 streams (avoids autotune lock contention).
    run_cublaslt_nvfp4_ptr(
        handle, main_s, dev, aux.ws[0],
        aq_base, as_base, bq_base, bs_base,
        o_base, o_base, M, N, K, (float)alpha, 0.0f, false);
    if (L == 1) return;

    int ns = 4;
    cudaEventRecord(aux.ev_start, main_s);
    for (int i = 1; i < ns; ++i) cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
    for (int64_t l = 1; l < L; ++l) {
        int si = (int)(l % ns);
        cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
        run_cublaslt_nvfp4_ptr(
            handle, st, dev, aux.ws[si],
            aq_base + l * aq_st, as_base + l * as_st,
            bq_base + l * bq_st, bs_base + l * bs_st,
            o_base + l * o_st, o_base + l * o_st,
            M, N, K, (float)alpha, 0.0f, false);
    }
    for (int i = 1; i < ns; ++i) {
        cudaEventRecord(aux.ev_done[i], aux.streams[i]);
        cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
    }
}

void nvfp4_moe_ffn_bf16(
    torch::Tensor z_q,
    torch::Tensor z_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    double inv_h_global_scale,
    int64_t nstreams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t E = up_q.size(0);
    int64_t ffn = up_q.size(1);
    int64_t d = up_q.size(2) * 2;
    TORCH_CHECK((int64_t)ends.size() == E && (int64_t)up_alphas.size() == E && (int64_t)dn_alphas.size() == E);
    int64_t max_m = 0, prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        prev = ends[e];
    }
    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    auto h_bf16 = torch::empty({ns, max_m, ffn}, y_sorted.options());
    auto h_q = torch::empty({ns, max_m, ffn / 2}, z_q.options());
    int64_t h_rb = (max_m + 127) / 128;
    int64_t h_cb = ((ffn / 16) + 3) / 4;
    int64_t h_sf_stride = h_rb * h_cb * 512;
    auto h_s = torch::empty({ns, h_sf_stride}, z_s.options());

    int dev = z_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    const uint8_t* zq_base = reinterpret_cast<const uint8_t*>(z_q.data_ptr());
    const uint8_t* zs_base = reinterpret_cast<const uint8_t*>(z_s.data_ptr());
    const uint8_t* upq_base = reinterpret_cast<const uint8_t*>(up_q.data_ptr());
    const uint8_t* ups_base = reinterpret_cast<const uint8_t*>(up_s.data_ptr());
    int64_t up_s_stride = up_s.stride(0);
    const uint8_t* dnq_base = reinterpret_cast<const uint8_t*>(dn_q.data_ptr());
    const uint8_t* dns_base = reinterpret_cast<const uint8_t*>(dn_s.data_ptr());
    int64_t dn_s_stride = dn_s.stride(0);
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    __nv_bfloat16* hb_base = reinterpret_cast<__nv_bfloat16*>(h_bf16.data_ptr());
    uint8_t* hq_base = reinterpret_cast<uint8_t*>(h_q.data_ptr());
    uint8_t* hs_base = reinterpret_cast<uint8_t*>(h_s.data_ptr());

    int32_t d16 = (int32_t)(d / 16);
    int32_t d_cb = (d16 + 3) / 4;
    int32_t ffn16 = (int32_t)(ffn / 16);
    int32_t ffn_cb = (ffn16 + 3) / 4;
    int32_t ffn16_pad = ffn_cb * 4;

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }
    prev = 0;
    int64_t z_sf_off = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int si = (int)(e % ns);
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            __nv_bfloat16* hb = hb_base + (int64_t)si * max_m * ffn;
            uint8_t* hq = hq_base + (int64_t)si * max_m * (ffn / 2);
            uint8_t* hs = hs_base + (int64_t)si * h_sf_stride;

            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                zq_base + prev * (d / 2),
                zs_base + z_sf_off,
                upq_base + e * ffn * (d / 2),
                ups_base + e * up_s_stride,
                hb, hb, cnt, ffn, d, (float)up_alphas[e], 0.0f, false);

            int64_t cnt_pad = ((cnt + 127) / 128) * 128;
            int64_t total_pad = cnt_pad * ffn16_pad;
            int blocks = (int)((total_pad + 255) / 256);
            launch_maybe_pdl(
                nvfp4_quantize_bf16_kernel<true>, dim3(blocks), dim3(256), st, use_pdl,
                hb, hq, hs, cnt, cnt_pad, ffn16, ffn16_pad, ffn_cb, (float)inv_h_global_scale);

            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                hq, hs,
                dnq_base + e * d * (ffn / 2),
                dns_base + e * dn_s_stride,
                y_base + prev * d, y_base + prev * d, cnt, d, ffn, (float)dn_alphas[e], 0.0f, false);

            z_sf_off += ((cnt + 127) / 128) * d_cb * 512;
        }
        prev = ends[e];
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

// Fast FP8 attention front-end helpers for NVFP4 trunk (SM89+/SM100+/SM120 portable):
// Avoids 2-byte BF16 QKV round-trip by emitting FP8 directly from norm/combine -> FP8->FP8 QKV GEMM
// -> zero-SMEM FP8 QK-norm/RoPE -> 4-warp BM=64xBN=64 TMA FP8 attention -> fused NVFP4 output!
__device__ __forceinline__ uint32_t nv4_pack4_fp8(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 lo(make_float2(a, b));
    __nv_fp8x2_e4m3 hi(make_float2(c, d));
    return (uint32_t)(*reinterpret_cast<const uint16_t*>(&lo)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&hi)) << 16);
}

__device__ __forceinline__ uint2 nv4_pack8_fp8(const float2 f[4], float inv_s) {
    return make_uint2(
        nv4_pack4_fp8(f[0].x * inv_s, f[0].y * inv_s, f[1].x * inv_s, f[1].y * inv_s),
        nv4_pack4_fp8(f[2].x * inv_s, f[2].y * inv_s, f[3].x * inv_s, f[3].y * inv_s));
}

__device__ __forceinline__ void nv4_unpack8_fp8(uint2 v, float2 f[4]) {
    uint16_t u0 = (uint16_t)(v.x & 0xffffu);
    uint16_t u1 = (uint16_t)(v.x >> 16);
    uint16_t u2 = (uint16_t)(v.y & 0xffffu);
    uint16_t u3 = (uint16_t)(v.y >> 16);
    f[0] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u0));
    f[1] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u1));
    f[2] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u2));
    f[3] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u3));
}

static inline void compute_gm_div(int32_t d, uint32_t& mul_out, uint32_t& shift_out) {
    if (d <= 1) { mul_out = 1u; shift_out = 0u; return; }
    uint32_t l = 0;
    uint32_t v = (uint32_t)(d - 1);
    while (v > 0) { v >>= 1; ++l; }
    shift_out = l - 1u;
    uint64_t num = (1ULL << (32u + shift_out)) + (uint64_t)d - 1ULL;
    mul_out = (uint32_t)(num / (uint64_t)d);
}

__global__ void nvfp4_preshift_rmsnorm_d768_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_fp8,
    int32_t rows,
    int32_t streams,
    uint32_t s_mul,
    uint32_t s_shift,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t q = (int32_t)((__umulhi((uint32_t)row, s_mul)) >> s_shift);
        int32_t s = (streams == 1) ? 0 : (row - q * streams);
        const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)row * 768);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a0 = __bfloat1622float2(xb0[i]), b0 = __bfloat1622float2(sb0[i]);
            float2 a1 = __bfloat1622float2(xb1[i]), b1 = __bfloat1622float2(sb1[i]);
            float2 a2 = __bfloat1622float2(xb2[i]), b2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(a0.x + b0.x, a0.y + b0.y);
            f1[i] = make_float2(a1.x + b1.x, a1.y + b1.y);
            f2[i] = make_float2(a2.x + b2.x, a2.y + b2.y);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps) * inv_scale;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            f0[i].x *= scale * w0.x; f0[i].y *= scale * w0.y;
            f1[i].x *= scale * w1.x; f1[i].y *= scale * w1.y;
            f2[i].x *= scale * w2.x; f2[i].y *= scale * w2.y;
        }
        uint2* op = reinterpret_cast<uint2*>(out_fp8) + (int64_t)row * 96;
        op[lane] = nv4_pack8_fp8(f0, 1.0f);
        op[lane + 32] = nv4_pack8_fp8(f1, 1.0f);
        op[lane + 64] = nv4_pack8_fp8(f2, 1.0f);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_preshift_rmsnorm_d768_fp8(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    uint32_t smul, sshift;
    compute_gm_div((int32_t)streams, smul, sshift);
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_preshift_rmsnorm_d768_fp8_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        rows, (int32_t)streams, smul, sshift, (float)eps, (float)inv_scale);
}

template <bool HAS_ADD>
__global__ void nvfp4_residual_rmsnorm_shift_d768_fp8_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    uint8_t* __restrict__ out_fp8,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = (streams == 8) ? (row & 7) : (row % streams);
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        if constexpr (HAS_ADD) {
            const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
            uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
            uint4 ux0, ux1, ux2;
            __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
            __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
            __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x0 = __bfloat1622float2(xb0[i]), d0 = __bfloat1622float2(ab0[i]);
                float2 x1 = __bfloat1622float2(xb1[i]), d1 = __bfloat1622float2(ab1[i]);
                float2 x2 = __bfloat1622float2(xb2[i]), d2 = __bfloat1622float2(ab2[i]);
                uxb0[i] = __float22bfloat162_rn(make_float2(x0.x + d0.x, x0.y + d0.y));
                uxb1[i] = __float22bfloat162_rn(make_float2(x1.x + d1.x, x1.y + d1.y));
                uxb2[i] = __float22bfloat162_rn(make_float2(x2.x + d2.x, x2.y + d2.y));
                f0[i] = __bfloat1622float2(uxb0[i]);
                f1[i] = __bfloat1622float2(uxb1[i]);
                f2[i] = __bfloat1622float2(uxb2[i]);
                sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                        + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                        + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
            xp[lane] = ux0; xp[lane + 32] = ux1; xp[lane + 64] = ux2;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f0[i] = __bfloat1622float2(xb0[i]);
                f1[i] = __bfloat1622float2(xb1[i]);
                f2[i] = __bfloat1622float2(xb2[i]);
                sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                        + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                        + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(f0[i].x * scale * w0.x + sh0.x, f0[i].y * scale * w0.y + sh0.y);
            f1[i] = make_float2(f1[i].x * scale * w1.x + sh1.x, f1[i].y * scale * w1.y + sh1.y);
            f2[i] = make_float2(f2[i].x * scale * w2.x + sh2.x, f2[i].y * scale * w2.y + sh2.y);
        }
        uint2* op = reinterpret_cast<uint2*>(out_fp8) + (int64_t)row * 96;
        op[lane] = nv4_pack8_fp8(f0, inv_scale);
        op[lane + 32] = nv4_pack8_fp8(f1, inv_scale);
        op[lane + 64] = nv4_pack8_fp8(f2, inv_scale);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_residual_rmsnorm_shift_d768_fp8(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_add,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_p = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_p = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_p;
    if (has_add) {
        launch_maybe_pdl(nvfp4_residual_rmsnorm_shift_d768_fp8_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
            x_p, a_p, reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()), rows, (int32_t)streams, (float)eps, (float)inv_scale);
    } else {
        launch_maybe_pdl(nvfp4_residual_rmsnorm_shift_d768_fp8_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
            x_p, a_p, reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()), rows, (int32_t)streams, (float)eps, (float)inv_scale);
    }
}

__global__ void nvfp4_expand_init_norm_d768_fp8_kernel(
    const __nv_bfloat16* __restrict__ start_tok,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ out_fp8,
    int32_t tokens,
    int32_t streams,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t t = blockIdx.x * 8 + warp;
    if (t < tokens) {
        const uint4* tp = reinterpret_cast<const uint4*>(start_tok + (int64_t)t * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
        uint4 xv0 = tp[lane], xv1 = tp[lane + 32], xv2 = tp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(xb0[i]); f1[i] = __bfloat1622float2(xb1[i]); f2[i] = __bfloat1622float2(xb2[i]);
            sum_sq += f0[i].x*f0[i].x + f0[i].y*f0[i].y + f1[i].x*f1[i].x + f1[i].y*f1[i].y + f2[i].x*f2[i].x + f2[i].y*f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        float2 n0[4], n1[4], n2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]), w1 = __bfloat1622float2(wb1[i]), w2 = __bfloat1622float2(wb2[i]);
            n0[i] = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            n1[i] = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            n2[i] = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
        }
        for (int32_t s = 0; s < streams; ++s) {
            int64_t row = (int64_t)t * streams + s;
            uint4* oxp = reinterpret_cast<uint4*>(out_x + row * 768);
            oxp[lane] = xv0; oxp[lane + 32] = xv1; oxp[lane + 64] = xv2;
            const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
            uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
            const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
            const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
            const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
            float2 o0[4], o1[4], o2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sh0 = __bfloat1622float2(sb0[i]), sh1 = __bfloat1622float2(sb1[i]), sh2 = __bfloat1622float2(sb2[i]);
                o0[i] = make_float2(n0[i].x + sh0.x, n0[i].y + sh0.y);
                o1[i] = make_float2(n1[i].x + sh1.x, n1[i].y + sh1.y);
                o2[i] = make_float2(n2[i].x + sh2.x, n2[i].y + sh2.y);
            }
            uint2* op = reinterpret_cast<uint2*>(out_fp8) + row * 96;
            op[lane] = nv4_pack8_fp8(o0, inv_scale);
            op[lane + 32] = nv4_pack8_fp8(o1, inv_scale);
            op[lane + 64] = nv4_pack8_fp8(o2, inv_scale);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_expand_init_norm_d768_fp8(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(start_tok.device());
    int32_t tokens = (int32_t)(start_tok.numel() / 768);
    if (tokens == 0) return;
    int blocks = (tokens + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_expand_init_norm_d768_fp8_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(start_tok.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        tokens, (int32_t)streams, (float)eps, (float)inv_scale);
}

template <bool HAS_RES>
__global__ void nvfp4_moe_combine_next_norm_d768_fp8_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_shift,
    __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ out_fp8,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = (streams == 8) ? (row & 7) : (row % streams);
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];
        const uint4* y0p = reinterpret_cast<const uint4*>(y_sorted + p0 * 768);
        const uint4* y1p = reinterpret_cast<const uint4*>(y_sorted + p1 * 768);
        const uint4* dp = reinterpret_cast<const uint4*>(dense + (int64_t)row * 768);
        uint4* oxp = reinterpret_cast<uint4*>(out_x + (int64_t)row * 768);

        uint4 a0 = y0p[lane], a1 = y0p[lane + 32], a2 = y0p[lane + 64];
        uint4 b0 = y1p[lane], b1 = y1p[lane + 32], b2 = y1p[lane + 64];
        uint4 d0 = dp[lane],  d1 = dp[lane + 32],  d2 = dp[lane + 64];
        uint4 x0, x1, x2;
        if constexpr (HAS_RES) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_in + (int64_t)row * 768);
            x0 = xp[lane]; x1 = xp[lane + 32]; x2 = xp[lane + 64];
        }
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
        const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
        const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
        const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&b2);
        const __nv_bfloat162* db0 = reinterpret_cast<const __nv_bfloat162*>(&d0);
        const __nv_bfloat162* db1 = reinterpret_cast<const __nv_bfloat162*>(&d1);
        const __nv_bfloat162* db2 = reinterpret_cast<const __nv_bfloat162*>(&d2);
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&x2);

        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa0 = __bfloat1622float2(ab0[i]), fb0 = __bfloat1622float2(bb0[i]), fd0 = __bfloat1622float2(db0[i]);
            float2 fa1 = __bfloat1622float2(ab1[i]), fb1 = __bfloat1622float2(bb1[i]), fd1 = __bfloat1622float2(db1[i]);
            float2 fa2 = __bfloat1622float2(ab2[i]), fb2 = __bfloat1622float2(bb2[i]), fd2 = __bfloat1622float2(db2[i]);
            float2 s0 = make_float2(fd0.x + w0 * fa0.x + w1 * fb0.x, fd0.y + w0 * fa0.y + w1 * fb0.y);
            float2 s1 = make_float2(fd1.x + w0 * fa1.x + w1 * fb1.x, fd1.y + w0 * fa1.y + w1 * fb1.y);
            float2 s2 = make_float2(fd2.x + w0 * fa2.x + w1 * fb2.x, fd2.y + w0 * fa2.y + w1 * fb2.y);
            if constexpr (HAS_RES) {
                float2 fx0 = __bfloat1622float2(xb0[i]);
                float2 fx1 = __bfloat1622float2(xb1[i]);
                float2 fx2 = __bfloat1622float2(xb2[i]);
                s0.x += fx0.x; s0.y += fx0.y;
                s1.x += fx1.x; s1.y += fx1.y;
                s2.x += fx2.x; s2.y += fx2.y;
            }
            uxb0[i] = __float22bfloat162_rn(s0);
            uxb1[i] = __float22bfloat162_rn(s1);
            uxb2[i] = __float22bfloat162_rn(s2);
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        oxp[lane] = ux0; oxp[lane + 32] = ux1; oxp[lane + 64] = ux2;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        const uint4* wp = reinterpret_cast<const uint4*>(next_norm_w);
        const uint4* sp = reinterpret_cast<const uint4*>(next_shift + (int64_t)s * 768);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 nw0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 nw1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 nw2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(f0[i].x * scale * nw0.x + sh0.x, f0[i].y * scale * nw0.y + sh0.y);
            f1[i] = make_float2(f1[i].x * scale * nw1.x + sh1.x, f1[i].y * scale * nw1.y + sh1.y);
            f2[i] = make_float2(f2[i].x * scale * nw2.x + sh2.x, f2[i].y * scale * nw2.y + sh2.y);
        }
        uint2* op = reinterpret_cast<uint2*>(out_fp8) + (int64_t)row * 96;
        op[lane] = nv4_pack8_fp8(f0, inv_scale);
        op[lane + 32] = nv4_pack8_fp8(f1, inv_scale);
        op[lane + 64] = nv4_pack8_fp8(f2, inv_scale);
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_combine_next_norm_d768_fp8(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor x_in,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_res,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    int32_t rows = (int32_t)(dense.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto go = [&](auto fn) {
        launch_maybe_pdl(
            fn, dim3(blocks), dim3(256), stream, use_pdl,
            reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
            inv_order.data_ptr<int32_t>(),
            weights.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
            rows, (int32_t)streams, (float)eps, (float)inv_scale);
    };
    if (has_res) go(nvfp4_moe_combine_next_norm_d768_fp8_kernel<true>);
    else go(nvfp4_moe_combine_next_norm_d768_fp8_kernel<false>);
}

// Zero-SMEM-row in-place FP8 QK-norm + RoPE for head_dim == 96, num_heads == 8 (max occupancy on GB300 & sm120!).
template <int KIND, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_qknorm_rope_fp8_nosmem_d96_kernel(
    uint8_t* __restrict__ buf_fp8,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t streams) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    for (int i = tid; i < 48; i += WARPS * 32) {
        smem_cos[i] = cos_tbl[(int64_t)tok * 48 + i];
        smem_sin[i] = sin_tbl[(int64_t)tok * 48 + i];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t h = lane >> 2;
    int32_t hl = lane & 3;
    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[hl],     s0 = sptr[hl];
    float4 c1 = cptr[hl + 4], s1 = sptr[hl + 4];
    float4 c2 = cptr[hl + 8], s2 = sptr[hl + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    constexpr int32_t SLOTS = (KIND == 0) ? 3 : ((KIND == 2) ? 2 : 1);
    int64_t tok_base_u2 = (int64_t)tok * streams * SLOTS * 96;

    auto proc = [&](uint2* slot_u2) {
        uint2* hptr = slot_u2 + h * 12;
        float2 f0[4], f1[4], f2[4];
        nv4_unpack8_fp8(hptr[hl], f0);
        nv4_unpack8_fp8(hptr[hl + 4], f1);
        nv4_unpack8_fp8(hptr[hl + 8], f2);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f)) * 256.0f;
        float2 o0[4], o1[4], o2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, od0 = f0[i].y * inv;
            o0[i] = make_float2(e0 * cf0[i] - od0 * sf0[i], e0 * sf0[i] + od0 * cf0[i]);
            float e1 = f1[i].x * inv, od1 = f1[i].y * inv;
            o1[i] = make_float2(e1 * cf1[i] - od1 * sf1[i], e1 * sf1[i] + od1 * cf1[i]);
            float e2 = f2[i].x * inv, od2 = f2[i].y * inv;
            o2[i] = make_float2(e2 * cf2[i] - od2 * sf2[i], e2 * sf2[i] + od2 * cf2[i]);
        }
        hptr[hl]     = nv4_pack8_fp8(o0, 1.0f);
        hptr[hl + 4] = nv4_pack8_fp8(o1, 1.0f);
        hptr[hl + 8] = nv4_pack8_fp8(o2, 1.0f);
    };

    for (int32_t s = warp; s < streams; s += WARPS) {
        uint2* row_u2 = reinterpret_cast<uint2*>(buf_fp8) + tok_base_u2 + (int64_t)s * SLOTS * 96;
        if constexpr (KIND == 0) {
            proc(row_u2);
            proc(row_u2 + 96);
        } else {
            proc(row_u2);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_qknorm_rope_fp8_nosmem_d96(
    torch::Tensor buf_fp8,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t streams,
    int64_t mode,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf_fp8.device());
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf_fp8.numel() / ((int64_t)slots * 768);
    int32_t tokens = (int32_t)(rows / streams);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* bp = reinterpret_cast<uint8_t*>(buf_fp8.data_ptr());
    if (mode == 0) {
        launch_maybe_pdl(nvfp4_qknorm_rope_fp8_nosmem_d96_kernel<0, 1>, dim3(tokens), dim3(32), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), (int32_t)streams);
    } else if (mode == 1) {
        launch_maybe_pdl(nvfp4_qknorm_rope_fp8_nosmem_d96_kernel<1, 1>, dim3(tokens), dim3(32), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), (int32_t)streams);
    } else {
        launch_maybe_pdl(nvfp4_qknorm_rope_fp8_nosmem_d96_kernel<2, 4>, dim3(tokens), dim3(128), stream, use_pdl,
            bp, cos.data_ptr<float>(), sin.data_ptr<float>(), (int32_t)streams);
    }
}

static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_nv4_fp8_algos;

void nvfp4_fp8_gemm_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out_fp8,
    torch::Tensor scale_d) {
    c10::cuda::CUDAGuard device_guard(a_fp8.device());
    int64_t M = a_fp8.size(0), K = a_fp8.size(1), N = b_t_fp8.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int8_t fa = 1;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    const void* sa = scale_a.data_ptr();
    const void* sb = scale_b.data_ptr();
    const void* sd = scale_d.data_ptr();
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sd, sizeof(sd));

    cublasLtMatrixLayoutOpaque_t a_b, b_b, c_b, d_b;
    cublasLtMatrixLayoutInit(&a_b, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutInit(&b_b, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutInit(&c_b, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutInit(&d_b, CUDA_R_8F_E4M3, N, M, N);

    AlgoKey akey{dev, 90, N, K, bucket_m(M)};
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto it = g_nv4_fp8_algos.find(akey);
        if (it != g_nv4_fp8_algos.end()) { algo = it->second; have_algo = true; }
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, nullptr, &c_b, out_fp8.data_ptr(), &d_b, &algo, aux.ws[0], g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreferenceInit(&pref_buf);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int MAX_A = 24;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, &a_b, &b_b, &c_b, &d_b, &pref_buf, MAX_A, heur, &returned);
        TORCH_CHECK(returned > 0, "nvfp4_fp8_gemm_s returned 0 algos");
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto it = g_nv4_fp8_algos.find(akey);
            if (it != g_nv4_fp8_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, nullptr, &c_b, out_fp8.data_ptr(), &d_b, &it->second, aux.ws[0], g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return;
            }
            float best_ms = 1e30f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int i = 0; i < returned; ++i) {
                cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, nullptr, &c_b, out_fp8.data_ptr(), &d_b, &heur[i].algo, aux.ws[0], g_lt_ws_bytes, stream);
                if (tst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, nullptr, &c_b, out_fp8.data_ptr(), &d_b, &heur[i].algo, aux.ws[0], g_lt_ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, nullptr, &c_b, out_fp8.data_ptr(), &d_b, &heur[best_idx].algo, aux.ws[0], g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "nvfp4_fp8_gemm_s failed: ", (int)st);
            g_nv4_fp8_algos[akey] = heur[best_idx].algo;
            return;
        }
        st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, nullptr, &c_b, out_fp8.data_ptr(), &d_b, &heur[best_idx].algo, aux.ws[0], g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "nvfp4_fp8_gemm_s failed: ", (int)st);
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_nv4_fp8_algos[akey] = heur[best_idx].algo;
        }
    }
}

void nvfp4_fp8_gemm_bf16_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out_bf16,
    torch::Tensor c_in,
    bool has_c) {
    c10::cuda::CUDAGuard device_guard(a_fp8.device());
    int64_t M = a_fp8.size(0), K = a_fp8.size(1), N = b_t_fp8.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int8_t fa = 1;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    const void* sa = scale_a.data_ptr();
    const void* sb = scale_b.data_ptr();
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));

    cublasLtMatrixLayoutOpaque_t a_b, b_b, c_b;
    cublasLtMatrixLayoutInit(&a_b, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutInit(&b_b, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutInit(&c_b, CUDA_R_16BF, N, M, N);

    AlgoKey akey{dev, has_c ? 92 : 91, N, K, bucket_m(M)};
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto it = g_nv4_fp8_algos.find(akey);
        if (it != g_nv4_fp8_algos.end()) { algo = it->second; have_algo = true; }
    }
    float alpha = 1.0f, beta = has_c ? 1.0f : 0.0f;
    const void* c_ptr = has_c ? c_in.data_ptr() : nullptr;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, c_ptr, &c_b, out_bf16.data_ptr(), &c_b, &algo, aux.ws[0], g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreferenceInit(&pref_buf);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int MAX_A = 24;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, &a_b, &b_b, &c_b, &c_b, &pref_buf, MAX_A, heur, &returned);
        TORCH_CHECK(returned > 0, "nvfp4_fp8_gemm_bf16_s returned 0 algos");
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto it = g_nv4_fp8_algos.find(akey);
            if (it != g_nv4_fp8_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, c_ptr, &c_b, out_bf16.data_ptr(), &c_b, &it->second, aux.ws[0], g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return;
            }
            void* tune_out = out_bf16.data_ptr();
            void* tmp_out = nullptr;
            if (has_c && c_ptr == tune_out) {
                if (cudaMalloc(&tmp_out, (size_t)M * N * sizeof(__nv_bfloat16)) == cudaSuccess) tune_out = tmp_out;
            }
            if (!has_c || c_ptr != tune_out) {
                float best_ms = 1e30f;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int i = 0; i < returned; ++i) {
                    cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, c_ptr, &c_b, tune_out, &c_b, &heur[i].algo, aux.ws[0], g_lt_ws_bytes, stream);
                    if (tst != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, stream);
                    for (int r = 0; r < 2; ++r) {
                        cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, c_ptr, &c_b, tune_out, &c_b, &heur[i].algo, aux.ws[0], g_lt_ws_bytes, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e30f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best_idx = i; }
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            if (tmp_out) cudaFree(tmp_out);
            st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, c_ptr, &c_b, out_bf16.data_ptr(), &c_b, &heur[best_idx].algo, aux.ws[0], g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "nvfp4_fp8_gemm_bf16_s failed: ", (int)st);
            g_nv4_fp8_algos[akey] = heur[best_idx].algo;
            return;
        }
        st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8.data_ptr(), &a_b, a_fp8.data_ptr(), &b_b, &beta, c_ptr, &c_b, out_bf16.data_ptr(), &c_b, &heur[best_idx].algo, aux.ws[0], g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "nvfp4_fp8_gemm_bf16_s failed: ", (int)st);
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_nv4_fp8_algos[akey] = heur[best_idx].algo;
        }
    }
}

static void run_nv4_fp8_bf16_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* a_fp8,
    const void* b_t_fp8,
    const void* sa,
    const void* sb,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int8_t fa = 1;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));

    cublasLtMatrixLayoutOpaque_t a_b, b_b, c_b;
    cublasLtMatrixLayoutInit(&a_b, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutInit(&b_b, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutInit(&c_b, CUDA_R_16BF, N, M, N);

    AlgoKey akey{dev, 91, N, K, bucket_m(M)};
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto it = g_nv4_fp8_algos.find(akey);
        if (it != g_nv4_fp8_algos.end()) { algo = it->second; have_algo = true; }
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8, &a_b, a_fp8, &b_b, &beta, nullptr, &c_b, out_bf16, &c_b, &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreferenceInit(&pref_buf);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int MAX_A = 24;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, &a_b, &b_b, &c_b, &c_b, &pref_buf, MAX_A, heur, &returned);
        TORCH_CHECK(returned > 0, "run_nv4_fp8_bf16_ptr returned 0 algos");
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto it = g_nv4_fp8_algos.find(akey);
            if (it != g_nv4_fp8_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8, &a_b, a_fp8, &b_b, &beta, nullptr, &c_b, out_bf16, &c_b, &it->second, ws, g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return;
            }
            float best_ms = 1e30f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int i = 0; i < returned; ++i) {
                cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, b_t_fp8, &a_b, a_fp8, &b_b, &beta, nullptr, &c_b, out_bf16, &c_b, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                if (tst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(handle, desc, &alpha, b_t_fp8, &a_b, a_fp8, &b_b, &beta, nullptr, &c_b, out_bf16, &c_b, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8, &a_b, a_fp8, &b_b, &beta, nullptr, &c_b, out_bf16, &c_b, &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "run_nv4_fp8_bf16_ptr failed: ", (int)st);
            g_nv4_fp8_algos[akey] = heur[best_idx].algo;
            return;
        }
        st = cublasLtMatmul(handle, desc, &alpha, b_t_fp8, &a_b, a_fp8, &b_b, &beta, nullptr, &c_b, out_bf16, &c_b, &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "run_nv4_fp8_bf16_ptr failed: ", (int)st);
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_nv4_fp8_algos[akey] = heur[best_idx].algo;
        }
    }
}

void nvfp4_moe_fp8_dn_bf16_s(
    torch::Tensor h_fp8,
    torch::Tensor scale_h,
    torch::Tensor dn_t_fp8,
    torch::Tensor dn_scale,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams) {
    c10::cuda::CUDAGuard device_guard(h_fp8.device());
    int64_t E = dn_t_fp8.size(0);
    int64_t d = dn_t_fp8.size(1);
    int64_t ffn = dn_t_fp8.size(2);
    int dev = h_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    int64_t starts[8], cnts[8];
    int64_t prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        starts[e] = prev;
        cnts[e] = ends[e] - prev;
        prev = ends[e];
    }
    int order_e[8];
    for (int64_t e = 0; e < E; ++e) order_e[e] = (int)e;
    for (int64_t i = 0; i < E; ++i) {
        for (int64_t j = i + 1; j < E; ++j) {
            if (cnts[order_e[j]] > cnts[order_e[i]]) std::swap(order_e[i], order_e[j]);
        }
    }
    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int64_t stream_load[4] = {0, 0, 0, 0};
    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
    }
    const uint8_t* h_base = reinterpret_cast<const uint8_t*>(h_fp8.data_ptr());
    const uint8_t* dn_base = reinterpret_cast<const uint8_t*>(dn_t_fp8.data_ptr());
    const float* sh_ptr = scale_h.data_ptr<float>();
    const float* dns_base = dn_scale.data_ptr<float>();
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    for (int64_t idx = 0; idx < E; ++idx) {
        int64_t e = order_e[idx];
        int64_t cnt = cnts[e];
        if (cnt > 0) {
            int si = 0;
            for (int i = 1; i < ns; ++i) {
                if (stream_load[i] < stream_load[si]) si = i;
            }
            stream_load[si] += cnt;
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            const float* sb_p = (dn_scale.numel() == 1) ? dns_base : (dns_base + e);
            run_nv4_fp8_bf16_ptr(
                handle, st, dev, aux.ws[si],
                h_base + starts[e] * ffn,
                dn_base + e * d * ffn,
                sh_ptr, sb_p,
                y_base + starts[e] * d,
                cnt, d, ffn);
        }
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

#else

void nvfp4_quantize_bf16(torch::Tensor, torch::Tensor, torch::Tensor, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gelu_quantize_bf16(torch::Tensor, torch::Tensor, torch::Tensor, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_gather_quantize_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gemm_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gemm_fp8out(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_qknorm_rope_fp8_inplace_d96(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gemm_fp4out_gelu(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_dispatch_e8(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_dispatch_e8_fto(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_ffn_fp4out_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_experts_bf16_gelu_quant(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, double, std::vector<int64_t>, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_dense_and_experts_fp4out(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_fused_qknorm_rope_self_d96(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_fused_qknorm_rope_cross_q_d96(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_qknorm_rope_to_fp8_d96(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_depth_readout_rms_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_depth_readout_rms_fp8_d768(torch::Tensor, torch::Tensor, torch::Tensor, double, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_fp8_bmm_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_bmm_strided_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, torch::Tensor) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_ffn_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, std::vector<int64_t>, double, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_preshift_rmsnorm_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_residual_rmsnorm_shift_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, bool, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_expand_init_norm_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_residual_rmsnorm_shift_router_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, double, bool, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_gather_packed_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_gather_packed_device_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_qknorm_rope_bf16_coal_d96(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_combine_add_x_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_combine_next_norm_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gelu_quant_16b(torch::Tensor, torch::Tensor, torch::Tensor, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_qknorm_rope_fp8_nosmem_d96(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_preshift_rmsnorm_d768_fp8(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_residual_rmsnorm_shift_d768_fp8(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, int64_t, bool, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_expand_init_norm_d768_fp8(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_combine_next_norm_d768_fp8(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, int64_t, bool, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_fp8_gemm_s(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_fp8_gemm_bf16_s(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_fp8_dn_bf16_s(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}

#endif
"""


def pdl_enabled(device: torch.device) -> bool:
    if os.environ.get("SPECENC_ENABLE_PDL", "0") != "1":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


def get_nvfp4_ops():
    global _MOD, _FAILED
    if _MOD is not None:
        return _MOD
    if _FAILED or not torch.cuda.is_available():
        return None
    with _LOCK:
        if _MOD is not None:
            return _MOD
        if _FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            cuda_flags = ["-O3", "--use_fast_math"]
            if major >= 10:
                arch_f = f"{major}{minor}a"
                cuda_flags.append(f"-gencode=arch=compute_{arch_f},code=sm_{arch_f}")
            _MOD = load_inline(
                name="specenc_nvfp4_ops_v9",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "inplace_gelu_bf16",
                    "moe_gather_bf16",
                    "moe_combine_add_bf16",
                    "qknorm_rope_inplace_bf16",
                    "depth_readout_unit_rms_bf16",
                    "kv_epilogue_rope_store_bf16",
                    "cublaslt_gemm_gelu",
                    "moe_cublaslt_ffn_bf16",
                    "preshift_rmsnorm_d768_bf16",
                    "residual_rmsnorm_shift_d768_bf16",
                    "moe_combine_next_norm_d768_bf16",
                    "router_top2_bf16",
                    "residual_rmsnorm_shift_router_d768_bf16",
                    "rmsnorm_bf16",
                    "expand_init_norm_d768_bf16",
                    "rope_tables_cuda",
                    "nvfp4_quantize_bf16",
                    "nvfp4_gelu_quantize_bf16",
                    "nvfp4_gelu_quant_16b",
                    "nvfp4_moe_gather_quantize_bf16",
                    "nvfp4_gemm_bf16",
                    "nvfp4_gemm_fp8out",
                    "nvfp4_qknorm_rope_fp8_inplace_d96",
                    "nvfp4_gemm_fp4out_gelu",
                    "nvfp4_moe_dispatch_e8",
                    "nvfp4_moe_dispatch_e8_fto",
                    "nvfp4_moe_ffn_fp4out_bf16",
                    "nvfp4_moe_experts_bf16_gelu_quant",
                    "nvfp4_moe_dense_and_experts_fp4out",
                    "nvfp4_fused_qknorm_rope_self_d96",
                    "nvfp4_fused_qknorm_rope_cross_q_d96",
                    "nvfp4_qknorm_rope_to_fp8_d96",
                    "nvfp4_depth_readout_rms_quant_d768",
                    "nvfp4_depth_readout_rms_fp8_d768",
                    "nvfp4_fp8_bmm_bf16",
                    "nvfp4_bmm_strided_bf16",
                    "nvfp4_moe_ffn_bf16",
                    "nvfp4_preshift_rmsnorm_quant_d768",
                    "nvfp4_residual_rmsnorm_shift_quant_d768",
                    "nvfp4_expand_init_norm_quant_d768",
                    "nvfp4_residual_rmsnorm_shift_router_quant_d768",
                    "nvfp4_moe_gather_packed_d768",
                    "nvfp4_moe_gather_packed_device_d768",
                    "nvfp4_qknorm_rope_bf16_coal_d96",
                    "nvfp4_moe_combine_add_x_bf16",
                    "nvfp4_moe_combine_next_norm_quant_d768",
                    "nvfp4_qknorm_rope_fp8_nosmem_d96",
                    "nvfp4_preshift_rmsnorm_d768_fp8",
                    "nvfp4_residual_rmsnorm_shift_d768_fp8",
                    "nvfp4_expand_init_norm_d768_fp8",
                    "nvfp4_moe_combine_next_norm_d768_fp8",
                    "nvfp4_fp8_gemm_s",
                    "nvfp4_fp8_gemm_bf16_s",
                    "nvfp4_moe_fp8_dn_bf16_s",
                ],
                extra_cuda_cflags=cuda_flags,
                extra_ldflags=["-lcublasLt"],
                verbose=False,
            )
        except Exception:
            _FAILED = True
            return None
    return _MOD
