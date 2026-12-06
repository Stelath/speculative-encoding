"""Native CUDA 13 NVFP4 runtime for RTX 5xxx (sm120) and Blackwell (sm100/sm103)."""

from __future__ import annotations

import math
import threading

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
    except Exception:
        _TensorDescriptor = None
except ImportError:  # pragma: no cover
    triton = None
    _TensorDescriptor = None

try:
    import cudnn as _cudnn
except ImportError:  # pragma: no cover
    _cudnn = None

from speculative_encoding.translator.model import unit_rms
from speculative_encoding.translator._cuda_ops_nvfp4 import get_nvfp4_ops, pdl_enabled

LOG2E = 1.4426950408889634
_TMA_CACHE: dict[int, bool] = {}
_CUDNN_TL = threading.local()


def _cudnn_nvfp4_supported(device: torch.device) -> bool:
    if _cudnn is None or device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def _cudnn_low_vram_mode() -> bool:
    return False


def _get_cudnn_handle(device: torch.device):
    handles = getattr(_CUDNN_TL, "handles", None)
    if handles is None:
        handles = {}
        _CUDNN_TL.handles = handles
    idx = device.index if device.index is not None else torch.cuda.current_device()
    h = handles.get(idx)
    if h is None:
        with torch.cuda.device(device):
            h = _cudnn.create_handle()
        handles[idx] = h
    return h


def _pad128(x: int) -> int:
    return ((x + 127) // 128) * 128


def _pad4(x: int) -> int:
    return ((x + 3) // 4) * 4


def _cudnn_pick_best_plan(g, vp, ws, handle, device: torch.device) -> int:
    n_plans = g.get_execution_plan_count()
    if n_plans <= 1 or torch.cuda.is_current_stream_capturing():
        return 0
    best_pi = 0
    best_ms = 1e30
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    for pi in range(min(n_plans, 24)):
        try:
            g.execute_plan_at_index(vp, ws, pi, handle=handle)
            e0.record()
            g.execute_plan_at_index(vp, ws, pi, handle=handle)
            g.execute_plan_at_index(vp, ws, pi, handle=handle)
            e1.record()
            e1.synchronize()
            ms = e0.elapsed_time(e1)
            if ms < best_ms:
                best_ms = ms
                best_pi = pi
        except Exception:
            continue
    return best_pi


def _get_cudnn_nvfp4_graphs(device: torch.device, rows: int, width: int, ffn_dim: int, experts: int):
    """Build & autotune cached cuDNN 9 graphs for NVFP4 dense_up+GELU->FP8, NVFP4 moe_up+GELU->FP8,
    and FP8 moe_dn->BF16 (zero host syncs!)."""

    cache = getattr(_CUDNN_TL, "graphs", None)
    if cache is None:
        cache = {}
        _CUDNN_TL.graphs = cache
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, rows, width, ffn_dim, experts)
    entry = cache.get(key)
    if entry is not None:
        return entry

    handle = _get_cudnn_handle(device)
    _cudnn.set_stream(handle, torch.cuda.current_stream(device).cuda_stream)
    E, K, N = experts, width, ffn_dim
    M_d = rows
    M_m = rows * 2
    sf_m_rows = ((M_m + 127) // 128 + E) * 128

    # 1. Dense UP: NVFP4(A) x NVFP4(W) * alpha -> gelu_approx_tanh * sd -> FP8(D)
    gd = _cudnn.pygraph(
        io_data_type=_cudnn.data_type.FLOAT,
        intermediate_data_type=_cudnn.data_type.FLOAT,
        compute_data_type=_cudnn.data_type.FLOAT,
    )
    da_a = gd.tensor(name="a", dim=[1, M_d, K], stride=[M_d * K, K, 1], data_type=_cudnn.data_type.FP4_E2M1)
    da_b = gd.tensor(name="b", dim=[1, K, N], stride=[K * N, 1, K], data_type=_cudnn.data_type.FP4_E2M1)
    da_sa = gd.tensor(
        name="sa", dim=[1, _pad128(M_d), _pad4(K // 16)],
        stride=[_pad128(M_d) * _pad4(K // 16), _pad4(K // 16), 1],
        data_type=_cudnn.data_type.FP8_E4M3, reordering_type=_cudnn.tensor_reordering.F8_128x4,
    )
    da_sb = gd.tensor(
        name="sb", dim=[1, _pad4(K // 16), _pad128(N)],
        stride=[_pad4(K // 16) * _pad128(N), 1, _pad4(K // 16)],
        data_type=_cudnn.data_type.FP8_E4M3, reordering_type=_cudnn.tensor_reordering.F8_128x4,
    )
    dq_a = gd.block_scale_dequantize(da_a, da_sa, block_size=[1, 16]); dq_a.set_data_type(_cudnn.data_type.FLOAT)
    dq_b = gd.block_scale_dequantize(da_b, da_sb, block_size=[16, 1]); dq_b.set_data_type(_cudnn.data_type.FLOAT)
    d_mm = gd.matmul(dq_a, dq_b, compute_data_type=_cudnn.data_type.FLOAT); d_mm.set_data_type(_cudnn.data_type.FLOAT)
    da_al = gd.tensor(name="al", dim=[1, 1, 1], stride=[1, 1, 1], data_type=_cudnn.data_type.FLOAT)
    d_sc = gd.mul(d_mm, da_al, compute_data_type=_cudnn.data_type.FLOAT); d_sc.set_data_type(_cudnn.data_type.FLOAT)
    d_ge = gd.gelu_approx_tanh(d_sc, compute_data_type=_cudnn.data_type.FLOAT); d_ge.set_data_type(_cudnn.data_type.FLOAT)
    da_sd = gd.tensor(name="sd", dim=[1, 1, 1], stride=[1, 1, 1], data_type=_cudnn.data_type.FLOAT)
    da_y = gd.mul(d_ge, da_sd, compute_data_type=_cudnn.data_type.FLOAT)
    da_y.set_output(True).set_data_type(_cudnn.data_type.FP8_E4M3).set_dim([1, M_d, N]).set_stride([M_d * N, N, 1])
    gd.validate(); gd.build_operation_graph()
    gd.create_execution_plans([_cudnn.heur_mode.A, _cudnn.heur_mode.FALLBACK])
    gd.check_support(); gd.build_plans(_cudnn.build_plan_policy.ALL)

    ws_bytes = max(gd.get_workspace_size(), 16)
    entry = {
        "gd": gd, "da_a": da_a, "da_b": da_b, "da_sa": da_sa, "da_sb": da_sb, "da_al": da_al, "da_sd": da_sd, "da_y": da_y, "gd_pi": -1,
        "gmu": None, "gmd": None,
    }
    if M_d <= 65536:
        # 2. Pure NVFP4 MoE UP (<=65K rows): NVFP4(tok) x NVFP4(W_up) * alpha -> gelu_approx_tanh -> NVFP4(H, HS)
        gmu = _cudnn.pygraph(
            io_data_type=_cudnn.data_type.FLOAT,
            intermediate_data_type=_cudnn.data_type.FLOAT,
            compute_data_type=_cudnn.data_type.FLOAT,
        )
        mu_t = gmu.tensor(name="tok", dim=[1, M_m, K], stride=[M_m * K, K, 1], data_type=_cudnn.data_type.FP4_E2M1)
        mu_w = gmu.tensor(name="wt", dim=[E, K, N], stride=[K * N, 1, K], data_type=_cudnn.data_type.FP4_E2M1)
        mu_fto = gmu.tensor(name="fto", dim=[E, 1, 1], stride=[1, 1, 1], data_type=_cudnn.data_type.INT32)
        mu_sa = gmu.tensor(
            name="sa", dim=[1, sf_m_rows, _pad4(K // 16)],
            stride=[sf_m_rows * _pad4(K // 16), _pad4(K // 16), 1],
            data_type=_cudnn.data_type.FP8_E4M3, reordering_type=_cudnn.tensor_reordering.F8_128x4,
        )
        mu_sb = gmu.tensor(
            name="sb", dim=[E, _pad4(K // 16), _pad128(N)],
            stride=[_pad4(K // 16) * _pad128(N), 1, _pad4(K // 16)],
            data_type=_cudnn.data_type.FP8_E4M3, reordering_type=_cudnn.tensor_reordering.F8_128x4,
        )
        mu_da = gmu.block_scale_dequantize(mu_t, mu_sa, block_size=[1, 16]); mu_da.set_data_type(_cudnn.data_type.FLOAT)
        mu_db = gmu.block_scale_dequantize(mu_w, mu_sb, block_size=[16, 1]); mu_db.set_data_type(_cudnn.data_type.FLOAT)
        mu_mm = gmu.moe_grouped_matmul(
            token=mu_da, weight=mu_db, first_token_offset=mu_fto,
            mode=_cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=_cudnn.data_type.FLOAT,
        )
        mu_mm.set_data_type(_cudnn.data_type.FLOAT)
        mu_al = gmu.tensor(name="al", dim=[1, 1, 1], stride=[1, 1, 1], data_type=_cudnn.data_type.FLOAT)
        mu_sc = gmu.mul(mu_mm, mu_al, compute_data_type=_cudnn.data_type.FLOAT); mu_sc.set_data_type(_cudnn.data_type.FLOAT)
        mu_ge = gmu.gelu_approx_tanh(mu_sc, compute_data_type=_cudnn.data_type.FLOAT); mu_ge.set_data_type(_cudnn.data_type.FLOAT)
        mu_yq, mu_ys = gmu.block_scale_quantize(mu_ge, block_size=16, axis=2)
        mu_yq.set_output(True).set_data_type(_cudnn.data_type.FP4_E2M1).set_dim([1, M_m, N]).set_stride([M_m * N, N, 1])
        mu_ys.set_output(True).set_data_type(_cudnn.data_type.FP8_E4M3).set_reordering_type(_cudnn.tensor_reordering.F8_128x4)
        gmu.validate(); gmu.build_operation_graph()
        gmu.create_execution_plans([_cudnn.heur_mode.A, _cudnn.heur_mode.FALLBACK])
        gmu.check_support(); gmu.build_plans(_cudnn.build_plan_policy.ALL)

        # 3. Pure NVFP4 MoE DN (<=65K rows): NVFP4(H, HS) x NVFP4(W_dn) * alpha -> BF16(Y)
        gmd = _cudnn.pygraph(
            io_data_type=_cudnn.data_type.FLOAT,
            intermediate_data_type=_cudnn.data_type.FLOAT,
            compute_data_type=_cudnn.data_type.FLOAT,
        )
        md_t = gmd.tensor(name="tok", dim=[1, M_m, N], stride=[M_m * N, N, 1], data_type=_cudnn.data_type.FP4_E2M1)
        md_w = gmd.tensor(name="wt", dim=[E, N, K], stride=[N * K, 1, N], data_type=_cudnn.data_type.FP4_E2M1)
        md_fto = gmd.tensor(name="fto", dim=[E, 1, 1], stride=[1, 1, 1], data_type=_cudnn.data_type.INT32)
        md_sa = gmd.tensor(
            name="sa", dim=[1, sf_m_rows, _pad4(N // 16)],
            stride=[sf_m_rows * _pad4(N // 16), _pad4(N // 16), 1],
            data_type=_cudnn.data_type.FP8_E4M3, reordering_type=_cudnn.tensor_reordering.F8_128x4,
        )
        md_sb = gmd.tensor(
            name="sb", dim=[E, _pad4(N // 16), _pad128(K)],
            stride=[_pad4(N // 16) * _pad128(K), 1, _pad4(N // 16)],
            data_type=_cudnn.data_type.FP8_E4M3, reordering_type=_cudnn.tensor_reordering.F8_128x4,
        )
        md_da = gmd.block_scale_dequantize(md_t, md_sa, block_size=[1, 16]); md_da.set_data_type(_cudnn.data_type.FLOAT)
        md_db = gmd.block_scale_dequantize(md_w, md_sb, block_size=[16, 1]); md_db.set_data_type(_cudnn.data_type.FLOAT)
        md_mm = gmd.moe_grouped_matmul(
            token=md_da, weight=md_db, first_token_offset=md_fto,
            mode=_cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=_cudnn.data_type.FLOAT,
        )
        md_mm.set_data_type(_cudnn.data_type.FLOAT)
        md_al = gmd.tensor(name="al", dim=[1, 1, 1], stride=[1, 1, 1], data_type=_cudnn.data_type.FLOAT)
        md_y = gmd.mul(md_mm, md_al, compute_data_type=_cudnn.data_type.FLOAT)
        md_y.set_output(True).set_data_type(_cudnn.data_type.BFLOAT16).set_dim([1, M_m, K]).set_stride([M_m * K, K, 1])
        gmd.validate(); gmd.build_operation_graph()
        gmd.create_execution_plans([_cudnn.heur_mode.A, _cudnn.heur_mode.FALLBACK])
        gmd.check_support(); gmd.build_plans(_cudnn.build_plan_policy.ALL)

        ws_bytes = max(ws_bytes, gmu.get_workspace_size(), gmd.get_workspace_size())
        entry.update({
            "gmu": gmu, "mu_t": mu_t, "mu_w": mu_w, "mu_fto": mu_fto, "mu_sa": mu_sa, "mu_sb": mu_sb, "mu_al": mu_al, "mu_yq": mu_yq, "mu_ys": mu_ys, "gmu_pi": -1,
            "gmd": gmd, "md_t": md_t, "md_w": md_w, "md_fto": md_fto, "md_sa": md_sa, "md_sb": md_sb, "md_al": md_al, "md_y": md_y, "gmd_pi": -1,
        })

    entry["ws"] = torch.empty((ws_bytes,), device=device, dtype=torch.uint8)
    if len(cache) >= 8:
        cache.pop(next(iter(cache)))
    cache[key] = entry
    return entry


def _supports_tma(device: torch.device) -> bool:
    if _TensorDescriptor is None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _TMA_CACHE.get(idx)
    if ok is None:
        major, _ = torch.cuda.get_device_capability(idx)
        ok = major >= 9
        _TMA_CACHE[idx] = ok
    return ok


def head_split(dim: int):
    """``dim`` as a power of two plus a power-of-two tail (96 = 64 + 32), or ``None`` if not expressible (>= 16 each)."""

    head = 1 << (dim.bit_length() - 1)
    tail = dim - head
    if head < 16 or (tail and (tail < 16 or tail & (tail - 1))):
        return None
    return head, tail


if triton is not None:
    _CONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
                for m, n, w, s in ((128, 64, 8, 3), (128, 64, 4, 3), (64, 64, 4, 3), (128, 128, 8, 2), (64, 128, 4, 2), (128, 32, 4, 3),
                                   (128, 64, 8, 4), (128, 32, 8, 4), (256, 64, 8, 3), (256, 32, 8, 3), (64, 32, 4, 4))]

    @triton.jit
    def _tiled_self_attention(Q, K, V, O, rows,
                              sqr, sqh, skr, skh, svr, svh, sor, soh,
                              HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                              D0: tl.constexpr, D1: tl.constexpr,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        t0 = (pid * BLOCK_M) // SQ
        t1 = tl.minimum(((pid + 1) * BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        inner_lo = tl.maximum(t1 - (W - 1), 0) * SQ
        inner_hi = (t0 + 1) * SQ
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        q0 = (q0.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            q1 = (q1.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[:, None] * skr + h * skh + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(K + n64[:, None] * skr + h * skh + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            if (start < inner_lo) | (start + BLOCK_N > inner_hi):
                allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
                s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(V.dtype.element_ty)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        out = O + m[:, None].to(tl.int64) * sor + h * soh
        tl.store(out + d0[None, :], (acc0 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])
        if D1 > 0:
            tl.store(out + d1[None, :], (acc1 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])

    @triton.autotune(configs=_CONFIGS, key=["Sq", "Sk", "D0", "D1", "rows_bucket"])
    @triton.jit
    def _tiled_window_attention(Q, K, V, O, First, Last, rows, Sq, Sk, rows_bucket,
                                sqr, sqh, skr, skh, svr, svh, sor, soh,
                                HEADS: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // Sq, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)  # empty rows (last < 0): no key
        kv_lo = tl.min(tl.where(hi > lo, lo, 2147483647), 0)
        kv_hi = tl.max(hi, 0)
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        q0 = (q0.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            q1 = (q1.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[None, :] * skr + h * skh + d0[:, None], mask=n_ok[None, :], other=0.0)
            s = tl.dot(q0, k0)
            if D1 > 0:
                k1 = tl.load(K + n64[None, :] * skr + h * skh + d1[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q1, k1, s)
            allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(V.dtype.element_ty)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        out = O + m[:, None].to(tl.int64) * sor + h * soh
        tl.store(out + d0[None, :], (acc0 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])
        if D1 > 0:
            tl.store(out + d1[None, :], (acc1 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])

    @triton.jit
    def _nvfp4_quant_store_head(O_q, O_s, row_idx, row_ok, h, vals, cols_off, n_col_blocks, inv_global_scale, BLOCK_M: tl.constexpr, D_PART: tl.constexpr):
        B16: tl.constexpr = D_PART // 16
        v = tl.reshape(vals, (BLOCK_M, B16, 16))
        amax = tl.max(tl.abs(v), axis=2)
        raw_sf = tl.minimum(amax * (1.0 / 6.0) * inv_global_scale, 448.0)
        sf8 = raw_sf.to(tl.float8e4nv)
        sf_f = sf8.to(tl.float32)
        inv_s = tl.where(sf_f > 0.0, inv_global_scale / sf_f, 0.0)
        b_idx = tl.arange(0, B16)
        c = h * 6 + (cols_off // 16) + b_idx[None, :]
        r = row_idx[:, None].to(tl.int64)
        rb = r >> 7
        cb = c >> 2
        r_in = r & 127
        c_in = c & 3
        sf_off = ((rb * n_col_blocks + cb) << 9) + ((r_in & 31) << 4) + ((r_in >> 5) << 2) + c_in
        tl.store(O_s + sf_off, sf8.to(tl.uint8, bitcast=True), mask=row_ok[:, None])
        vs = v * inv_s[:, :, None]
        vp = tl.reshape(vs, (BLOCK_M, D_PART // 2, 2))
        e0, e1 = tl.split(vp)
        packed = tl.inline_asm_elementwise(
            asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
            constraints="=r,f,f",
            args=[e0, e1],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
        p_idx = tl.arange(0, D_PART // 2)
        q_off = r * 384 + h * 48 + (cols_off // 2) + p_idx[None, :]
        tl.store(O_q + q_off, packed, mask=row_ok[:, None])

    @triton.jit
    def _tiled_self_attention_nvfp4(Q, K, V, O_q, O_s, rows, n_col_blocks, inv_global_scale,
                                    sqr, sqh, skr, skh, svr, svh,
                                    HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                    D0: tl.constexpr, D1: tl.constexpr,
                                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        t0 = (pid * BLOCK_M) // SQ
        t1 = tl.minimum(((pid + 1) * BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        inner_lo = tl.maximum(t1 - (W - 1), 0) * SQ
        inner_hi = (t0 + 1) * SQ
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        q0 = (q0.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            q1 = (q1.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[:, None] * skr + h * skh + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(K + n64[:, None] * skr + h * skh + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            if (start < inner_lo) | (start + BLOCK_N > inner_hi):
                allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
                s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(V.dtype.element_ty)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)

    @triton.autotune(configs=_CONFIGS, key=["Sq", "Sk", "D0", "D1", "rows_bucket"])
    @triton.jit
    def _tiled_window_attention_nvfp4(Q, K, V, O_q, O_s, First, Last, rows, Sq, Sk, rows_bucket, n_col_blocks, inv_global_scale,
                                      sqr, sqh, skr, skh, svr, svh,
                                      HEADS: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // Sq, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)
        kv_lo = tl.min(tl.where(hi > lo, lo, 2147483647), 0)
        kv_hi = tl.max(hi, 0)
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        q0 = (q0.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            q1 = (q1.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[None, :] * skr + h * skh + d0[:, None], mask=n_ok[None, :], other=0.0)
            s = tl.dot(q0, k0)
            if D1 > 0:
                k1 = tl.load(K + n64[None, :] * skr + h * skh + d1[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q1, k1, s)
            allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(V.dtype.element_ty)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)


    _FP8_ATTN_CONFIGS = [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
        for m, n, w, s in (
            (32, 32, 1, 2), (32, 32, 1, 3), (32, 32, 2, 3), (32, 32, 4, 3),
            (32, 64, 2, 3), (32, 64, 4, 3),
            (64, 32, 2, 3), (64, 32, 4, 3), (64, 64, 4, 3), (64, 64, 4, 4), (64, 128, 4, 2),
            (128, 64, 4, 3), (128, 64, 8, 3), (128, 128, 8, 2),
        )
    ]

    @triton.autotune(configs=_FP8_ATTN_CONFIGS, key=["SQ", "W", "D0", "D1", "rows_bucket"])
    @triton.jit
    def _tiled_self_attention_fp8_nvfp4(Q, K, V, O_q, O_s, rows, rows_bucket, n_col_blocks, inv_global_scale, v_out_scale,
                                        sqr, sqh, skr, skh, svr, svh,
                                        HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                        D0: tl.constexpr, D1: tl.constexpr,
                                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        t0 = (pid * BLOCK_M) // SQ
        t1 = tl.minimum(((pid + 1) * BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        inner_lo = tl.maximum(t1 - (W - 1), 0) * SQ
        inner_hi = (t0 + 1) * SQ
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[:, None] * skr + h * skh + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(K + n64[:, None] * skr + h * skh + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            if (start < inner_lo) | (start + BLOCK_N > inner_hi):
                allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
                s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p8 = (p * 256.0).to(tl.float8e4nv)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p8, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, v_out_scale / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)

    @triton.autotune(configs=_FP8_ATTN_CONFIGS, key=["Sq", "Sk", "D0", "D1", "rows_bucket"])
    @triton.jit
    def _tiled_window_attention_fp8_nvfp4(Q, K, V, O_q, O_s, First, Last, rows, Sq, Sk, rows_bucket, n_col_blocks, inv_global_scale, v_out_scale,
                                          sqr, sqh, skr, skh, svr, svh,
                                          HEADS: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // Sq, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)
        kv_lo = tl.min(tl.where(hi > lo, lo, 2147483647), 0)
        kv_hi = tl.max(hi, 0)
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[None, :] * skr + h * skh + d0[:, None], mask=n_ok[None, :], other=0.0)
            s = tl.dot(q0, k0)
            if D1 > 0:
                k1 = tl.load(K + n64[None, :] * skr + h * skh + d1[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q1, k1, s)
            allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p8 = (p * 256.0).to(tl.float8e4nv)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p8, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, v_out_scale / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)


    @triton.jit
    def _tiled_self_attention_tma_fp8_nvfp4(QKV_d64, QKV_d32, Scale, O_q, O_s,
                                            rows, n_col_blocks, inv_global_scale, v_out_scale,
                                            HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                            D0: tl.constexpr, D1: tl.constexpr,
                                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                            NUM_STAGES: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        lo_u = lo.to(tl.uint32)
        span_u = (hi - lo).to(tl.uint32)
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)

        D = D0 + D1
        q_col0 = h * D
        q_col1 = q_col0 + D0
        k_col0 = (HEADS + h) * D
        k_col1 = k_col0 + D0
        v_col0 = (2 * HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = QKV_d64.load([m_start, q_col0])
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = QKV_d32.load([m_start, q_col1])
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        num_steps = tl.cdiv(kv_hi - kv_lo, BLOCK_N)
        for step in tl.range(0, num_steps, num_stages=NUM_STAGES):
            start = kv_lo + step * BLOCK_N
            k0 = QKV_d64.load([start, k_col0])
            if D1 > 0:
                k1 = QKV_d32.load([start, k_col1])
            v0 = QKV_d64.load([start, v_col0])
            if D1 > 0:
                v1 = QKV_d32.load([start, v_col1])
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                s = tl.dot(q1, tl.trans(k1), s)
            n = start + tl.arange(0, BLOCK_N)
            s = tl.where((n[None, :].to(tl.uint32) - lo_u[:, None]) < span_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p8 = p256.to(tl.float8e4nv)
            acc0 = tl.dot(p8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p8, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, v_out_scale / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)

    @triton.jit
    def _tiled_self_attention_ptr_fp8_nvfp4(QKV, Scale, O_q, O_s,
                                            rows, n_col_blocks, inv_global_scale, v_out_scale,
                                            s_row,
                                            HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                            D0: tl.constexpr, D1: tl.constexpr,
                                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        lo_u = lo.to(tl.uint32)
        span_u = (hi - lo).to(tl.uint32)
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)
        D = D0 + D1
        q_col0 = h * D
        k_col0 = (HEADS + h) * D
        v_col0 = (2 * HEADS + h) * D
        d0 = tl.arange(0, D0)
        q0 = tl.load(QKV + m[:, None].to(tl.int64) * s_row + q_col0 + d0[None, :], mask=row_ok[:, None], other=0.0)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(QKV + m[:, None].to(tl.int64) * s_row + q_col0 + d1[None, :], mask=row_ok[:, None], other=0.0)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(QKV + n64[:, None] * s_row + k_col0 + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(QKV + n64[:, None] * s_row + k_col0 + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            s = tl.where((n[None, :].to(tl.uint32) - lo_u[:, None]) < span_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p8 = p256.to(tl.float8e4nv)
            v0 = tl.load(QKV + n64[:, None] * s_row + v_col0 + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(QKV + n64[:, None] * s_row + v_col0 + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p8, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, v_out_scale / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)

    @triton.jit
    def _tiled_cross_attention_ptr_fp8_nvfp4(Q, KV, Scale, O_q, O_s, First, Last,
                                             rows, Sk, n_col_blocks, inv_global_scale, v_out_scale,
                                             sq_row, skv_row,
                                             HEADS: tl.constexpr, SQ: tl.constexpr,
                                             D0: tl.constexpr, D1: tl.constexpr,
                                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // SQ, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)
        lo_u = lo.to(tl.uint32)
        span_u = (hi - lo).to(tl.uint32)
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        f0 = tl.load(First + t0)
        f1 = tl.load(First + t1)
        l1 = tl.load(Last + t1)
        kv_lo = f0 * Sk
        kv_hi = tl.where(l1 >= f1, (l1 + 1) * Sk, 0)
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)
        D = D0 + D1
        k_col0 = h * D
        v_col0 = (HEADS + h) * D
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sq_row + k_col0 + d0[None, :], mask=row_ok[:, None], other=0.0)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sq_row + k_col0 + d1[None, :], mask=row_ok[:, None], other=0.0)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(KV + n64[:, None] * skv_row + k_col0 + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(KV + n64[:, None] * skv_row + k_col0 + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            s = tl.where((n[None, :].to(tl.uint32) - lo_u[:, None]) < span_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p8 = p256.to(tl.float8e4nv)
            v0 = tl.load(KV + n64[:, None] * skv_row + v_col0 + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(KV + n64[:, None] * skv_row + v_col0 + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p8, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, v_out_scale / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)

    @triton.jit
    def _tiled_cross_attention_tma_fp8_nvfp4(Q_d64, Q_d32, KV_d64, KV_d32, Scale, O_q, O_s,
                                             First, Last, rows, Sk, n_col_blocks, inv_global_scale, v_out_scale,
                                             HEADS: tl.constexpr, SQ: tl.constexpr,
                                             D0: tl.constexpr, D1: tl.constexpr,
                                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                             NUM_STAGES: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // SQ, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)
        lo_u = lo.to(tl.uint32)
        span_u = (hi - lo).to(tl.uint32)
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        f0 = tl.load(First + t0)
        f1 = tl.load(First + t1)
        l1 = tl.load(Last + t1)
        kv_lo = f0 * Sk
        kv_hi = tl.where(l1 >= f1, (l1 + 1) * Sk, 0)
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)

        D = D0 + D1
        k_col0 = h * D
        k_col1 = k_col0 + D0
        v_col0 = (HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, k_col0])
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, k_col1])
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        num_steps = tl.cdiv(tl.maximum(kv_hi - kv_lo, 0), BLOCK_N)
        for step in tl.range(0, num_steps, num_stages=NUM_STAGES):
            start = kv_lo + step * BLOCK_N
            k0 = KV_d64.load([start, k_col0])
            if D1 > 0:
                k1 = KV_d32.load([start, k_col1])
            v0 = KV_d64.load([start, v_col0])
            if D1 > 0:
                v1 = KV_d32.load([start, v_col1])
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                s = tl.dot(q1, tl.trans(k1), s)
            n = start + tl.arange(0, BLOCK_N)
            s = tl.where((n[None, :].to(tl.uint32) - lo_u[:, None]) < span_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p8 = p256.to(tl.float8e4nv)
            acc0 = tl.dot(p8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p8, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, v_out_scale / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)


    @triton.jit
    def _tiled_self_attention_tma_bf16_nvfp4(Q_d64, Q_d32, KV_d64, KV_d32, O_q, O_s,
                                             rows, n_col_blocks, inv_global_scale,
                                             HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                             D0: tl.constexpr, D1: tl.constexpr,
                                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                             NUM_STAGES: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ

        D = D0 + D1
        q_col0 = h * D
        q_col1 = q_col0 + D0
        k_col0 = (HEADS + h) * D
        k_col1 = k_col0 + D0
        v_col0 = (2 * HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, q_col0])
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, q_col1])
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        num_steps = tl.cdiv(kv_hi - kv_lo, BLOCK_N)
        len_u = (hi - lo).to(tl.uint32)
        for step in tl.range(0, num_steps, num_stages=NUM_STAGES):
            start = kv_lo + step * BLOCK_N
            k0 = KV_d64.load([start, k_col0])
            if D1 > 0:
                k1 = KV_d32.load([start, k_col1])
            v0 = KV_d64.load([start, v_col0])
            if D1 > 0:
                v1 = KV_d32.load([start, v_col1])
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                s = tl.dot(q1, tl.trans(k1), s)
            n = start + tl.arange(0, BLOCK_N)
            s = tl.where((n[None, :] - lo[:, None]).to(tl.uint32) < len_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(tl.bfloat16)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)

    @triton.jit
    def _tiled_cross_attention_tma_bf16_nvfp4(Q_d64, Q_d32, KV_d64, KV_d32, O_q, O_s,
                                              First, Last, rows, Sk, n_col_blocks, inv_global_scale,
                                              HEADS: tl.constexpr, SQ: tl.constexpr,
                                              D0: tl.constexpr, D1: tl.constexpr,
                                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                              NUM_STAGES: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        if BLOCK_M == 32 and SQ == 8:
            t0 = pid * 4
            tmax = (rows - 1) // SQ
            f0 = tl.load(First + t0)
            l0 = tl.load(Last + t0)
            f1 = tl.load(First + tl.minimum(t0 + 1, tmax))
            l1 = tl.load(Last + tl.minimum(t0 + 1, tmax))
            f2 = tl.load(First + tl.minimum(t0 + 2, tmax))
            l2 = tl.load(Last + tl.minimum(t0 + 2, tmax))
            f3 = tl.load(First + tl.minimum(t0 + 3, tmax))
            l3 = tl.load(Last + tl.minimum(t0 + 3, tmax))
            lo0 = f0 * Sk
            hi0 = tl.where(l0 >= f0, (l0 + 1) * Sk, lo0)
            lo1 = f1 * Sk
            hi1 = tl.where(l1 >= f1, (l1 + 1) * Sk, lo1)
            lo2 = f2 * Sk
            hi2 = tl.where(l2 >= f2, (l2 + 1) * Sk, lo2)
            lo3 = f3 * Sk
            hi3 = tl.where(l3 >= f3, (l3 + 1) * Sk, lo3)
            kv_lo = tl.minimum(
                tl.minimum(tl.where(hi0 > lo0, lo0, 2147483647), tl.where(hi1 > lo1, lo1, 2147483647)),
                tl.minimum(tl.where(hi2 > lo2, lo2, 2147483647), tl.where(hi3 > lo3, lo3, 2147483647)),
            )
            kv_hi = tl.maximum(tl.maximum(hi0, hi1), tl.maximum(hi2, hi3))
            idx = tl.arange(0, BLOCK_M) // SQ
            lo = tl.where(idx == 0, lo0, tl.where(idx == 1, lo1, tl.where(idx == 2, lo2, lo3)))
            hi = tl.where(idx == 0, hi0, tl.where(idx == 1, hi1, tl.where(idx == 2, hi2, hi3)))
        else:
            token = tl.where(row_ok, m // SQ, 0)
            first = tl.load(First + token, mask=row_ok, other=0)
            last = tl.load(Last + token, mask=row_ok, other=-1)
            lo = first * Sk
            hi = tl.where(last >= first, (last + 1) * Sk, lo)
            kv_lo = tl.min(tl.where(hi > lo, lo, 2147483647), 0)
            kv_hi = tl.max(hi, 0)
        len_u = (hi - lo).to(tl.uint32)

        D = D0 + D1
        k_col0 = h * D
        k_col1 = k_col0 + D0
        v_col0 = (HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, k_col0])
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, k_col1])
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        num_steps = tl.cdiv(tl.maximum(kv_hi - kv_lo, 0), BLOCK_N)
        for step in tl.range(0, num_steps, num_stages=NUM_STAGES):
            start = kv_lo + step * BLOCK_N
            k0 = KV_d64.load([start, k_col0])
            if D1 > 0:
                k1 = KV_d32.load([start, k_col1])
            v0 = KV_d64.load([start, v_col0])
            if D1 > 0:
                v1 = KV_d32.load([start, v_col1])
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                s = tl.dot(q1, tl.trans(k1), s)
            n = start + tl.arange(0, BLOCK_N)
            s = tl.where((n[None, :] - lo[:, None]).to(tl.uint32) < len_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(tl.bfloat16)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc0 * inv[:, None], 0, n_col_blocks, inv_global_scale, BLOCK_M, D0)
        if D1 > 0:
            _nvfp4_quant_store_head(O_q, O_s, m, row_ok, h, acc1 * inv[:, None], D0, n_col_blocks, inv_global_scale, BLOCK_M, D1)


def tiled_window_attention_tma_bf16_nvfp4(qkv_or_q, kv_packed, first, last, query_streams: int, key_streams: int,
                                          out_q: torch.Tensor, out_s: torch.Tensor, inv_global_scale: float,
                                          heads: int = 8, dim: int = 96, strided: bool = False, window: int = 8,
                                          tma_descs=None):
    rows = qkv_or_q.shape[0]
    D0, D1 = head_split(dim)
    if rows == 0:
        return
    n_col_blocks = ((heads * dim // 16) + 3) // 4
    with torch.cuda.device(qkv_or_q.device):
        bm, bn, warps, stages = 32, 32, 1, 3
        if strided:
            if tma_descs is not None:
                q_d64, q_d32, kv_d64, kv_d32 = tma_descs
            else:
                qkv_2d = qkv_or_q.view(rows, 3 * heads * dim)
                q_d64 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D0])
                kv_d64 = _TensorDescriptor.from_tensor(qkv_2d, [bn, D0])
                q_d32 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D1]) if D1 > 0 else q_d64
                kv_d32 = _TensorDescriptor.from_tensor(qkv_2d, [bn, D1]) if D1 > 0 else kv_d64
            _tiled_self_attention_tma_bf16_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                q_d64, q_d32, kv_d64, kv_d32, out_q, out_s,
                rows, n_col_blocks, float(inv_global_scale),
                HEADS=int(heads), SQ=int(query_streams), W=int(window),
                D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn, NUM_STAGES=stages,
                num_warps=warps, num_stages=stages,
            )
        else:
            if tma_descs is not None:
                q_d64, q_d32, kv_d64, kv_d32 = tma_descs
            else:
                q_2d = qkv_or_q.view(rows, heads * dim)
                kv_2d = kv_packed.view(kv_packed.shape[0], 2 * heads * dim)
                q_d64 = _TensorDescriptor.from_tensor(q_2d, [bm, D0])
                kv_d64 = _TensorDescriptor.from_tensor(kv_2d, [bn, D0])
                q_d32 = _TensorDescriptor.from_tensor(q_2d, [bm, D1]) if D1 > 0 else q_d64
                kv_d32 = _TensorDescriptor.from_tensor(kv_2d, [bn, D1]) if D1 > 0 else kv_d64
            _tiled_cross_attention_tma_bf16_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                q_d64, q_d32, kv_d64, kv_d32, out_q, out_s,
                first, last, rows, int(key_streams), n_col_blocks, float(inv_global_scale),
                HEADS=int(heads), SQ=int(query_streams),
                D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn, NUM_STAGES=stages,
                num_warps=warps, num_stages=stages,
            )


def tiled_window_attention_fp8_nvfp4(query, keys, values, first, last, query_streams: int, key_streams: int,
                                     out_q: torch.Tensor, out_s: torch.Tensor, inv_global_scale: float,
                                     v_inv_scale: float, strided: bool = False, window: int = 8):
    rows, heads, dim = query.shape
    D0, D1 = head_split(dim)
    if rows == 0:
        return
    n_col_blocks = ((heads * dim // 16) + 3) // 4
    v_out_scale = 1.0 / (256.0 * v_inv_scale)
    rows_bucket = 1 if rows < 65536 else 2
    with torch.cuda.device(query.device):
        if strided and query_streams == key_streams:
            grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]) * heads,)  # noqa: E731
            _tiled_self_attention_fp8_nvfp4[grid](
                query, keys, values, out_q, out_s, rows, rows_bucket, n_col_blocks, float(inv_global_scale), float(v_out_scale),
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1),
                values.stride(0), values.stride(1),
                HEADS=int(heads), SQ=int(query_streams), W=int(window), D0=D0, D1=D1,
            )
        else:
            grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]) * heads,)  # noqa: E731
            _tiled_window_attention_fp8_nvfp4[grid](
                query, keys, values, out_q, out_s, first, last, rows, int(query_streams), int(key_streams), rows_bucket,
                n_col_blocks, float(inv_global_scale), float(v_out_scale),
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1),
                values.stride(0), values.stride(1),
                HEADS=int(heads), D0=D0, D1=D1,
            )


def tiled_window_attention_nvfp4(query, keys, values, first, last, query_streams: int, key_streams: int,
                                 out_q: torch.Tensor, out_s: torch.Tensor, inv_global_scale: float,
                                 strided: bool = False, window: int = 8):
    rows, heads, dim = query.shape
    D0, D1 = head_split(dim)
    query, keys, values = (t if t.stride(-1) == 1 else t.contiguous() for t in (query, keys, values))
    if rows == 0:
        return
    n_col_blocks = ((heads * dim // 16) + 3) // 4
    with torch.cuda.device(query.device):
        if strided and query_streams == key_streams:
            bm, bn, warps, stages = 64, 32, 4, 3
            _tiled_self_attention_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                query, keys, values, out_q, out_s, rows, n_col_blocks, float(inv_global_scale),
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1),
                values.stride(0), values.stride(1),
                HEADS=int(heads), SQ=int(query_streams), W=int(window), D0=D0, D1=D1,
                BLOCK_M=bm, BLOCK_N=bn, num_warps=warps, num_stages=stages,
            )
        else:
            rows_bucket = 1 if rows < 65536 else 2
            grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]) * heads,)  # noqa: E731
            _tiled_window_attention_nvfp4[grid](
                query, keys, values, out_q, out_s, first, last, rows, int(query_streams), int(key_streams), rows_bucket,
                n_col_blocks, float(inv_global_scale),
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1),
                values.stride(0), values.stride(1),
                HEADS=int(heads), D0=D0, D1=D1,
            )



def tiled_window_attention_tma_fp8_nvfp4(qkv_or_q, kv_packed, exp_scale, first, last,
                                         query_streams: int, key_streams: int,
                                         out_q: torch.Tensor, out_s: torch.Tensor, inv_global_scale: float,
                                         heads: int = 8, dim: int = 96, strided: bool = False, window: int = 8,
                                         tma_descs=None, use_tma: bool = True):
    rows = qkv_or_q.shape[0]
    D0, D1 = head_split(dim)
    if rows == 0:
        return
    n_col_blocks = ((heads * dim // 16) + 3) // 4
    v_out_scale = 0.125
    with torch.cuda.device(qkv_or_q.device):
        bm, bn, warps, stages = 64, 64, 4, 3
        if strided:
            if not use_tma:
                qkv_2d = qkv_or_q.view(rows, 3 * heads * dim)
                _tiled_self_attention_ptr_fp8_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                    qkv_2d, exp_scale, out_q, out_s,
                    rows, n_col_blocks, float(inv_global_scale), float(v_out_scale),
                    qkv_2d.stride(0),
                    HEADS=int(heads), SQ=int(query_streams), W=int(window),
                    D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn,
                    num_warps=warps, num_stages=stages,
                )
                return
            if tma_descs is not None:
                qkv_d64, qkv_d32 = tma_descs
            else:
                qkv_2d = qkv_or_q.view(rows, 3 * heads * dim)
                qkv_d64 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D0])
                qkv_d32 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D1]) if D1 > 0 else qkv_d64
            _tiled_self_attention_tma_fp8_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                qkv_d64, qkv_d32, exp_scale, out_q, out_s,
                rows, n_col_blocks, float(inv_global_scale), float(v_out_scale),
                HEADS=int(heads), SQ=int(query_streams), W=int(window),
                D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn, NUM_STAGES=stages,
                num_warps=warps, num_stages=stages,
            )
        else:
            if not use_tma:
                q_2d = qkv_or_q.view(rows, heads * dim)
                kv_2d = kv_packed.view(kv_packed.shape[0], 2 * heads * dim)
                _tiled_cross_attention_ptr_fp8_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                    q_2d, kv_2d, exp_scale, out_q, out_s, first, last,
                    rows, int(key_streams), n_col_blocks, float(inv_global_scale), float(v_out_scale),
                    q_2d.stride(0), kv_2d.stride(0),
                    HEADS=int(heads), SQ=int(query_streams),
                    D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn,
                    num_warps=warps, num_stages=stages,
                )
                return
            if tma_descs is not None:
                q_d64, q_d32, kv_d64, kv_d32 = tma_descs
            else:
                q_2d = qkv_or_q.view(rows, heads * dim)
                kv_2d = kv_packed.view(kv_packed.shape[0], 2 * heads * dim)
                q_d64 = _TensorDescriptor.from_tensor(q_2d, [bm, D0])
                q_d32 = _TensorDescriptor.from_tensor(q_2d, [bm, D1]) if D1 > 0 else q_d64
                kv_d64 = _TensorDescriptor.from_tensor(kv_2d, [bn, D0])
                kv_d32 = _TensorDescriptor.from_tensor(kv_2d, [bn, D1]) if D1 > 0 else kv_d64
            _tiled_cross_attention_tma_fp8_nvfp4[(triton.cdiv(rows, bm) * heads,)](
                q_d64, q_d32, kv_d64, kv_d32, exp_scale, out_q, out_s,
                first, last, rows, int(key_streams), n_col_blocks, float(inv_global_scale), float(v_out_scale),
                HEADS=int(heads), SQ=int(query_streams),
                D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn, NUM_STAGES=stages,
                num_warps=warps, num_stages=stages,
            )


def _quantize_weight_fp8_s(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.detach().float()
    amax = wf.abs().amax()
    scale = (amax / 448.0).clamp(min=1e-12).reshape(1)
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale.contiguous()


def _nvfp4_supported(device: torch.device) -> bool:
    if device.type != "cuda" or get_nvfp4_ops() is None:
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def _nvfp4_sf_bytes(m: int, k: int) -> int:
    return ((m + 127) // 128) * (((k // 16) + 3) // 4) * 512


def _quantize_weight_nvfp4(w: torch.Tensor, ops, use_pdl: bool):
    w_c = w.detach().to(torch.bfloat16).contiguous()
    n, k = w_c.shape
    amax = float(w_c.abs().max())
    g_scale = max(amax / (6.0 * 448.0), 1e-12)
    q = torch.empty((n, k // 2), device=w_c.device, dtype=torch.uint8)
    s = torch.empty((_nvfp4_sf_bytes(n, k),), device=w_c.device, dtype=torch.uint8)
    ops.nvfp4_quantize_bf16(w_c, q, s, 1.0 / g_scale, use_pdl)
    return q, s, g_scale


def _quantize_experts_nvfp4(w_3d: torch.Tensor, ops, use_pdl: bool):
    e_cnt, k, n = w_3d.shape
    sf_bytes = _nvfp4_sf_bytes(n, k)
    q = torch.empty((e_cnt, n, k // 2), device=w_3d.device, dtype=torch.uint8)
    s = torch.empty((e_cnt, sf_bytes), device=w_3d.device, dtype=torch.uint8)
    g_scales = []
    for e in range(e_cnt):
        we = w_3d[e].detach().transpose(0, 1).to(torch.bfloat16).contiguous()
        amax = float(we.abs().max())
        g_scale = max(amax / (6.0 * 448.0), 1e-12)
        ops.nvfp4_quantize_bf16(we, q[e], s[e], 1.0 / g_scale, use_pdl)
        g_scales.append(g_scale)
    return q, s, g_scales


def release_bf16_weights_for_nvfp4(translator: torch.nn.Module) -> int:
    """Optional VRAM helper: after warming ``_block_fast_cache`` in NVFP4 mode, release the
    original BF16 Linear/expert weight storage on encoder+decoder blocks so consumer 16-32 GB
    RTX 5xxx GPUs only keep the ~3.5x smaller NVFP4 weight buffers. Returns freed bytes."""

    freed = 0
    for blocks in (translator.encoder.blocks, translator.decoder.blocks):
        for block in blocks:
            cache = block.__dict__.get("_fast_block_cache_nvfp4")
            if not cache or "dense_up_fp4" not in cache:
                continue
            params = [
                block.self_attn.qkv.weight,
                block.self_attn.out.weight,
                block.ffn.up.weight,
                block.ffn.down.weight,
                block.ffn.expert_up,
                block.ffn.expert_down,
            ]
            if getattr(block, "cross_attn", None) is not None:
                params.extend([
                    block.cross_attn.query.weight,
                    block.cross_attn.out.weight,
                    block.cross_attn.memory_kv.weight,
                ])
            for p in params:
                st = p.untyped_storage()
                if st.nbytes() > 0:
                    freed += st.nbytes()
                    st.resize_(0)
    return freed



def _expert_weights(ffn, dtype):
    """``ffn``'s expert and dense FFN weights in ``dtype``, contiguous, cast once (static at inference).
    Keyed by the parameters' identity and version, so a token-parallel replica (a deep copy)
    never reuses the original's device copies."""

    versions = (
        id(ffn.expert_up), ffn.expert_up._version, id(ffn.expert_down), ffn.expert_down._version,
        id(ffn.up.weight), ffn.up.weight._version, id(ffn.down.weight), ffn.down.weight._version,
        dtype)
    if ffn.__dict__.get("_fast_weights_version") != versions:
        up = ffn.expert_up.detach().to(dtype).contiguous()
        down = ffn.expert_down.detach().to(dtype).contiguous()
        up_t = up.transpose(1, 2).contiguous()
        down_t = down.transpose(1, 2).contiguous()
        dense_up = ffn.up.weight.detach().to(dtype).contiguous()
        dense_dn = ffn.down.weight.detach().to(dtype).contiguous()
        ffn.__dict__["_fast_weights"] = (up, down, up_t, down_t, dense_up, dense_dn)
        ffn.__dict__["_fast_weights_version"] = versions
    return ffn.__dict__["_fast_weights"]



def _quantize_experts_nvfp4_shared(w_3d: torch.Tensor, ops, use_pdl: bool):
    """Quantize [E, K, N] expert weights to NVFP4 with one shared global scale across experts
    (for cuDNN 9 NVFP4 moe_grouped_matmul; per-block UE4M3 scales preserve per-expert precision)."""

    e_cnt, k, n = w_3d.shape
    sf_bytes = _nvfp4_sf_bytes(n, k)
    q = torch.empty((e_cnt, n, k // 2), device=w_3d.device, dtype=torch.uint8)
    s = torch.empty((e_cnt, sf_bytes), device=w_3d.device, dtype=torch.uint8)
    w_bf = w_3d.detach().to(torch.bfloat16)
    amax = float(w_bf.abs().max())
    g_scale = max(amax / (6.0 * 448.0), 1e-12)
    inv_g = 1.0 / g_scale
    for e in range(e_cnt):
        we = w_bf[e].transpose(0, 1).contiguous()
        ops.nvfp4_quantize_bf16(we, q[e], s[e], inv_g, use_pdl)
    return q, s, g_scale


def _quantize_experts_fp8_shared(w_3d: torch.Tensor):
    """Quantize [E, K, N] -> [E, N, K] FP8 E4M3 with one shared scalar scale across experts."""

    wf = w_3d.detach().transpose(1, 2).float()
    amax = float(wf.abs().max())
    scale = max(amax / 448.0, 1e-12)
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, torch.tensor([scale], device=w_3d.device, dtype=torch.float32)


def _block_fast_cache_nvfp4(block, state, memory_state, dtype, use_nvfp4: bool = False):
    key = (
        "nvfp4_v6",
        id(state), state._version,
        None if memory_state is None else id(memory_state),
        None if memory_state is None else memory_state._version,
        dtype,
        use_nvfp4,
        tuple(p._version for p in block.parameters()),
    )
    if block.__dict__.get("_fast_block_key_nvfp4") == key:
        return block.__dict__["_fast_block_cache_nvfp4"]
    ffn = block.ffn
    self_shift = block.self_state_map(state).detach().to(dtype).contiguous()
    ffn_shift = block.ffn_state_map(state).detach().to(dtype).contiguous()
    shift_logits = ffn.state_router(unit_rms(ffn_shift).to(ffn.state_router.weight.dtype)).detach().float().contiguous()
    c = {
        "norm_self_w": block.norm_self.weight.detach().to(dtype).contiguous(),
        "norm_self_eps": float(block.norm_self.eps),
        "self_shift": self_shift,
        "self_scale": block.self_attn.logit_scale.detach().float().contiguous(),
        "self_scale_exp": block.self_attn.logit_scale.detach().float().exp().contiguous(),
        "self_heads": int(block.self_attn.heads),
        "norm_ffn_w": block.norm_ffn.weight.detach().to(dtype).contiguous(),
        "norm_ffn_eps": float(block.norm_ffn.eps),
        "ffn_shift": ffn_shift,
        "router_w": ffn.router.weight.detach().to(dtype).contiguous(),
        "shift_logits": shift_logits,
        "sel_bias": ffn.selection_bias.detach().float().contiguous(),
        "experts": int(ffn.experts),
    }
    if use_nvfp4:
        from speculative_encoding.translator._cuda_ops_nvfp4 import get_nvfp4_ops as get_ops, pdl_enabled

        ops = get_ops()
        dev = block.norm_self.weight.device
        use_pdl = pdl_enabled(dev)
        c["self_qkv_fp8"] = _quantize_weight_fp8_s(block.self_attn.qkv.weight)
        c["self_out_fp4"] = _quantize_weight_nvfp4(block.self_attn.out.weight, ops, use_pdl)
        c["dense_up_fp4"] = _quantize_weight_nvfp4(ffn.up.weight, ops, use_pdl)
        if _cudnn_nvfp4_supported(dev) and int(ffn.experts) == 8:
            c["dense_up_al"] = torch.tensor([(1.0 / 32.0) * c["dense_up_fp4"][2]], device=dev, dtype=torch.float32)
            c["dense_dn_fp8"] = _quantize_weight_fp8_s(ffn.down.weight)
            uq, us, ug = _quantize_experts_nvfp4_shared(ffn.expert_up, ops, use_pdl)
            dq, ds, dg = _quantize_experts_nvfp4_shared(ffn.expert_down, ops, use_pdl)
            c["up_fp4"] = (uq, us, [ug] * int(ffn.experts))
            c["up_fp4_al"] = torch.tensor([(1.0 / 32.0) * ug], device=dev, dtype=torch.float32)
            c["dn_fp4"] = (dq, ds, [dg] * int(ffn.experts))
            c["dn_fp4_al"] = torch.tensor([dg], device=dev, dtype=torch.float32)
        else:
            c["dense_dn_fp4"] = _quantize_weight_nvfp4(ffn.down.weight, ops, use_pdl)
            c["up_fp4"] = _quantize_experts_nvfp4(ffn.expert_up, ops, use_pdl)
            c["dn_fp4"] = _quantize_experts_nvfp4(ffn.expert_down, ops, use_pdl)
    else:
        up, down, up_t, down_t, dense_up, dense_dn = _expert_weights(ffn, dtype)
        c.update({
            "self_qkv_w": block.self_attn.qkv.weight.detach().to(dtype).contiguous(),
            "self_out_w": block.self_attn.out.weight.detach().to(dtype).contiguous(),
            "up": up, "down": down, "up_t": up_t, "down_t": down_t,
            "dense_up": dense_up, "dense_dn": dense_dn,
        })
    if memory_state is not None:
        c.update({
            "norm_cross_w": block.norm_cross.weight.detach().to(dtype).contiguous(),
            "norm_cross_eps": float(block.norm_cross.eps),
            "cross_shift": block.cross_state_map(state).detach().to(dtype).contiguous(),
            "cross_scale": block.cross_attn.logit_scale.detach().float().contiguous(),
            "cross_scale_exp": block.cross_attn.logit_scale.detach().float().exp().contiguous(),
            "cross_heads": int(block.cross_attn.heads),
            "mem_shift": block.memory_state_map(memory_state).detach().to(dtype).contiguous(),
            "mem_norm_w": block.cross_attn.memory_norm.weight.detach().to(dtype).contiguous(),
            "mem_norm_eps": float(block.cross_attn.memory_norm.eps),
        })
        if use_nvfp4:
            c["cross_q_fp8"] = _quantize_weight_fp8_s(block.cross_attn.query.weight)
            c["cross_out_fp4"] = _quantize_weight_nvfp4(block.cross_attn.out.weight, ops, use_pdl)
            c["cross_mkv_fp8"] = _quantize_weight_fp8_s(block.cross_attn.memory_kv.weight)
        else:
            c.update({
                "cross_q_w": block.cross_attn.query.weight.detach().to(dtype).contiguous(),
                "cross_out_w": block.cross_attn.out.weight.detach().to(dtype).contiguous(),
                "cross_mkv_w": block.cross_attn.memory_kv.weight.detach().to(dtype).contiguous(),
            })
    block.__dict__["_fast_block_cache_nvfp4"] = c
    block.__dict__["_fast_block_key_nvfp4"] = key
    return c



def run_fast_blocks_nvfp4(blocks, x, state, layout, memory=None, memory_state=None, start_tok=None):
    from speculative_encoding.translator._cuda_ops_nvfp4 import get_nvfp4_ops as get_ops, pdl_enabled
    from speculative_encoding.translator.kernels import _host_offs

    ops = get_ops()
    device = x.device
    dtype = x.dtype
    use_pdl = pdl_enabled(device)
    rows = layout.tokens * layout.streams
    width = x.shape[-1]
    Sq = layout.streams
    H = 8
    D = width // H
    W = layout.self_plan.window
    cos = layout.rope[0].contiguous()
    sin = layout.rope[1].contiguous()
    self_first = layout.self_plan.native.token_first
    self_last = layout.self_plan.native.token_last

    act_inv_g = 32.0
    act_g = 1.0 / act_inv_g
    ffn_dim = blocks[0].ffn.up.weight.shape[0]

    has_mem = memory is not None
    if has_mem:
        mem_c = memory.contiguous()
        T_src, Sk, _ = mem_c.shape
        mem_rows = T_src * Sk
        mcos = layout.memory_rope[0].contiguous()
        msin = layout.memory_rope[1].contiguous()
        cross_first = layout.cross_plan.native.token_first
        cross_last = layout.cross_plan.native.token_last
    _NVFP4_WORKSPACES: dict = getattr(run_fast_blocks_nvfp4, "_workspaces", None)
    if _NVFP4_WORKSPACES is None:
        _NVFP4_WORKSPACES = {}
        run_fast_blocks_nvfp4._workspaces = _NVFP4_WORKSPACES

    ws_key = (threading.get_ident(), device.index or 0, rows, mem_rows if has_mem else 0, ffn_dim)
    ws_bufs = _NVFP4_WORKSPACES.get(ws_key)
    if ws_bufs is None:
        max_moe_sf = (((rows * 2 + 127) // 128) + 8) * (((width // 16) + 3) // 4) * 512
        ws_bufs = {
            "act_q": torch.empty((rows, width // 2), device=device, dtype=torch.uint8),
            "act_s": torch.empty((_nvfp4_sf_bytes(rows, width),), device=device, dtype=torch.uint8),
            "norm_fp8": torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn),
            "qkv_fp8": torch.empty((rows, 3 * width), device=device, dtype=torch.float8_e4m3fn),
            "q_raw_fp8": torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn),
            "out": torch.empty((rows, width), device=device, dtype=dtype),
            "z_q": torch.empty((rows, width // 2), device=device, dtype=torch.uint8),
            "z_s": torch.empty((_nvfp4_sf_bytes(rows, width),), device=device, dtype=torch.uint8),
            "z_s_lin": torch.empty((rows, width // 16), device=device, dtype=torch.uint8),
            "chosen": torch.empty((rows, 2), device=device, dtype=torch.int32),
            "weights": torch.empty((rows, 2), device=device, dtype=torch.float32),
            "offs": torch.empty((8,), device=device, dtype=torch.int32),
            "fto": torch.empty((8,), device=device, dtype=torch.int32),
            "order": torch.empty((rows * 2,), device=device, dtype=torch.int32),
            "inv_order": torch.empty((rows * 2,), device=device, dtype=torch.int32),
            "dense_hq": torch.empty((rows, ffn_dim // 2), device=device, dtype=torch.uint8),
            "dense_hs": torch.empty((_nvfp4_sf_bytes(rows, ffn_dim),), device=device, dtype=torch.uint8),
            "dense_h_fp8": torch.empty((rows, ffn_dim), device=device, dtype=torch.float8_e4m3fn),
            "moe_hq": torch.empty((rows * 2, ffn_dim // 2), device=device, dtype=torch.uint8) if rows <= 65536 else None,
            "moe_hs": torch.zeros(((((rows * 2 + 127) // 128) + 8) * (((ffn_dim // 16) + 3) // 4) * 512,), device=device, dtype=torch.uint8) if rows <= 65536 else None,
            "dense_out": torch.empty((rows, width), device=device, dtype=dtype),
            "d_scale_one": torch.ones((1,), device=device, dtype=torch.float32),
            "sc_act_fp8": torch.tensor([0.125], device=device, dtype=torch.float32),
            "sc_qd_fp8": torch.tensor([8.0], device=device, dtype=torch.float32),
            "sc_hd_fp8": torch.tensor([4.0], device=device, dtype=torch.float32),
            "sc_ha_fp8": torch.tensor([0.25], device=device, dtype=torch.float32),
            "z_sorted_q": torch.empty((rows * 2, width // 2), device=device, dtype=torch.uint8),
            "z_sorted_s": torch.empty((max_moe_sf,), device=device, dtype=torch.uint8),
            "y_sorted": torch.empty((rows * 2, width), device=device, dtype=dtype),
            "aux_stream": torch.cuda.Stream(device=device),
            "ev_router": torch.cuda.Event(),
            "ev_offs": torch.cuda.Event(),
            "ev_gather": torch.cuda.Event(),
        }
        if has_mem:
            ws_bufs["mem_fp8"] = torch.empty((mem_rows, width), device=device, dtype=torch.float8_e4m3fn)
            ws_bufs["kv_fp8"] = torch.empty((mem_rows, 2 * width), device=device, dtype=torch.float8_e4m3fn)
        for k in list(_NVFP4_WORKSPACES):
            if k[0] == ws_key[0] and k[1] == ws_key[1]:
                del _NVFP4_WORKSPACES[k]
        _NVFP4_WORKSPACES[ws_key] = ws_bufs

    caches = [_block_fast_cache_nvfp4(b, state, memory_state if has_mem else None, dtype, use_nvfp4=True) for b in blocks]
    n_blocks = len(caches)
    buf_act_q = ws_bufs["act_q"]
    buf_act_s = ws_bufs["act_s"]
    buf_norm_fp8 = ws_bufs["norm_fp8"]
    buf_qkv_fp8 = ws_bufs["qkv_fp8"]
    buf_q_raw_fp8 = ws_bufs["q_raw_fp8"]
    sc_act_fp8 = ws_bufs["sc_act_fp8"]
    sc_qd_fp8 = ws_bufs["sc_qd_fp8"]
    inv_act_fp8 = 8.0
    if has_mem:
        buf_mem_fp8 = ws_bufs["mem_fp8"]
        buf_kv_fp8 = ws_bufs["kv_fp8"]
    if start_tok is not None:
        x = torch.empty((rows, width), device=device, dtype=dtype)
        ops.nvfp4_expand_init_norm_d768_fp8(
            start_tok.contiguous(), caches[0]["norm_self_w"], caches[0]["self_shift"],
            x, buf_norm_fp8, caches[0]["norm_self_eps"], inv_act_fp8, Sq, use_pdl,
        )
    else:
        x = x.contiguous().clone()
        ops.nvfp4_residual_rmsnorm_shift_d768_fp8(
            x, x, caches[0]["norm_self_w"], caches[0]["self_shift"],
            buf_norm_fp8, caches[0]["norm_self_eps"], inv_act_fp8, Sq, False, use_pdl,
        )

    buf_out = ws_bufs["out"]
    buf_z_q = ws_bufs["z_q"]
    buf_z_s = ws_bufs["z_s"]
    buf_z_s_lin = ws_bufs["z_s_lin"]
    buf_chosen = ws_bufs["chosen"]
    buf_weights = ws_bufs["weights"]
    buf_offs = ws_bufs["offs"]
    buf_fto = ws_bufs["fto"]
    buf_order = ws_bufs["order"]
    buf_inv_order = ws_bufs["inv_order"]
    buf_dense_hq = ws_bufs["dense_hq"]
    buf_dense_hs = ws_bufs["dense_hs"]
    buf_dense_h_fp8 = ws_bufs["dense_h_fp8"]
    buf_moe_hq = ws_bufs["moe_hq"]
    buf_moe_hs = ws_bufs["moe_hs"]
    buf_dense_out = ws_bufs["dense_out"]
    d_scale_one = ws_bufs["d_scale_one"]
    sc_hd_fp8 = ws_bufs["sc_hd_fp8"]
    sc_ha_fp8 = ws_bufs["sc_ha_fp8"]
    buf_z_sorted_q = ws_bufs["z_sorted_q"]
    buf_z_sorted_s = ws_bufs["z_sorted_s"]
    buf_y_sorted = ws_bufs["y_sorted"]

    use_cudnn_ffn = (
        "dense_dn_fp8" in caches[0]
        and _cudnn_nvfp4_supported(device)
        and caches[0]["experts"] == 8
    )
    use_cudnn_moe = use_cudnn_ffn and rows <= 65536
    cd = None
    cd_handle = None
    if use_cudnn_ffn:
        try:
            cd = _get_cudnn_nvfp4_graphs(device, rows, width, ffn_dim, 8)
            cd_handle = _get_cudnn_handle(device)
            _cudnn.set_stream(cd_handle, torch.cuda.current_stream(device).cuda_stream)
        except Exception:
            use_cudnn_ffn = False
            use_cudnn_moe = False
            cd = None
            if "dense_dn_fp4" not in caches[0]:
                for b, c in zip(blocks, caches):
                    c["dense_dn_fp4"] = _quantize_weight_nvfp4(b.ffn.down.weight, ops, use_pdl)

    host_offs = _host_offs(8)
    use_tma_attn = _supports_tma(device) and (buf_qkv_fp8.data_ptr() % 16 == 0)
    self_tma_descs = cross_tma_descs = None
    if use_tma_attn:
        self_tma_descs = ws_bufs.get("self_tma_fp8_descs")
        if self_tma_descs is None:
            D0, D1 = head_split(D)
            qkv_2d = buf_qkv_fp8.view(rows, 3 * H * D)
            sd64 = _TensorDescriptor.from_tensor(qkv_2d, [64, D0])
            sd32 = _TensorDescriptor.from_tensor(qkv_2d, [64, D1]) if D1 > 0 else sd64
            self_tma_descs = (sd64, sd32)
            ws_bufs["self_tma_fp8_descs"] = self_tma_descs
        if has_mem:
            cross_tma_descs = ws_bufs.get("cross_tma_fp8_descs")
            if cross_tma_descs is None:
                D0, D1 = head_split(D)
                q_2d = buf_q_raw_fp8.view(rows, H * D)
                kv_2d = buf_kv_fp8.view(mem_rows, 2 * H * D)
                qd64 = _TensorDescriptor.from_tensor(q_2d, [64, D0])
                qd32 = _TensorDescriptor.from_tensor(q_2d, [64, D1]) if D1 > 0 else qd64
                kvd64 = _TensorDescriptor.from_tensor(kv_2d, [64, D0])
                kvd32 = _TensorDescriptor.from_tensor(kv_2d, [64, D1]) if D1 > 0 else kvd64
                cross_tma_descs = (qd64, qd32, kvd64, kvd32)
                ws_bufs["cross_tma_fp8_descs"] = cross_tma_descs
    moe_ns = 2
    can_overlap_gather = not torch.cuda.is_current_stream_capturing()
    main_s = torch.cuda.current_stream(device)
    aux_s = ws_bufs["aux_stream"]
    ev_router = ws_bufs["ev_router"]
    ev_offs = ws_bufs["ev_offs"]
    ev_gather = ws_bufs["ev_gather"]

    _mem_streams = getattr(run_fast_blocks_nvfp4, "_mem_streams", None)
    if _mem_streams is None:
        _mem_streams = {}
        run_fast_blocks_nvfp4._mem_streams = _mem_streams
    use_mem_pipe = False
    mem_s = None
    if use_mem_pipe:
        dev_idx = device.index or 0
        mem_s = _mem_streams.get(dev_idx)
        if mem_s is None:
            mem_s = torch.cuda.Stream(device=device)
            _mem_streams[dev_idx] = mem_s
        ev_kv_done = torch.cuda.Event()
        ev_mem_ready = torch.cuda.Event()
        ev_kv_done.record(main_s)

        def _launch_mem_kv(block_c):
            mem_s.wait_event(ev_kv_done)
            with torch.cuda.stream(mem_s):
                ops.nvfp4_preshift_rmsnorm_d768_fp8(
                    mem_c, block_c["mem_shift"], block_c["mem_norm_w"], buf_mem_fp8, block_c["mem_norm_eps"], inv_act_fp8, Sk, use_pdl
                )
                w8m, wsm = block_c["cross_mkv_fp8"]
                ops.nvfp4_fp8_gemm_s(buf_mem_fp8, w8m, sc_act_fp8, wsm, buf_kv_fp8, sc_qd_fp8)
                ops.nvfp4_qknorm_rope_fp8_nosmem_d96(buf_kv_fp8, mcos, msin, Sk, 2, use_pdl)
                ev_mem_ready.record(mem_s)

        _launch_mem_kv(caches[0])

    for idx, c in enumerate(caches):
        w8, wsc = c["self_qkv_fp8"]
        ops.nvfp4_fp8_gemm_s(buf_norm_fp8, w8, sc_act_fp8, wsc, buf_qkv_fp8, sc_qd_fp8)
        ops.nvfp4_qknorm_rope_fp8_nosmem_d96(buf_qkv_fp8, cos, sin, Sq, 0, use_pdl)
        tiled_window_attention_tma_fp8_nvfp4(
            buf_qkv_fp8, None, c["self_scale_exp"], self_first, self_last, Sq, Sq,
            buf_act_q, buf_act_s, act_inv_g, heads=H, dim=D, strided=True, window=W,
            tma_descs=self_tma_descs, use_tma=use_tma_attn,
        )
        wq, ws, wg = c["self_out_fp4"]
        ops.nvfp4_gemm_bf16(buf_act_q, buf_act_s, wq, ws, x, x, act_g * wg, 1.0, False)

        if has_mem:
            ops.nvfp4_residual_rmsnorm_shift_d768_fp8(
                x, x, c["norm_cross_w"], c["cross_shift"],
                buf_norm_fp8, c["norm_cross_eps"], inv_act_fp8, Sq, False, use_pdl,
            )
            w8, wsc = c["cross_q_fp8"]
            ops.nvfp4_fp8_gemm_s(buf_norm_fp8, w8, sc_act_fp8, wsc, buf_q_raw_fp8, sc_qd_fp8)
            ops.nvfp4_qknorm_rope_fp8_nosmem_d96(buf_q_raw_fp8, cos, sin, Sq, 1, use_pdl)

            if use_mem_pipe:
                main_s.wait_event(ev_mem_ready)
            else:
                ops.nvfp4_preshift_rmsnorm_d768_fp8(
                    mem_c, c["mem_shift"], c["mem_norm_w"], buf_mem_fp8, c["mem_norm_eps"], inv_act_fp8, Sk, use_pdl
                )
                w8, wsc = c["cross_mkv_fp8"]
                ops.nvfp4_fp8_gemm_s(buf_mem_fp8, w8, sc_act_fp8, wsc, buf_kv_fp8, sc_qd_fp8)
                ops.nvfp4_qknorm_rope_fp8_nosmem_d96(buf_kv_fp8, mcos, msin, Sk, 2, use_pdl)
            tiled_window_attention_tma_fp8_nvfp4(
                buf_q_raw_fp8, buf_kv_fp8, c["cross_scale_exp"], cross_first, cross_last, Sq, Sk,
                buf_act_q, buf_act_s, act_inv_g, heads=H, dim=D, strided=False, window=W,
                tma_descs=cross_tma_descs, use_tma=use_tma_attn,
            )
            if use_mem_pipe and idx + 1 < n_blocks:
                ev_kv_done.record(main_s)
                _launch_mem_kv(caches[idx + 1])
            wq, ws, wg = c["cross_out_fp4"]
            ops.nvfp4_gemm_bf16(buf_act_q, buf_act_s, wq, ws, x, x, act_g * wg, 1.0, False)

        ops.nvfp4_residual_rmsnorm_shift_router_quant_d768(
            x, x, c["norm_ffn_w"], c["ffn_shift"],
            c["router_w"], c["shift_logits"], c["sel_bias"],
            buf_z_q, buf_z_s, buf_z_s_lin, buf_chosen, buf_weights, c["norm_ffn_eps"], Sq, act_inv_g, False, use_pdl,
        )

        wq_du, ws_du, wg_du = c["dense_up_fp4"]
        if use_cudnn_ffn:
            if can_overlap_gather:
                ev_router.record(main_s)
                with torch.cuda.stream(aux_s):
                    aux_s.wait_event(ev_router)
                    ops.nvfp4_moe_dispatch_e8_fto(buf_chosen, buf_offs, buf_fto, buf_order, buf_inv_order, use_pdl)
                    if not use_cudnn_moe:
                        host_offs.copy_(buf_offs, non_blocking=True)
                        ev_offs.record(aux_s)
                    ops.nvfp4_moe_gather_packed_device_d768(
                        buf_z_q, buf_z_s_lin, buf_order, buf_offs, buf_z_sorted_q, buf_z_sorted_s, 2, use_pdl
                    )
                    ev_gather.record(aux_s)
            else:
                ops.nvfp4_moe_dispatch_e8_fto(buf_chosen, buf_offs, buf_fto, buf_order, buf_inv_order, use_pdl)
                if not use_cudnn_moe:
                    host_offs.copy_(buf_offs, non_blocking=True)
                    ev_offs.record(main_s)
                ops.nvfp4_moe_gather_packed_device_d768(
                    buf_z_q, buf_z_s_lin, buf_order, buf_offs, buf_z_sorted_q, buf_z_sorted_s, 2, use_pdl
                )

            vp_d = {
                cd["da_a"]: buf_z_q, cd["da_b"]: wq_du, cd["da_sa"]: buf_z_s, cd["da_sb"]: ws_du,
                cd["da_al"]: c["dense_up_al"], cd["da_sd"]: sc_hd_fp8, cd["da_y"]: buf_dense_h_fp8,
            }
            if cd["gd_pi"] < 0:
                cd["gd_pi"] = _cudnn_pick_best_plan(cd["gd"], vp_d, cd["ws"], cd_handle, device)
            cd["gd"].execute_plan_at_index(vp_d, cd["ws"], cd["gd_pi"], handle=cd_handle)

            dd_w8, dd_sc8 = c["dense_dn_fp8"]
            ops.nvfp4_fp8_gemm_bf16_s(buf_dense_h_fp8, dd_w8, sc_ha_fp8, dd_sc8, x, x, True)
            dense_has_x = True

            if can_overlap_gather:
                main_s.wait_event(ev_gather)

            if use_cudnn_moe:
                up_q, up_s, _ = c["up_fp4"]
                vp_mu = {
                    cd["mu_t"]: buf_z_sorted_q, cd["mu_w"]: up_q, cd["mu_fto"]: buf_fto,
                    cd["mu_sa"]: buf_z_sorted_s, cd["mu_sb"]: up_s,
                    cd["mu_al"]: c["up_fp4_al"], cd["mu_yq"]: buf_moe_hq, cd["mu_ys"]: buf_moe_hs,
                }
                if cd["gmu_pi"] < 0:
                    cd["gmu_pi"] = _cudnn_pick_best_plan(cd["gmu"], vp_mu, cd["ws"], cd_handle, device)
                cd["gmu"].execute_plan_at_index(vp_mu, cd["ws"], cd["gmu_pi"], handle=cd_handle)

                dn_q, dn_s, _ = c["dn_fp4"]
                vp_md = {
                    cd["md_t"]: buf_moe_hq, cd["md_w"]: dn_q, cd["md_fto"]: buf_fto,
                    cd["md_sa"]: buf_moe_hs, cd["md_sb"]: dn_s,
                    cd["md_al"]: c["dn_fp4_al"], cd["md_y"]: buf_y_sorted,
                }
                if cd["gmd_pi"] < 0:
                    cd["gmd_pi"] = _cudnn_pick_best_plan(cd["gmd"], vp_md, cd["ws"], cd_handle, device)
                cd["gmd"].execute_plan_at_index(vp_md, cd["ws"], cd["gmd_pi"], handle=cd_handle)
            else:
                ev_offs.synchronize()
                ends = host_offs.tolist()
                up_q, up_s, up_gs = c["up_fp4"]
                dn_q, dn_s, dn_gs = c["dn_fp4"]
                ops.nvfp4_moe_ffn_fp4out_bf16(
                    buf_z_sorted_q, buf_z_sorted_s,
                    up_q, up_s, [act_g * g for g in up_gs],
                    dn_q, dn_s, list(dn_gs),
                    buf_y_sorted, d_scale_one, ends, moe_ns,
                )
        else:
            dense_has_x = False
            dd_q, dd_s, dd_g = c["dense_dn_fp4"]
            if can_overlap_gather:
                ev_router.record(main_s)
                with torch.cuda.stream(aux_s):
                    aux_s.wait_event(ev_router)
                    ops.nvfp4_moe_dispatch_e8(buf_chosen, buf_offs, buf_order, buf_inv_order, use_pdl)
                    host_offs.copy_(buf_offs, non_blocking=True)
                    ev_offs.record(aux_s)
                    ops.nvfp4_moe_gather_packed_device_d768(
                        buf_z_q, buf_z_s_lin, buf_order, buf_offs, buf_z_sorted_q, buf_z_sorted_s, 2, use_pdl
                    )
                    ev_gather.record(aux_s)
                ops.nvfp4_gemm_fp4out_gelu(buf_z_q, buf_z_s, wq_du, ws_du, buf_dense_hq, buf_dense_hs, d_scale_one, act_g * wg_du, True)
                ops.nvfp4_gemm_bf16(buf_dense_hq, buf_dense_hs, dd_q, dd_s, buf_dense_out, buf_dense_out, dd_g, 0.0, False)
                main_s.wait_event(ev_gather)
                ev_offs.synchronize()
            else:
                ops.nvfp4_moe_dispatch_e8(buf_chosen, buf_offs, buf_order, buf_inv_order, use_pdl)
                host_offs.copy_(buf_offs, non_blocking=True)
                ev_offs.record(main_s)
                ops.nvfp4_moe_gather_packed_device_d768(
                    buf_z_q, buf_z_s_lin, buf_order, buf_offs, buf_z_sorted_q, buf_z_sorted_s, 2, use_pdl
                )
                ops.nvfp4_gemm_fp4out_gelu(buf_z_q, buf_z_s, wq_du, ws_du, buf_dense_hq, buf_dense_hs, d_scale_one, act_g * wg_du, True)
                ops.nvfp4_gemm_bf16(buf_dense_hq, buf_dense_hs, dd_q, dd_s, buf_dense_out, buf_dense_out, dd_g, 0.0, False)
                ev_offs.synchronize()

            ends = host_offs.tolist()
            up_q, up_s, up_gs = c["up_fp4"]
            dn_q, dn_s, dn_gs = c["dn_fp4"]
            ops.nvfp4_moe_ffn_fp4out_bf16(
                buf_z_sorted_q, buf_z_sorted_s,
                up_q, up_s, [act_g * g for g in up_gs],
                dn_q, dn_s, list(dn_gs),
                buf_y_sorted, d_scale_one, ends, moe_ns,
            )

        if idx + 1 < n_blocks:
            nc = caches[idx + 1]
            ops.nvfp4_moe_combine_next_norm_d768_fp8(
                buf_y_sorted, buf_inv_order, buf_weights, x if dense_has_x else buf_dense_out, x,
                nc["norm_self_w"], nc["self_shift"], x, buf_norm_fp8, nc["norm_self_eps"], inv_act_fp8, Sq, not dense_has_x, use_pdl,
            )
        else:
            if dense_has_x:
                ops.moe_combine_add_bf16(
                    buf_y_sorted, buf_inv_order, buf_weights, x, x, x, False, use_pdl,
                )
            else:
                ops.nvfp4_moe_combine_add_x_bf16(
                    buf_y_sorted, buf_inv_order, buf_weights, buf_dense_out, x, use_pdl,
                )
    if use_mem_pipe:
        main_s.wait_stream(mem_s)
        for t in (buf_mem_fp8, buf_kv_fp8):
            t.record_stream(mem_s)
    return x


