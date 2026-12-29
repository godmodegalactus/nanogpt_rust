//! Multi-core CPU compute backend with cache-blocked SIMD-friendly SGEMM and fused kernels.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::math::backend::{Backend, IGNORE_INDEX};
use crate::math::rng::{derive_seed, Rng};
use crate::math::shape::compute_strides;

#[cfg(feature = "parallel")]
const PARALLEL_THRESHOLD: usize = 4096;
#[cfg(feature = "parallel")]
const GEMM_PARALLEL_FLOPS: usize = 32_768;
const MC: usize = 64;
const KC: usize = 256;
const NC: usize = 64;

/// Unit device handle representing the host CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuDevice;

/// Multi-core CPU implementation of [`Backend`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

/// High-accuracy pure-Rust `erf(x)` via Abramowitz & Stegun 7.1.26 (error < 1.5e-7).
#[inline]
pub(crate) fn erf_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

/// Checks if `small_shape` is an exact suffix of `large_shape` (common for bias/pos broadcast).
fn is_suffix_broadcast(small_shape: &[usize], large_shape: &[usize]) -> bool {
    if small_shape.len() > large_shape.len() {
        return false;
    }
    let offset = large_shape.len() - small_shape.len();
    small_shape
        .iter()
        .enumerate()
        .all(|(i, &d)| d == large_shape[offset + i])
}

/// Computes broadcast strides aligned to `out_shape`.
fn broadcast_strides(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let rank = out_shape.len();
    let pad = rank - in_shape.len();
    let raw_strides = compute_strides(in_shape);
    let mut aligned = vec![0usize; rank];
    for i in 0..in_shape.len() {
        if in_shape[i] == 1 && out_shape[pad + i] > 1 {
            aligned[pad + i] = 0;
        } else {
            aligned[pad + i] = raw_strides[i];
        }
    }
    aligned
}

/// Cache-blocked `i-k-j` SGEMM for a contiguous slice of output rows `m0..m1` of one batch item.
#[allow(clippy::too_many_arguments)]
fn sgemm_row_panel(
    a_mat: &[f32],
    trans_a: bool,
    b_mat: &[f32],
    trans_b: bool,
    c_panel: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    m0: usize,
    m_len: usize,
    b_pack: &mut Vec<f32>,
) {
    for k0 in (0..k).step_by(KC) {
        let k_len = (k - k0).min(KC);
        for n0 in (0..n).step_by(NC) {
            let n_len = (n - n0).min(NC);

            if !trans_b {
                // B is (k, n): rows B[kk, n0..n0+n_len] are contiguous!
                for i in 0..m_len {
                    let row = m0 + i;
                    let c_row = &mut c_panel[i * n + n0..i * n + n0 + n_len];
                    for kk in 0..k_len {
                        let a_val = if !trans_a {
                            a_mat[row * k + (k0 + kk)]
                        } else {
                            a_mat[(k0 + kk) * m + row]
                        };
                        let b_row = &b_mat[(k0 + kk) * n + n0..(k0 + kk) * n + n0 + n_len];
                        for j in 0..n_len {
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            } else {
                // B is (n, k): pack transposed tile (k_len, n_len) once, reuse across m_len rows.
                b_pack.resize(k_len * n_len, 0.0);
                for j in 0..n_len {
                    let b_col_row = &b_mat[(n0 + j) * k + k0..(n0 + j) * k + k0 + k_len];
                    for kk in 0..k_len {
                        b_pack[kk * n_len + j] = b_col_row[kk];
                    }
                }

                for i in 0..m_len {
                    let row = m0 + i;
                    let c_row = &mut c_panel[i * n + n0..i * n + n0 + n_len];
                    for kk in 0..k_len {
                        let a_val = if !trans_a {
                            a_mat[row * k + (k0 + kk)]
                        } else {
                            a_mat[(k0 + kk) * m + row]
                        };
                        let b_row = &b_pack[kk * n_len..(kk + 1) * n_len];
                        for j in 0..n_len {
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

impl Backend for CpuBackend {
    type Device = CpuDevice;
    type FloatBuffer = Vec<f32>;
    type IntBuffer = Vec<u32>;
    type MaskBuffer = Vec<u8>;

    fn default_device() -> Self::Device {
        CpuDevice
    }

    fn zeros(_device: &Self::Device, len: usize) -> Self::FloatBuffer {
        vec![0.0f32; len]
    }

    fn ones(_device: &Self::Device, len: usize) -> Self::FloatBuffer {
        vec![1.0f32; len]
    }

    fn full(_device: &Self::Device, len: usize, val: f32) -> Self::FloatBuffer {
        vec![val; len]
    }

    fn from_slice(_device: &Self::Device, data: &[f32]) -> Self::FloatBuffer {
        data.to_vec()
    }

    fn to_vec(buf: &Self::FloatBuffer) -> Vec<f32> {
        buf.clone()
    }

    fn from_int_slice(_device: &Self::Device, data: &[u32]) -> Self::IntBuffer {
        data.to_vec()
    }

    fn int_to_vec(buf: &Self::IntBuffer) -> Vec<u32> {
        buf.clone()
    }

    fn len(buf: &Self::FloatBuffer) -> usize {
        buf.len()
    }

    fn randn(_device: &Self::Device, len: usize, mean: f32, std: f32, seed: u64) -> Self::FloatBuffer {
        let mut out = vec![0.0f32; len];
        let chunk_size = 1024usize;
        #[cfg(feature = "parallel")]
        if len >= PARALLEL_THRESHOLD {
            out.par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let mut rng = Rng::seed_from_u64(derive_seed(seed, chunk_idx as u64));
                    for v in chunk.iter_mut() {
                        *v = rng.next_normal_f32(mean, std);
                    }
                });
            return out;
        }
        for (chunk_idx, chunk) in out.chunks_mut(chunk_size).enumerate() {
            let mut rng = Rng::seed_from_u64(derive_seed(seed, chunk_idx as u64));
            for v in chunk.iter_mut() {
                *v = rng.next_normal_f32(mean, std);
            }
        }
        out
    }

    fn add(a: &Self::FloatBuffer, b: &Self::FloatBuffer) -> Self::FloatBuffer {
        debug_assert_eq!(a.len(), b.len());
        let mut out = vec![0.0f32; a.len()];
        #[cfg(feature = "parallel")]
        if a.len() >= PARALLEL_THRESHOLD {
            out.par_iter_mut()
                .zip(a.par_iter().zip(b.par_iter()))
                .for_each(|(o, (&x, &y))| *o = x + y);
            return out;
        }
        for i in 0..a.len() {
            out[i] = a[i] + b[i];
        }
        out
    }

    fn add_inplace(dst: &mut Self::FloatBuffer, src: &Self::FloatBuffer) {
        debug_assert_eq!(dst.len(), src.len());
        #[cfg(feature = "parallel")]
        if dst.len() >= PARALLEL_THRESHOLD {
            dst.par_iter_mut()
                .zip(src.par_iter())
                .for_each(|(d, &s)| *d += s);
            return;
        }
        for i in 0..dst.len() {
            dst[i] += src[i];
        }
    }

    fn sub(a: &Self::FloatBuffer, b: &Self::FloatBuffer) -> Self::FloatBuffer {
        debug_assert_eq!(a.len(), b.len());
        let mut out = vec![0.0f32; a.len()];
        #[cfg(feature = "parallel")]
        if a.len() >= PARALLEL_THRESHOLD {
            out.par_iter_mut()
                .zip(a.par_iter().zip(b.par_iter()))
                .for_each(|(o, (&x, &y))| *o = x - y);
            return out;
        }
        for i in 0..a.len() {
            out[i] = a[i] - b[i];
        }
        out
    }

    fn mul(a: &Self::FloatBuffer, b: &Self::FloatBuffer) -> Self::FloatBuffer {
        debug_assert_eq!(a.len(), b.len());
        let mut out = vec![0.0f32; a.len()];
        #[cfg(feature = "parallel")]
        if a.len() >= PARALLEL_THRESHOLD {
            out.par_iter_mut()
                .zip(a.par_iter().zip(b.par_iter()))
                .for_each(|(o, (&x, &y))| *o = x * y);
            return out;
        }
        for i in 0..a.len() {
            out[i] = a[i] * b[i];
        }
        out
    }

    fn scale(a: &Self::FloatBuffer, scalar: f32) -> Self::FloatBuffer {
        let mut out = vec![0.0f32; a.len()];
        #[cfg(feature = "parallel")]
        if a.len() >= PARALLEL_THRESHOLD {
            out.par_iter_mut()
                .zip(a.par_iter())
                .for_each(|(o, &x)| *o = x * scalar);
            return out;
        }
        for i in 0..a.len() {
            out[i] = a[i] * scalar;
        }
        out
    }

    fn scale_inplace(dst: &mut Self::FloatBuffer, scalar: f32) {
        #[cfg(feature = "parallel")]
        if dst.len() >= PARALLEL_THRESHOLD {
            dst.par_iter_mut().for_each(|d| *d *= scalar);
            return;
        }
        for d in dst.iter_mut() {
            *d *= scalar;
        }
    }

    fn add_broadcast(
        a: &Self::FloatBuffer,
        a_shape: &[usize],
        b: &Self::FloatBuffer,
        b_shape: &[usize],
        out_shape: &[usize],
    ) -> Self::FloatBuffer {
        if a_shape == b_shape {
            return Self::add(a, b);
        }
        let out_numel: usize = out_shape.iter().copied().product();
        let mut out = vec![0.0f32; out_numel];

        // Fast path: a matches out_shape and b is a trailing suffix (e.g., [B, T, C] + [T, C] or [N, C] + [C])
        if a_shape == out_shape && is_suffix_broadcast(b_shape, out_shape) {
            let b_len = b.len();
            if b_len == 1 {
                let bv = b[0];
                for i in 0..out_numel {
                    out[i] = a[i] + bv;
                }
                return out;
            }
            #[cfg(feature = "parallel")]
            if out_numel >= PARALLEL_THRESHOLD {
                out.par_chunks_mut(b_len)
                    .zip(a.par_chunks(b_len))
                    .for_each(|(oc, ac)| {
                        for j in 0..b_len {
                            oc[j] = ac[j] + b[j];
                        }
                    });
                return out;
            }
            for (oc, ac) in out.chunks_mut(b_len).zip(a.chunks(b_len)) {
                for j in 0..b_len {
                    oc[j] = ac[j] + b[j];
                }
            }
            return out;
        }

        // General NumPy broadcast path
        let rank = out_shape.len();
        let a_strides = broadcast_strides(a_shape, out_shape);
        let b_strides = broadcast_strides(b_shape, out_shape);
        let out_strides = compute_strides(out_shape);

        for (idx, out_val) in out.iter_mut().enumerate().take(out_numel) {
            let mut rem = idx;
            let mut ai = 0usize;
            let mut bi = 0usize;
            for d in 0..rank {
                let coord = rem / out_strides[d];
                rem %= out_strides[d];
                ai += coord * a_strides[d];
                bi += coord * b_strides[d];
            }
            *out_val = a[ai] + b[bi];
        }
        out
    }

    fn sum_to_shape(
        buf: &Self::FloatBuffer,
        in_shape: &[usize],
        out_shape: &[usize],
    ) -> Self::FloatBuffer {
        if in_shape == out_shape {
            return buf.clone();
        }
        let out_numel: usize = out_shape.iter().copied().product();
        if out_numel == 1 {
            return vec![Self::sum_all(buf)];
        }

        // Fast path: out_shape is a suffix of in_shape (reducing leading batch dims)
        if is_suffix_broadcast(out_shape, in_shape) {
            let mut out = vec![0.0f32; out_numel];
            for chunk in buf.chunks_exact(out_numel) {
                for j in 0..out_numel {
                    out[j] += chunk[j];
                }
            }
            return out;
        }

        let rank = in_shape.len();
        let in_strides = compute_strides(in_shape);
        let out_strides = broadcast_strides(out_shape, in_shape);
        let mut out = vec![0.0f32; out_numel];

        for (idx, &val) in buf.iter().enumerate() {
            let mut rem = idx;
            let mut oi = 0usize;
            for d in 0..rank {
                let coord = rem / in_strides[d];
                rem %= in_strides[d];
                oi += coord * out_strides[d];
            }
            out[oi] += val;
        }
        out
    }

    fn sum_all(a: &Self::FloatBuffer) -> f32 {
        #[cfg(feature = "parallel")]
        if a.len() >= PARALLEL_THRESHOLD {
            return a.par_iter().map(|&x| x as f64).sum::<f64>() as f32;
        }
        a.iter().map(|&x| x as f64).sum::<f64>() as f32
    }

    fn l2_norm_sq(a: &Self::FloatBuffer) -> f32 {
        #[cfg(feature = "parallel")]
        if a.len() >= PARALLEL_THRESHOLD {
            return a.par_iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() as f32;
        }
        a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() as f32
    }

    fn batched_matmul(
        a: &Self::FloatBuffer,
        trans_a: bool,
        b: &Self::FloatBuffer,
        trans_b: bool,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Self::FloatBuffer {
        let mut c = vec![0.0f32; batch * m * n];
        if batch == 0 || m == 0 || k == 0 || n == 0 {
            return c;
        }
        let a_stride = m * k;
        let b_stride = k * n;
        let c_stride = m * n;

        // Fast GEMV path for small m with transposed B (common in single-token generation)
        if !trans_a && trans_b && m <= 4 {
            #[cfg(feature = "parallel")]
            if batch * m * n * k >= GEMM_PARALLEL_FLOPS {
                c.par_chunks_mut(c_stride).enumerate().for_each(|(bi, c_mat)| {
                    let a_mat = &a[bi * a_stride..(bi + 1) * a_stride];
                    let b_mat = &b[bi * b_stride..(bi + 1) * b_stride];
                    for i in 0..m {
                        let a_row = &a_mat[i * k..(i + 1) * k];
                        let c_row = &mut c_mat[i * n..(i + 1) * n];
                        c_row.par_iter_mut().enumerate().for_each(|(j, out)| {
                            let b_row = &b_mat[j * k..(j + 1) * k];
                            let mut acc = 0.0f32;
                            for kk in 0..k {
                                acc += a_row[kk] * b_row[kk];
                            }
                            *out = acc;
                        });
                    }
                });
                return c;
            }
            for bi in 0..batch {
                let a_mat = &a[bi * a_stride..(bi + 1) * a_stride];
                let b_mat = &b[bi * b_stride..(bi + 1) * b_stride];
                let c_mat = &mut c[bi * c_stride..(bi + 1) * c_stride];
                for i in 0..m {
                    let a_row = &a_mat[i * k..(i + 1) * k];
                    let c_row = &mut c_mat[i * n..(i + 1) * n];
                    for j in 0..n {
                        let b_row = &b_mat[j * k..(j + 1) * k];
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += a_row[kk] * b_row[kk];
                        }
                        c_row[j] = acc;
                    }
                }
            }
            return c;
        }

        // General cache-blocked parallel SGEMM
        #[cfg(feature = "parallel")]
        if batch * m * n * k >= GEMM_PARALLEL_FLOPS {
            let panel_elems = MC * n;
            c.par_chunks_mut(c_stride).enumerate().for_each(|(bi, c_mat)| {
                let a_mat = &a[bi * a_stride..(bi + 1) * a_stride];
                let b_mat = &b[bi * b_stride..(bi + 1) * b_stride];
                c_mat
                    .par_chunks_mut(panel_elems)
                    .enumerate()
                    .for_each_init(
                        Vec::<f32>::new,
                        |b_pack, (tile_idx, c_panel)| {
                            let m0 = tile_idx * MC;
                            let m_len = c_panel.len() / n;
                            sgemm_row_panel(
                                a_mat, trans_a, b_mat, trans_b, c_panel, m, k, n, m0, m_len, b_pack,
                            );
                        },
                    );
            });
            return c;
        }

        let mut b_pack = Vec::new();
        for bi in 0..batch {
            let a_mat = &a[bi * a_stride..(bi + 1) * a_stride];
            let b_mat = &b[bi * b_stride..(bi + 1) * b_stride];
            let c_mat = &mut c[bi * c_stride..(bi + 1) * c_stride];
            for m0 in (0..m).step_by(MC) {
                let m_len = (m - m0).min(MC);
                let c_panel = &mut c_mat[m0 * n..(m0 + m_len) * n];
                sgemm_row_panel(
                    a_mat, trans_a, b_mat, trans_b, c_panel, m, k, n, m0, m_len, &mut b_pack,
                );
            }
        }
        c
    }

    fn permute(buf: &Self::FloatBuffer, shape: &[usize], axes: &[usize]) -> Self::FloatBuffer {
        let rank = shape.len();
        let out_shape: Vec<usize> = axes.iter().map(|&ax| shape[ax]).collect();
        let numel = buf.len();
        let mut out = vec![0.0f32; numel];

        // Specialized fast path for 4D (0, 2, 1, 3) head transpose (most frequent permute in GPT)
        if rank == 4 && axes == [0, 2, 1, 3] {
            let (d0, d1, d2, d3) = (shape[0], shape[1], shape[2], shape[3]);
            for i0 in 0..d0 {
                for i1 in 0..d1 {
                    for i2 in 0..d2 {
                        let src_off = ((i0 * d1 + i1) * d2 + i2) * d3;
                        let dst_off = ((i0 * d2 + i2) * d1 + i1) * d3;
                        out[dst_off..dst_off + d3].copy_from_slice(&buf[src_off..src_off + d3]);
                    }
                }
            }
            return out;
        }

        let in_strides = compute_strides(shape);
        let out_strides = compute_strides(&out_shape);
        let mapped_in_strides: Vec<usize> = axes.iter().map(|&ax| in_strides[ax]).collect();

        for (out_idx, out_val) in out.iter_mut().enumerate() {
            let mut rem = out_idx;
            let mut in_idx = 0usize;
            for d in 0..rank {
                let coord = rem / out_strides[d];
                rem %= out_strides[d];
                in_idx += coord * mapped_in_strides[d];
            }
            *out_val = buf[in_idx];
        }
        out
    }

    fn slice_axis(
        buf: &Self::FloatBuffer,
        shape: &[usize],
        axis: usize,
        start: usize,
        len: usize,
    ) -> Self::FloatBuffer {
        let outer: usize = shape[..axis].iter().copied().product();
        let axis_dim = shape[axis];
        let inner: usize = shape[axis + 1..].iter().copied().product();
        let mut out = vec![0.0f32; outer * len * inner];

        let src_block = axis_dim * inner;
        let dst_block = len * inner;
        let offset = start * inner;

        for o in 0..outer {
            let s = o * src_block + offset;
            let d = o * dst_block;
            out[d..d + dst_block].copy_from_slice(&buf[s..s + dst_block]);
        }
        out
    }

    fn slice_axis_backward(
        grad_out: &Self::FloatBuffer,
        in_shape: &[usize],
        axis: usize,
        start: usize,
        len: usize,
    ) -> Self::FloatBuffer {
        let outer: usize = in_shape[..axis].iter().copied().product();
        let axis_dim = in_shape[axis];
        let inner: usize = in_shape[axis + 1..].iter().copied().product();
        let mut grad_in = vec![0.0f32; outer * axis_dim * inner];

        let dst_block = axis_dim * inner;
        let src_block = len * inner;
        let offset = start * inner;

        for o in 0..outer {
            let d = o * dst_block + offset;
            let s = o * src_block;
            grad_in[d..d + src_block].copy_from_slice(&grad_out[s..s + src_block]);
        }
        grad_in
    }

    fn split_last_dim(
        buf: &Self::FloatBuffer,
        outer: usize,
        total_last: usize,
        chunks: usize,
    ) -> Vec<Self::FloatBuffer> {
        assert_eq!(total_last % chunks, 0);
        let chunk_size = total_last / chunks;
        let mut outs = vec![vec![0.0f32; outer * chunk_size]; chunks];
        for o in 0..outer {
            let row = &buf[o * total_last..(o + 1) * total_last];
            for c in 0..chunks {
                outs[c][o * chunk_size..(o + 1) * chunk_size]
                    .copy_from_slice(&row[c * chunk_size..(c + 1) * chunk_size]);
            }
        }
        outs
    }

    fn concat_last_dim(
        bufs: &[&Self::FloatBuffer],
        outer: usize,
        chunk_size: usize,
    ) -> Self::FloatBuffer {
        let chunks = bufs.len();
        let total_last = chunks * chunk_size;
        let mut out = vec![0.0f32; outer * total_last];
        for o in 0..outer {
            let dst_row = &mut out[o * total_last..(o + 1) * total_last];
            for (c, b) in bufs.iter().enumerate() {
                dst_row[c * chunk_size..(c + 1) * chunk_size]
                    .copy_from_slice(&b[o * chunk_size..(o + 1) * chunk_size]);
            }
        }
        out
    }

    fn repeat_kv_heads(
        buf: &Self::FloatBuffer,
        b: usize,
        n_kv_head: usize,
        t: usize,
        d: usize,
        repeats: usize,
    ) -> Self::FloatBuffer {
        if repeats == 1 {
            return buf.clone();
        }
        let head_elems = t * d;
        let n_q_head = n_kv_head * repeats;
        let mut out = vec![0.0f32; b * n_q_head * head_elems];
        for bi in 0..b {
            for h in 0..n_kv_head {
                let src_off = (bi * n_kv_head + h) * head_elems;
                let src = &buf[src_off..src_off + head_elems];
                for r in 0..repeats {
                    let dst_h = h * repeats + r;
                    let dst_off = (bi * n_q_head + dst_h) * head_elems;
                    out[dst_off..dst_off + head_elems].copy_from_slice(src);
                }
            }
        }
        out
    }

    fn repeat_kv_heads_backward(
        grad_out: &Self::FloatBuffer,
        b: usize,
        n_kv_head: usize,
        t: usize,
        d: usize,
        repeats: usize,
    ) -> Self::FloatBuffer {
        if repeats == 1 {
            return grad_out.clone();
        }
        let head_elems = t * d;
        let n_q_head = n_kv_head * repeats;
        let mut grad_in = vec![0.0f32; b * n_kv_head * head_elems];
        for bi in 0..b {
            for h in 0..n_kv_head {
                let dst_off = (bi * n_kv_head + h) * head_elems;
                let dst = &mut grad_in[dst_off..dst_off + head_elems];
                for r in 0..repeats {
                    let src_h = h * repeats + r;
                    let src_off = (bi * n_q_head + src_h) * head_elems;
                    let src = &grad_out[src_off..src_off + head_elems];
                    for i in 0..head_elems {
                        dst[i] += src[i];
                    }
                }
            }
        }
        grad_in
    }

    fn causal_mask_fill(
        buf: &Self::FloatBuffer,
        batch_heads: usize,
        t: usize,
        fill: f32,
    ) -> Self::FloatBuffer {
        let mut out = buf.clone();
        let mat = t * t;
        for bh in 0..batch_heads {
            let slice = &mut out[bh * mat..(bh + 1) * mat];
            for i in 0..t {
                for j in (i + 1)..t {
                    slice[i * t + j] = fill;
                }
            }
        }
        out
    }

    fn causal_mask_backward(
        grad_out: &Self::FloatBuffer,
        batch_heads: usize,
        t: usize,
    ) -> Self::FloatBuffer {
        Self::causal_mask_fill(grad_out, batch_heads, t, 0.0)
    }

    fn embedding_forward(
        weight: &Self::FloatBuffer,
        vocab: usize,
        embd: usize,
        indices: &Self::IntBuffer,
    ) -> Self::FloatBuffer {
        let mut out = vec![0.0f32; indices.len() * embd];
        for (pos, &idx) in indices.iter().enumerate() {
            let idx = idx as usize;
            assert!(
                idx < vocab,
                "Embedding index {} out of bounds for vocab_size {}",
                idx,
                vocab
            );
            out[pos * embd..(pos + 1) * embd]
                .copy_from_slice(&weight[idx * embd..(idx + 1) * embd]);
        }
        out
    }

    fn embedding_backward(
        grad_out: &Self::FloatBuffer,
        vocab: usize,
        embd: usize,
        indices: &Self::IntBuffer,
    ) -> Self::FloatBuffer {
        let mut grad_weight = vec![0.0f32; vocab * embd];
        for (pos, &idx) in indices.iter().enumerate() {
            let idx = idx as usize;
            assert!(
                idx < vocab,
                "Embedding index {} out of bounds for vocab_size {}",
                idx,
                vocab
            );
            let src = &grad_out[pos * embd..(pos + 1) * embd];
            let dst = &mut grad_weight[idx * embd..(idx + 1) * embd];
            for j in 0..embd {
                dst[j] += src[j];
            }
        }
        grad_weight
    }

    fn gelu_forward(x: &Self::FloatBuffer) -> Self::FloatBuffer {
        const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
        let compute = |v: f32| -> f32 {
            let xf = v as f64;
            (0.5 * xf * (1.0 + erf_f64(xf * INV_SQRT_2))) as f32
        };
        #[cfg(feature = "parallel")]
        if x.len() >= PARALLEL_THRESHOLD {
            return x.par_iter().map(|&v| compute(v)).collect();
        }
        x.iter().map(|&v| compute(v)).collect()
    }

    fn gelu_backward(x: &Self::FloatBuffer, grad_out: &Self::FloatBuffer) -> Self::FloatBuffer {
        const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
        const INV_SQRT_2PI: f64 = 0.3989422804014327;
        let compute = |xv: f32, gv: f32| -> f32 {
            let xf = xv as f64;
            let cdf = 0.5 * (1.0 + erf_f64(xf * INV_SQRT_2));
            let pdf = INV_SQRT_2PI * (-0.5 * xf * xf).exp();
            ((cdf + xf * pdf) * (gv as f64)) as f32
        };
        #[cfg(feature = "parallel")]
        if x.len() >= PARALLEL_THRESHOLD {
            return x
                .par_iter()
                .zip(grad_out.par_iter())
                .map(|(&xv, &gv)| compute(xv, gv))
                .collect();
        }
        x.iter()
            .zip(grad_out.iter())
            .map(|(&xv, &gv)| compute(xv, gv))
            .collect()
    }

    fn softmax_forward(x: &Self::FloatBuffer, rows: usize, cols: usize) -> Self::FloatBuffer {
        let mut out = vec![0.0f32; rows * cols];
        let process_row = |x_row: &[f32], o_row: &mut [f32]| {
            let mut max_val = f32::NEG_INFINITY;
            for &v in x_row {
                if v > max_val {
                    max_val = v;
                }
            }
            let mut sum = 0.0f64;
            for (o, &v) in o_row.iter_mut().zip(x_row.iter()) {
                let e = (v - max_val).exp();
                *o = e;
                sum += e as f64;
            }
            let inv_sum = (1.0 / sum) as f32;
            for o in o_row.iter_mut() {
                *o *= inv_sum;
            }
        };
        #[cfg(feature = "parallel")]
        if rows * cols >= PARALLEL_THRESHOLD {
            out.par_chunks_mut(cols)
                .zip(x.par_chunks(cols))
                .for_each(|(o_row, x_row)| process_row(x_row, o_row));
            return out;
        }
        for (o_row, x_row) in out.chunks_mut(cols).zip(x.chunks(cols)) {
            process_row(x_row, o_row);
        }
        out
    }

    fn softmax_backward(
        probs: &Self::FloatBuffer,
        grad_out: &Self::FloatBuffer,
        rows: usize,
        cols: usize,
    ) -> Self::FloatBuffer {
        let mut grad_in = vec![0.0f32; rows * cols];
        let process_row = |p_row: &[f32], g_row: &[f32], out_row: &mut [f32]| {
            let mut dot = 0.0f64;
            for j in 0..cols {
                dot += (g_row[j] as f64) * (p_row[j] as f64);
            }
            let dot = dot as f32;
            for j in 0..cols {
                out_row[j] = p_row[j] * (g_row[j] - dot);
            }
        };
        #[cfg(feature = "parallel")]
        if rows * cols >= PARALLEL_THRESHOLD {
            grad_in
                .par_chunks_mut(cols)
                .zip(probs.par_chunks(cols).zip(grad_out.par_chunks(cols)))
                .for_each(|(o, (p, g))| process_row(p, g, o));
            return grad_in;
        }
        for ((o, p), g) in grad_in
            .chunks_mut(cols)
            .zip(probs.chunks(cols))
            .zip(grad_out.chunks(cols))
        {
            process_row(p, g, o);
        }
        grad_in
    }

    fn layer_norm_forward(
        x: &Self::FloatBuffer,
        weight: &Self::FloatBuffer,
        bias: Option<&Self::FloatBuffer>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> (Self::FloatBuffer, Self::FloatBuffer, Self::FloatBuffer) {
        let mut out = vec![0.0f32; rows * cols];
        let mut mean = vec![0.0f32; rows];
        let mut rstd = vec![0.0f32; rows];
        let inv_cols = 1.0 / (cols as f64);
        let eps_f64 = eps as f64;

        let process_row = |x_row: &[f32], o_row: &mut [f32], m_out: &mut f32, r_out: &mut f32| {
            let mut sum = 0.0f64;
            for &v in x_row {
                sum += v as f64;
            }
            let mu = sum * inv_cols;

            let mut var_sum = 0.0f64;
            for &v in x_row {
                let d = (v as f64) - mu;
                var_sum += d * d;
            }
            let r = 1.0 / (var_sum * inv_cols + eps_f64).sqrt();

            *m_out = mu as f32;
            *r_out = r as f32;

            if let Some(b) = bias {
                for j in 0..cols {
                    let xhat = (((x_row[j] as f64) - mu) * r) as f32;
                    o_row[j] = weight[j] * xhat + b[j];
                }
            } else {
                for j in 0..cols {
                    let xhat = (((x_row[j] as f64) - mu) * r) as f32;
                    o_row[j] = weight[j] * xhat;
                }
            }
        };

        #[cfg(feature = "parallel")]
        if rows * cols >= PARALLEL_THRESHOLD {
            out.par_chunks_mut(cols)
                .zip(x.par_chunks(cols))
                .zip(mean.par_iter_mut().zip(rstd.par_iter_mut()))
                .for_each(|((o_row, x_row), (m_out, r_out))| {
                    process_row(x_row, o_row, m_out, r_out)
                });
            return (out, mean, rstd);
        }

        for r in 0..rows {
            let x_row = &x[r * cols..(r + 1) * cols];
            let o_row = &mut out[r * cols..(r + 1) * cols];
            process_row(x_row, o_row, &mut mean[r], &mut rstd[r]);
        }
        (out, mean, rstd)
    }

    fn layer_norm_backward(
        x: &Self::FloatBuffer,
        weight: &Self::FloatBuffer,
        mean: &Self::FloatBuffer,
        rstd: &Self::FloatBuffer,
        grad_out: &Self::FloatBuffer,
        rows: usize,
        cols: usize,
        has_bias: bool,
    ) -> (
        Self::FloatBuffer,
        Self::FloatBuffer,
        Option<Self::FloatBuffer>,
    ) {
        let mut grad_x = vec![0.0f32; rows * cols];
        let inv_cols = 1.0 / (cols as f64);

        #[cfg(feature = "parallel")]
        if rows * cols >= PARALLEL_THRESHOLD {
            let (gw_f64, gb_f64) = grad_x
                .par_chunks_mut(cols)
                .enumerate()
                .fold(
                    || {
                        (
                            vec![0.0f64; cols],
                            if has_bias { vec![0.0f64; cols] } else { Vec::new() },
                        )
                    },
                    |(mut gw, mut gb), (r, gx_row)| {
                        let x_row = &x[r * cols..(r + 1) * cols];
                        let g_row = &grad_out[r * cols..(r + 1) * cols];
                        let mu = mean[r] as f64;
                        let rs = rstd[r] as f64;

                        let mut sum_u = 0.0f64;
                        let mut sum_u_xhat = 0.0f64;
                        for j in 0..cols {
                            let xhat = ((x_row[j] as f64) - mu) * rs;
                            let g = g_row[j] as f64;
                            let u = g * (weight[j] as f64);
                            gw[j] += g * xhat;
                            if has_bias {
                                gb[j] += g;
                            }
                            sum_u += u;
                            sum_u_xhat += u * xhat;
                        }
                        let mean_u = sum_u * inv_cols;
                        let mean_u_xhat = sum_u_xhat * inv_cols;
                        for j in 0..cols {
                            let xhat = ((x_row[j] as f64) - mu) * rs;
                            let u = (g_row[j] as f64) * (weight[j] as f64);
                            gx_row[j] = (rs * (u - mean_u - xhat * mean_u_xhat)) as f32;
                        }
                        (gw, gb)
                    },
                )
                .reduce(
                    || {
                        (
                            vec![0.0f64; cols],
                            if has_bias { vec![0.0f64; cols] } else { Vec::new() },
                        )
                    },
                    |(mut gw1, mut gb1), (gw2, gb2)| {
                        for j in 0..cols {
                            gw1[j] += gw2[j];
                        }
                        if has_bias {
                            for j in 0..cols {
                                gb1[j] += gb2[j];
                            }
                        }
                        (gw1, gb1)
                    },
                );
            let grad_w: Vec<f32> = gw_f64.into_iter().map(|v| v as f32).collect();
            let grad_b = if has_bias {
                Some(gb_f64.into_iter().map(|v| v as f32).collect())
            } else {
                None
            };
            return (grad_x, grad_w, grad_b);
        }

        let mut gw = vec![0.0f64; cols];
        let mut gb = if has_bias {
            vec![0.0f64; cols]
        } else {
            Vec::new()
        };

        for r in 0..rows {
            let x_row = &x[r * cols..(r + 1) * cols];
            let g_row = &grad_out[r * cols..(r + 1) * cols];
            let gx_row = &mut grad_x[r * cols..(r + 1) * cols];
            let mu = mean[r] as f64;
            let rs = rstd[r] as f64;

            let mut sum_u = 0.0f64;
            let mut sum_u_xhat = 0.0f64;
            for j in 0..cols {
                let xhat = ((x_row[j] as f64) - mu) * rs;
                let g = g_row[j] as f64;
                let u = g * (weight[j] as f64);
                gw[j] += g * xhat;
                if has_bias {
                    gb[j] += g;
                }
                sum_u += u;
                sum_u_xhat += u * xhat;
            }
            let mean_u = sum_u * inv_cols;
            let mean_u_xhat = sum_u_xhat * inv_cols;
            for j in 0..cols {
                let xhat = ((x_row[j] as f64) - mu) * rs;
                let u = (g_row[j] as f64) * (weight[j] as f64);
                gx_row[j] = (rs * (u - mean_u - xhat * mean_u_xhat)) as f32;
            }
        }

        let grad_w: Vec<f32> = gw.into_iter().map(|v| v as f32).collect();
        let grad_b = if has_bias {
            Some(gb.into_iter().map(|v| v as f32).collect())
        } else {
            None
        };
        (grad_x, grad_w, grad_b)
    }

    fn cross_entropy_forward(
        logits: &Self::FloatBuffer,
        targets: &Self::IntBuffer,
        rows: usize,
        vocab: usize,
    ) -> (f32, usize) {
        let row_loss = |r: usize| -> Option<f64> {
            let t = targets[r];
            if t == IGNORE_INDEX {
                return None;
            }
            let t_idx = t as usize;
            assert!(
                t_idx < vocab,
                "CrossEntropy target {} out of bounds for vocab/output_size {}",
                t_idx,
                vocab
            );
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut max_val = f32::NEG_INFINITY;
            for &v in row {
                if v > max_val {
                    max_val = v;
                }
            }
            let max_f = max_val as f64;
            let mut sum_exp = 0.0f64;
            for &v in row {
                sum_exp += ((v as f64) - max_f).exp();
            }
            let lse = max_f + sum_exp.ln();
            Some(lse - (row[t_idx] as f64))
        };

        #[cfg(feature = "parallel")]
        if rows * vocab >= PARALLEL_THRESHOLD {
            let (total_loss, valid) = (0..rows)
                .into_par_iter()
                .fold(
                    || (0.0f64, 0usize),
                    |(sum, cnt), r| match row_loss(r) {
                        Some(l) => (sum + l, cnt + 1),
                        None => (sum, cnt),
                    },
                )
                .reduce(|| (0.0, 0), |(s1, c1), (s2, c2)| (s1 + s2, c1 + c2));
            return if valid == 0 {
                (0.0, 0)
            } else {
                ((total_loss / valid as f64) as f32, valid)
            };
        }

        let mut total_loss = 0.0f64;
        let mut valid = 0usize;
        for r in 0..rows {
            if let Some(l) = row_loss(r) {
                total_loss += l;
                valid += 1;
            }
        }
        if valid == 0 {
            (0.0, 0)
        } else {
            ((total_loss / valid as f64) as f32, valid)
        }
    }

    fn cross_entropy_backward(
        logits: &Self::FloatBuffer,
        targets: &Self::IntBuffer,
        rows: usize,
        vocab: usize,
        grad_loss: f32,
        valid_count: usize,
    ) -> Self::FloatBuffer {
        let mut grad = vec![0.0f32; rows * vocab];
        if valid_count == 0 {
            return grad;
        }
        let scale = (grad_loss as f64) / (valid_count as f64);

        let process_row = |r: usize, g_row: &mut [f32]| {
            let t = targets[r];
            if t == IGNORE_INDEX {
                return;
            }
            let t_idx = t as usize;
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut max_val = f32::NEG_INFINITY;
            for &v in row {
                if v > max_val {
                    max_val = v;
                }
            }
            let max_f = max_val as f64;
            let mut sum_exp = 0.0f64;
            for &v in row {
                sum_exp += ((v as f64) - max_f).exp();
            }
            let inv_sum = 1.0 / sum_exp;
            for j in 0..vocab {
                let p = ((row[j] as f64) - max_f).exp() * inv_sum;
                let indicator = if j == t_idx { 1.0 } else { 0.0 };
                g_row[j] = (scale * (p - indicator)) as f32;
            }
        };

        #[cfg(feature = "parallel")]
        if rows * vocab >= PARALLEL_THRESHOLD {
            grad.par_chunks_mut(vocab)
                .enumerate()
                .for_each(|(r, g_row)| process_row(r, g_row));
            return grad;
        }

        for (r, g_row) in grad.chunks_mut(vocab).enumerate() {
            process_row(r, g_row);
        }
        grad
    }

    fn dropout_forward(
        x: &Self::FloatBuffer,
        p: f32,
        seed: u64,
    ) -> (Self::FloatBuffer, Self::MaskBuffer) {
        assert!((0.0..1.0).contains(&p), "Dropout p must be in [0, 1)");
        let len = x.len();
        let scale = 1.0 / (1.0 - p);
        let mut out = vec![0.0f32; len];
        let mut mask = vec![0u8; len];
        let chunk_size = 1024usize;

        #[cfg(feature = "parallel")]
        if len >= PARALLEL_THRESHOLD {
            out.par_chunks_mut(chunk_size)
                .zip(mask.par_chunks_mut(chunk_size))
                .zip(x.par_chunks(chunk_size))
                .enumerate()
                .for_each(|(chunk_idx, ((oc, mc), xc))| {
                    let mut rng = Rng::seed_from_u64(derive_seed(seed, chunk_idx as u64));
                    for i in 0..xc.len() {
                        if rng.next_f32_unit() >= p {
                            mc[i] = 1;
                            oc[i] = xc[i] * scale;
                        } else {
                            mc[i] = 0;
                            oc[i] = 0.0;
                        }
                    }
                });
            return (out, mask);
        }

        for (chunk_idx, ((oc, mc), xc)) in out
            .chunks_mut(chunk_size)
            .zip(mask.chunks_mut(chunk_size))
            .zip(x.chunks(chunk_size))
            .enumerate()
        {
            let mut rng = Rng::seed_from_u64(derive_seed(seed, chunk_idx as u64));
            for i in 0..xc.len() {
                if rng.next_f32_unit() >= p {
                    mc[i] = 1;
                    oc[i] = xc[i] * scale;
                } else {
                    mc[i] = 0;
                    oc[i] = 0.0;
                }
            }
        }
        (out, mask)
    }

    fn dropout_backward(
        grad_out: &Self::FloatBuffer,
        mask: &Self::MaskBuffer,
        p: f32,
    ) -> Self::FloatBuffer {
        let scale = 1.0 / (1.0 - p);
        let mut grad_in = vec![0.0f32; grad_out.len()];
        #[cfg(feature = "parallel")]
        if grad_out.len() >= PARALLEL_THRESHOLD {
            grad_in
                .par_iter_mut()
                .zip(grad_out.par_iter().zip(mask.par_iter()))
                .for_each(|(gi, (&go, &m))| {
                    *gi = if m != 0 { go * scale } else { 0.0 };
                });
            return grad_in;
        }
        for i in 0..grad_out.len() {
            grad_in[i] = if mask[i] != 0 {
                grad_out[i] * scale
            } else {
                0.0
            };
        }
        grad_in
    }

    fn adamw_step(
        param: &mut Self::FloatBuffer,
        grad: &Self::FloatBuffer,
        m: &mut Self::FloatBuffer,
        v: &mut Self::FloatBuffer,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u64,
    ) {
        let b1 = beta1 as f64;
        let b2 = beta2 as f64;
        let bias_corr1 = 1.0 - b1.powf(step as f64);
        let bias_corr2 = 1.0 - b2.powf(step as f64);
        let step_size = (lr as f64) / bias_corr1;
        let inv_sqrt_bc2 = 1.0 / bias_corr2.sqrt();
        let decay_factor = 1.0 - (lr as f64) * (weight_decay as f64);
        let eps_f = eps as f64;

        let update = |p: &mut f32, g: f32, mi: &mut f32, vi: &mut f32| {
            let mut pf = (*p as f64) * decay_factor;
            let gf = g as f64;
            let mf = b1 * (*mi as f64) + (1.0 - b1) * gf;
            let vf = b2 * (*vi as f64) + (1.0 - b2) * gf * gf;
            *mi = mf as f32;
            *vi = vf as f32;
            let denom = vf.sqrt() * inv_sqrt_bc2 + eps_f;
            pf -= step_size * (mf / denom);
            *p = pf as f32;
        };

        #[cfg(feature = "parallel")]
        if param.len() >= PARALLEL_THRESHOLD {
            param
                .par_iter_mut()
                .zip(grad.par_iter())
                .zip(m.par_iter_mut().zip(v.par_iter_mut()))
                .for_each(|((p, &g), (mi, vi))| update(p, g, mi, vi));
            return;
        }

        for i in 0..param.len() {
            update(&mut param[i], grad[i], &mut m[i], &mut v[i]);
        }
    }
}
