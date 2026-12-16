#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"
#include "qsa-topk-sparse.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row (or per column range of a long row): fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    constexpr int64_t nv16 = sizeof(int4)/sizeof(T);
    const int64_t n_unit = vec ? nv16 : 1;
    const int64_t c0 = n_unit*((int64_t) blockIdx.y*(n_kv/n_unit)/gridDim.y);
    const int64_t c1 = blockIdx.y + 1 == gridDim.y ? n_kv : n_unit*((int64_t) (blockIdx.y + 1)*(n_kv/n_unit)/gridDim.y);
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = c0/nv + threadIdx.x; i < c1/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= c0 && c < c1) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p >= c0 && p < c1) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= c0 && c < c1) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    // a long row is split over blocks that each fill and scatter into their own range of columns, in 16-byte units
    // (GGML_CUDA_TOP_K_MASK_SPLIT=0: one block per row; HIP and MUSA keep one block per row, the split was not run there)
    static const bool split = [] {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        return false;
#else
        const char * e = getenv("GGML_CUDA_TOP_K_MASK_SPLIT");
        return e == nullptr || atoi(e) != 0;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    }();
    const int64_t n_split = vec && split ? std::max<int64_t>(1, std::min<int64_t>(n_kv/4096, 64)) : 1;
    const dim3 grid_dims(ggml_nrows(dst), n_split, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_top_k_mask_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }
    __syncthreads();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if (e < n_top*n_blk) {
            const int64_t k = e / n_blk;
            const int32_t p = picks[k];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < k);
            }
            d = r*n_blk + e % n_blk;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per row, the same list as top_k_rows_kernel without its loop over all picks for every list entry: a counting sort of
// the picks over the n_pick cells in shared memory. A list entry depends only on the cell of its pick, so picks of the same cell
// need no order among them; the picks below 0 come first and the picks at or past n_pick last, as in the sorted CPU list
template <typename T, int block_size>
static __global__ void top_k_rows_count_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int n_top, const int n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    // count[n_pick]: picks per cell, then the list position of the cell's first pick; cells[n_top]: the cell of each list
    // position in sorted order, -1 where the pick is not live
    extern __shared__ int32_t smem_count[];
    int32_t * count = smem_count;
    int32_t * cells = smem_count + n_pick;
    __shared__ int32_t part[block_size/32];
    __shared__ int32_t n_lo;
    __shared__ int32_t n_hi;

    for (int v = threadIdx.x; v < n_pick; v += block_size) {
        count[v] = 0;
    }
    if (threadIdx.x == 0) {
        n_lo = 0;
        n_hi = 0;
    }
    __syncthreads();

    ggml_cuda_pdl_sync();

    for (int j = threadIdx.x; j < n_top; j += block_size) {
        const int32_t p = top_k_row[j*sk0];
        if (p < 0) {
            atomicAdd(&n_lo, 1);
        } else if (p >= n_pick) {
            atomicAdd(&n_hi, 1);
        } else {
            atomicAdd(count + p, 1);
        }
    }
    __syncthreads();

    // exclusive scan of the counts: each thread owns a contiguous range of cells
    const int chunk = (n_pick + block_size - 1)/block_size;
    const int v0    = min(n_pick, (int) threadIdx.x*chunk);
    const int v1    = min(n_pick, v0 + chunk);
    int sum = 0;
    for (int v = v0; v < v1; ++v) {
        sum += count[v];
    }
    // inclusive scan of the range sums within each warp, then over the warp totals
    constexpr int warp_size = 32;
    constexpr int n_warps   = block_size/warp_size;
    static_assert(n_warps <= warp_size, "one warp scans the warp totals");
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    int incl = sum;
#pragma unroll
    for (int off = 1; off < warp_size; off <<= 1) {
        const int add = ggml_cuda_shfl_up(incl, off, warp_size);
        incl += lane >= off ? add : 0;
    }
    if (lane == warp_size - 1) {
        part[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        int t = lane < n_warps ? part[lane] : 0;
#pragma unroll
        for (int off = 1; off < warp_size; off <<= 1) {
            const int add = ggml_cuda_shfl_up(t, off, warp_size);
            t += lane >= off ? add : 0;
        }
        if (lane < n_warps) {
            part[lane] = t;
        }
    }
    __syncthreads();

    int pos = n_lo + (warp > 0 ? part[warp - 1] : 0) + incl - sum;
    for (int v = v0; v < v1; ++v) {
        const int c = count[v];
        if (c == 0) {
            continue;
        }
        const bool live = !score || score[v*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
        for (int i = 0; i < c; ++i) {
            cells[pos + i] = live ? v : -1;
        }
        pos += c;
    }
    for (int r = threadIdx.x; r < n_lo; r += block_size) {
        cells[r] = -1;
    }
    for (int r = n_top - n_hi + threadIdx.x; r < n_top; r += block_size) {
        cells[r] = -1;
    }
    __syncthreads();

    // list entry d = r*n_blk + b holds block b of the pick of rank r, then come the extra cells and the padding
    const int64_t n_list = (int64_t) n_top*n_blk;
    for (int64_t d = threadIdx.x; d < n_res; d += block_size) {
        int32_t c = -1;
        if (d < n_list) {
            const int32_t v = cells[d / n_blk];
            if (v >= 0) {
                c = blocks ? blocks[(d % n_blk)*sb0 + v*sb1] : v;
            }
        } else if (d < n_list + n_extra) {
            c = extra[(d - n_list)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    // one block per row with a counting sort of the picks while the counts fit in shared memory, before Ada Lovelace: there the
    // rank loop takes about twice as long (Ampere, 512 picks: 14.6 -> 7.9 us per row list), on Blackwell both take about 9 us
    // (GGML_CUDA_TOP_K_ROWS_COUNT=0: always the loop, 1: the counting sort on every device; HIP and MUSA keep the loop, the
    // counting sort was not run there)
    static const int count_env = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_ROWS_COUNT");
        return e == nullptr ? -1 : atoi(e);
    }();
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    const bool count_sort = false;
    GGML_UNUSED(count_env);
#else
    const bool count_sort = count_env < 0 ? ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_ADA_LOVELACE : count_env != 0;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    constexpr int count_block_size = 512;
    constexpr int count_max        = 8192; // n_pick + n_top ints, 32 KiB
    const int64_t n_top = top_k->ne[0];
    if (count_sort && n_top >= 1 && n_pick >= 1 && n_pick + n_top <= count_max && ggml_nrows(dst) <= INT_MAX) {
        const dim3 block_dims(count_block_size, 1, 1);
        const dim3 grid_dims(ggml_nrows(dst), 1, 1);
        const size_t smem = (n_pick + n_top)*sizeof(int32_t);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

        ggml_cuda_kernel_launch(top_k_rows_count_kernel<T, count_block_size>, launch_params,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                n_res, dst->ne[1], dst->ne[2], n_kv,
                (int) n_top, (int) n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        return;
    }

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const size_t smem = top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// TKV (experiment): tiered KV cache, see ggml-tkv.h
//
// Device K/V tensors (shared by all tiered layers), one region per layer:
//   [ ring | cache (4-way sets of 4-cell groups) | spill ]
//   ring     the most recent cells of the layer, written by SET_ROWS: cell c of group g sits at 4*(g % (n_ring/4)) + c % 4
//   cache    groups pulled by earlier steps; every ubatch, decode included, addresses a prefix sized to the context (up to n_pcache)
//   spill    the picked groups of this step that found no way in the cache
// Per attention layer (or per chunk of its rows) the mask op runs these kernels, with no host involvement and no stream
// sync:
//   fill     -inf mask rows, the tail cells of the ring, stamp the cached groups this step picks (skipped on the list
//            and tile paths)
//   claim    flag each picked group that is in neither the ring nor the cache, once, and the highest flagged group;
//            it also stamps the cached groups it sees (fill's stamping, needed where fill is skipped)
//   place    one warp per set: the flagged groups take free ways in ascending group order
//   spill    one block: the groups left without a way take spill slots in ascending group order (past the end: overflow)
//   pull     copy the queued groups from the mapped host store
//   mark     unmask the cells of every pick, then advance the epoch
//   list     instead of mark when the #520 sparse plan takes the node (<= 16 rows): ascending cell lists per row, the
//            same cells mark would unmask, and the same epoch and status closing (ggml_cuda_tkv_lists)
//   tiles    instead of fill and mark when the attention gathers 8-query tiles (a prefill chunk, window <= ~384K
//            cells): the tile bitmaps of the attention's compaction, from the placed picks, and the mask written only
//            in the groups a tile lists, with mark's closing (ggml_cuda_tkv_bits)
// The host only maintains the rings: once per ubatch, before its graph, it flushes ring groups that are about to be
// overwritten into the host store and loads groups that come back to the ring.
// ---------------------------------------------------------------------------------------------------------------------
#include "ggml-tkv.h"

#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define TKV_KPOOL      4
#define TKV_R_MAX      4      // rows of a decode step
#define TKV_TOP_MAX    512    // picks per row

// mapped status block, int32 words
#define TKV_ST_OVERFLOW 0
#define TKV_ST_ROWS     1     // most rows of a step since the last read
#define TKV_ST_SPILL    80    // + layer: most spill slots a step used since the last read
#define TKV_ST_UNION    144   // + layer: most distinct groups outside the ring a step picked since the last read
#define TKV_WAYS_LOG2   2
#define TKV_WAYS        (1 << TKV_WAYS_LOG2) // ways of a cache set (round 11: 8 spilled more at 560K and overflowed)
#define TKV_SPILL_MIN   8192  // spill cells of a larger ubatch while the context fits in the cache
#define TKV_ST_PULLS    208   // 64-bit: groups pulled from the host store since the last report (LLAMA_TKV_STATS)
#define TKV_ST_REPULL   212   // 64-bit: pulls of groups the layer's previous chunk had in its spill area (G4's ceiling)
#define TKV_ST_OPS      210   // 64-bit: mask ops since the last report
#define TKV_ST_WORDS    256

struct tkv_ring_op {
    int32_t rslot;
    int32_t g_old;
    int32_t g_new;
    bool    load;
};

struct tkv_state {
    int     n_layers = 0;
    size_t  row_k = 0, row_v = 0, group_bytes = 0;
    int64_t n_cells = 0, n_groups = 0, n_ring_cells = 0, n_cache = 0, n_pcache = 0, n_scratch = 0, pcache_base = 0, cache_base = 0, spill_base = 0, n_total = 0, n_region = 0;
    int32_t *  dtag_dev = nullptr; // [layer][slot] group of a decode cache slot
    uint32_t * duse_dev = nullptr; // [layer][slot] epoch of its last use
    bool flush_tags = false;
    int32_t stale_lo = INT32_MAX, stale_hi = -1; // groups whose cached copies a ubatch makes stale
    int32_t *  work_dev = nullptr; // queued pulls of a step: group, device cell
    int32_t n_ring = 0;

    char * k_dev = nullptr;
    char * v_dev = nullptr;

    // host view of the ring, and the copy the device reads (mapped), published while the device is idle
    std::vector<int32_t> ring_owner;
    int32_t * ring_owner_dev = nullptr;
    std::vector<uint8_t> ring_dirty;
    std::vector<uint8_t> cold_valid;
    std::vector<tkv_ring_op> ring_ops;
    std::vector<int32_t> written_now; // ring rows (ring slot*4 + cell % 4) the inputs of a ubatch write
    bool dirty = false;

    char * cold      = nullptr; // pinned, mapped: [layer][group] -> K rows | V rows
    size_t cold_size = 0;
    size_t cold_stride = 0;     // bytes per layer
    // the store is reserved for the whole context and pinned in chunks as the cells fill up:
    // pinned memory cannot be reclaimed, and idle pinned memory is what weights on the CPU would page through
    bool    lazy     = false;
    size_t  commit   = 0;       // bytes per layer pinned so far
    size_t  chunk    = 0;       // unit of pinning, a multiple of a group: copies of a run of groups stop at its end
    int64_t chunk_groups = 0;
    int64_t g_hi     = -1;      // highest group written
    std::vector<void *> pinned;
    std::vector<size_t> pinned_from; // byte offset in its layer of each registration (they run in commit order)

    int32_t *  status    = nullptr; // mapped
    uint32_t * mark_dev  = nullptr; // [n_groups] epoch of the last claim
    uint32_t * miss_dev  = nullptr; // [n_groups] epoch of the last step that found the group in neither the ring nor the cache
    uint32_t * ovf_dev   = nullptr; // [n_groups] epoch of the last step that sent the group to the spill area
    int32_t *  slot_dev  = nullptr; // [n_groups] scratch slot of the claim
    int32_t *  cnt_dev   = nullptr; // [0] slots taken, [1] epoch, [2] pulls, [3] distinct, [5] to spill, [6] highest flagged group + 1

    // prefill ubatches since the last take_peak
    int64_t peak_groups = -1;
    int64_t peak_union  = 0;
    bool    drop_peak   = false; // forgotten: the next take_peak reports no peak
    int     last_il     = -1;    // layer of the last mask op (stats: a chunk after one of its own layer)
    uint64_t n_overflow = 0;

    // the store holds every group of a layer at its index
    char * cold_ptr(int il, int64_t g) const { return cold + (size_t) il*cold_stride + (size_t) g*group_bytes; }
};

// LLAMA_TKV_STATS=1: count pulled groups and mask ops on the device, report them at each forget (off: the kernels
// skip the counters)
static bool tkv_stats_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_TKV_STATS"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// the caches by id - 1, a context of a draft model has its own
static std::vector<tkv_state *> g_tkvs;

// lazy store: pin the groups up to g and 4096 groups beyond, in whole chunks, as the picks of an indexer may run past
// the written cells
static size_t tkv_round_up(size_t x, size_t n) { return (x + n - 1)/n*n; }

// pin bytes [from, to) of every layer; returns the registrations, empty if one failed (those are undone)
static std::vector<void *> tkv_pin(const tkv_state * s, size_t from, size_t to) {
    std::vector<void *> regs;
    for (int il = 0; il < s->n_layers; ++il) {
        char * p = s->cold + (size_t) il*s->cold_stride + from;
        const cudaError_t err = cudaHostRegister(p, to - from, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: cannot pin %.1f MiB of host memory for the KV store: %s\n", __func__,
                    (double) s->n_layers*(to - from)/1048576.0, cudaGetErrorString(err));
            for (void * q : regs) {
                cudaHostUnregister(q);
            }
            return {};
        }
        regs.push_back(p);
        void * dev = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&dev, p, 0));
        GGML_ASSERT(dev == (void *) p && "TKV needs unified addressing");
    }
    return regs;
}

static bool tkv_commit(tkv_state * s, int64_t g) {
    // the stride is whole chunks of address space, only the bytes of the store are pinned
    const size_t cap  = tkv_round_up((size_t) s->n_groups*s->group_bytes, 4096);
    const size_t want = std::min(cap, tkv_round_up((size_t) (g + 1 + 4096)*s->group_bytes, s->chunk));
    if (want > s->commit) {
        std::vector<void *> regs = tkv_pin(s, s->commit, want);
        if (regs.empty()) {
            return false;
        }
        s->pinned.insert(s->pinned.end(), regs.begin(), regs.end());
        s->pinned_from.insert(s->pinned_from.end(), regs.size(), s->commit);
        s->commit = want;
    }
    GGML_LOG_DEBUG("%s: tiered KV: %.1f MiB of host memory pinned\n", __func__, (double) s->n_layers*s->commit/1048576.0);
    return true;
}

static void * tkv_create(ggml_tkv_params * p) {
    GGML_ASSERT(p->n_ring % TKV_KPOOL == 0 && p->n_scratch % TKV_KPOOL == 0);
    GGML_ASSERT(p->n_cache % (TKV_KPOOL*TKV_WAYS) == 0 && p->n_cache > 0 && p->n_pcache % p->n_cache == 0 && p->n_pcache >= p->n_cache);
    GGML_ASSERT(p->n_scratch >= TKV_R_MAX*TKV_TOP_MAX*TKV_KPOOL);
    GGML_ASSERT(p->n_layers <= 64);

    auto * s = new tkv_state;
    s->n_layers     = p->n_layers;
    s->row_k        = p->row_k;
    s->row_v        = p->row_v;
    s->group_bytes  = TKV_KPOOL*(p->row_k + p->row_v);
    s->n_cells      = p->n_cells;
    s->n_groups     = (p->n_cells + TKV_KPOOL - 1)/TKV_KPOOL;
    s->n_ring_cells = p->n_ring;
    s->n_ring       = (int32_t) (p->n_ring/TKV_KPOOL);
    s->n_scratch    = p->n_scratch;
    s->n_cache      = p->n_cache;
    // a layer's region: ring, cache, spill area. Every ubatch, decode steps included, addresses a prefix of the cache
    // sized to the context with the same set mapping, so a decode step hits every group a prompt placed
    s->n_pcache     = p->n_pcache;
    s->cache_base   = p->n_ring;
    s->spill_base   = s->cache_base + p->n_pcache;
    s->n_region     = s->spill_base + p->n_scratch;
    GGML_ASSERT(s->n_region % 256 == 0);
    p->n_fixed = s->spill_base;
    p->n_cache_base = s->cache_base;
    p->n_spill_min  = TKV_SPILL_MIN;
    s->n_total      = (int64_t) p->n_layers*s->n_region;
    GGML_ASSERT(s->n_total == p->n_total);
    p->n_region = s->n_region;
    GGML_ASSERT(s->row_k % 4 == 0 && s->row_v % 4 == 0);
    s->k_dev = (char *) p->k_dev;
    s->v_dev = (char *) p->v_dev;

    s->ring_owner.assign(s->n_ring, -1);
    s->ring_dirty.assign(s->n_ring, 0);
    s->cold_valid.assign(s->n_groups, 0);

    const char * env_lazy = getenv("LLAMA_TKV_LAZY");
    s->lazy = !(env_lazy && atoi(env_lazy) == 0);
    if (s->lazy) {
        // a chunk holds whole groups and whole pages, then a group never spans two registrations
        const auto lcm = [](size_t a, size_t b) { size_t x = a, y = b; while (y) { const size_t t = x % y; x = y; y = t; } return a/x*b; };
        s->chunk  = lcm(s->group_bytes, 4096);
        s->chunk *= std::max<size_t>(1, (32u << 20)/s->chunk);
        s->chunk_groups  = (int64_t) (s->chunk/s->group_bytes);
        s->cold_stride   = tkv_round_up((size_t) s->n_groups*s->group_bytes, s->chunk);
        s->cold_size     = (size_t) s->n_layers*s->cold_stride;
        void * p = mmap(nullptr, s->cold_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            GGML_LOG_ERROR("%s: cannot reserve %.1f MiB of address space for the KV store\n", __func__, s->cold_size/1048576.0);
            delete s;
            return nullptr;
        }
        s->cold = (char *) p;
        // faulting in huge pages can stall on compaction for seconds per GiB when memory is tight
        madvise(s->cold, s->cold_size, MADV_NOHUGEPAGE);
        if (!tkv_commit(s, -1)) {
            for (void * q : s->pinned) {
                cudaHostUnregister(q);
            }
            munmap(s->cold, s->cold_size);
            delete s;
            return nullptr;
        }
    } else {
        s->cold_stride = (size_t) s->n_groups*s->group_bytes;
        s->cold_size   = (size_t) s->n_layers*s->cold_stride;
        const cudaError_t err = cudaHostAlloc((void **) &s->cold, s->cold_size, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            GGML_LOG_ERROR("%s: cannot pin %.1f MiB of host memory for the KV store: %s\n", __func__, s->cold_size/1048576.0, cudaGetErrorString(err));
            delete s;
            return nullptr;
        }
        void * dev = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&dev, s->cold, 0));
        GGML_ASSERT(dev == (void *) s->cold && "TKV needs unified addressing");
    }

    CUDA_CHECK(cudaHostAlloc((void **) &s->status, TKV_ST_WORDS*sizeof(int32_t), cudaHostAllocMapped));
    memset(s->status, 0, TKV_ST_WORDS*sizeof(int32_t));
    // the kernels read the ring owners per pick, so they sit in device memory
    CUDA_CHECK(cudaMalloc((void **) &s->ring_owner_dev, s->n_ring*sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(s->ring_owner_dev, 0xff, s->n_ring*sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc((void **) &s->mark_dev, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(s->mark_dev, 0, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void **) &s->miss_dev, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(s->miss_dev, 0, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void **) &s->ovf_dev, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(s->ovf_dev, 0, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void **) &s->slot_dev, s->n_groups*sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(s->slot_dev, 0xff, s->n_groups*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc((void **) &s->cnt_dev, 16*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc((void **) &s->work_dev, 2*(s->n_region/TKV_KPOOL + 1)*sizeof(int32_t)));
    {
        const int32_t cnt0[16] = { 0, 1 }; // the epoch starts at 1, 0 is "never"
        CUDA_CHECK(cudaMemcpy(s->cnt_dev, cnt0, sizeof(cnt0), cudaMemcpyHostToDevice));
    }
    {
        const size_t nd = (size_t) s->n_layers*(s->n_pcache/TKV_KPOOL) + 1;
        CUDA_CHECK(cudaMalloc((void **) &s->dtag_dev, nd*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &s->duse_dev, nd*sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(s->dtag_dev, 0xff, nd*sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(s->duse_dev, 0,    nd*sizeof(uint32_t)));
    }

    GGML_LOG_INFO("%s: tiered KV: %d layers, %lld cells in %.1f MiB of %shost memory; device: %lld ring cells per layer + %lld scratch cells "
            "(%.1f MiB)\n", __func__, s->n_layers, (long long) s->n_cells, (double) s->n_layers*s->n_groups*s->group_bytes/1048576.0, s->lazy ? "lazily pinned " : "pinned ",
            (long long) s->n_ring_cells, (long long) s->n_scratch, s->n_total*(s->row_k + s->row_v)/1048576.0);

    size_t slot = 0;
    while (slot < g_tkvs.size() && g_tkvs[slot] != nullptr) {
        ++slot;
    }
    if (slot == g_tkvs.size()) {
        g_tkvs.push_back(nullptr);
    }
    g_tkvs[slot] = s;
    p->id = (int) slot + 1;
    return s;
}

static void tkv_destroy(void * h) {
    auto * s = (tkv_state *) h;
    if (s == nullptr) {
        return;
    }
    cudaDeviceSynchronize();
    cudaFree(s->mark_dev);
    cudaFree(s->miss_dev);
    cudaFree(s->ovf_dev);
    cudaFree(s->slot_dev);
    cudaFree(s->cnt_dev);
    cudaFree(s->work_dev);
    cudaFree(s->dtag_dev);
    cudaFree(s->duse_dev);
    cudaFreeHost(s->status);
    cudaFree(s->ring_owner_dev);
    if (s->lazy) {
        for (void * q : s->pinned) {
            cudaHostUnregister(q);
        }
        munmap(s->cold, s->cold_size);
    } else {
        cudaFreeHost(s->cold);
    }
    for (auto & t : g_tkvs) {
        if (t == s) {
            t = nullptr;
        }
    }
    delete s;
}

// a ubatch picked more groups than the cache and the spill area hold: its rows left out the groups that found no room.
// Counts and reports it, and says whether there was one
static bool tkv_take_overflow(tkv_state * s) {
    if (s->status[TKV_ST_OVERFLOW] == 0) {
        return false;
    }
    s->status[TKV_ST_OVERFLOW] = 0;
    s->n_overflow++;
    GGML_LOG_WARN("TKV: the spill area (%lld cells) was too small for a ubatch (%llu so far): some picks of its rows "
            "were left out, the next ubatches are smaller; LLAMA_TKV_SCRATCH raises it\n",
            (long long) s->n_scratch, (unsigned long long) s->n_overflow);
    return true;
}

static int tkv_take_peak(void * h, int * n_union) {
    auto * s = (tkv_state *) h;
    // no device wait here (round 14): the peaks are those pre_graph collected after its own wait, so the ubatch before
    // the last one decides; the host then builds the next graph while the device still runs the last one
    int64_t peak = s->peak_groups;
    if (s->drop_peak) {
        // the steps counted, and an overflow of its last ubatch, belong to the prompt before the cache was emptied
        tkv_take_overflow(s);
        peak          = -1;
        s->peak_union = 0;
        s->drop_peak  = false;
    }
    *n_union = (int) (s->peak_union*TKV_KPOOL);
    s->peak_groups = -1;
    s->peak_union  = 0;
    return peak < 0 ? -1 : (int) (peak*TKV_KPOOL);
}

static int64_t tkv_map_write(void * h, int64_t cell) {
    auto * s = (tkv_state *) h;
    GGML_ASSERT(cell >= 0 && cell < s->n_cells);
    const int32_t g  = (int32_t) (cell/TKV_KPOOL);
    const int32_t rs = g % s->n_ring;

    s->g_hi = std::max<int64_t>(s->g_hi, g);
    if (s->ring_owner[rs] != g) {
        s->ring_ops.push_back({ rs, s->ring_owner[rs], g, s->cold_valid[g] != 0 });
        s->ring_owner[rs] = g;
    }
    s->written_now.push_back(rs*TKV_KPOOL + (int32_t) (cell % TKV_KPOOL));
    s->dirty = true;

    return (int64_t) rs*TKV_KPOOL + cell % TKV_KPOOL;
}

// once per ubatch, before its graph: wait for the device, flush ring groups that are about to be overwritten, bring
// back groups that continue (a truncated sequence), publish the ring owners
static void tkv_pre_graph(tkv_state * s);

void ggml_cuda_tkv_pre_graph() {
    for (tkv_state * s : g_tkvs) {
        if (s != nullptr && s->dirty) {
            tkv_pre_graph(s);
        }
    }
}

// drop the cached copies of the groups [lo, hi]. The way also forgets when it was used: a dropped way is then as free
// as one never used, and where the next steps place their groups does not depend on what an earlier prompt left
static __global__ void tkv_untag_kernel(int32_t * tag, uint32_t * use, const int64_t n, const int32_t lo, const int32_t hi) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n && tag[i] >= lo && tag[i] <= hi) {
        tag[i] = -1;
        use[i] = 0;
    }
}

static void tkv_pre_graph(tkv_state * s) {
    s->dirty = false;

    // the previous graph may still run (prefill), it reads the published ring owners and the host store
    CUDA_CHECK(cudaDeviceSynchronize());

    if (s->lazy && !tkv_commit(s, s->g_hi)) {
        GGML_ABORT("TKV: out of host memory for the KV store, lower -c");
    }

    if (tkv_take_overflow(s)) {
        // halve the next ubatches (the peak reads as a full spill area, see tkv_ub_limit)
        s->peak_groups = std::max<int64_t>(s->peak_groups, s->n_scratch/TKV_KPOOL);
    }
    for (int il = 0; il < s->n_layers; ++il) {
        if (s->status[TKV_ST_ROWS] > TKV_R_MAX) {
            s->peak_groups = std::max<int64_t>(s->peak_groups, s->status[TKV_ST_SPILL + il]);
            s->peak_union  = std::max<int64_t>(s->peak_union,  s->status[TKV_ST_UNION + il]);
        }
        s->status[TKV_ST_SPILL  + il] = 0;
        s->status[TKV_ST_UNION  + il] = 0;
    }
    s->status[TKV_ST_ROWS] = 0;
    const size_t gk = TKV_KPOOL*s->row_k;
    const size_t gv = TKV_KPOOL*s->row_v;

    for (const auto & op : s->ring_ops) {
        if (op.g_old >= 0 && s->ring_dirty[op.rslot]) {
            // flush a run of dirty ring groups, the ring is reused in order so the next ones are due soon
            std::vector<int32_t> owners;
            for (int32_t r = op.rslot; r < s->n_ring; ++r) {
                // the owner before this ubatch
                int32_t owner = s->ring_owner[r];
                for (const auto & o2 : s->ring_ops) {
                    if (o2.rslot == r) {
                        owner = o2.g_old;
                        break;
                    }
                }
                if (!s->ring_dirty[r] || owner < 0) {
                    break;
                }
                owners.push_back(owner);
            }
            const int32_t n = (int32_t) owners.size();
            GGML_ASSERT(n > 0);
            // runs of consecutive groups are strided copies straight into the host store
            for (int32_t i0 = 0; i0 < n; ) {
                int32_t i1 = i0 + 1;
                while (i1 < n && owners[i1] == owners[i1 - 1] + 1 && !(s->lazy && owners[i1] % s->chunk_groups == 0)) {
                    ++i1;
                }
                for (int il = 0; il < s->n_layers; ++il) {
                    const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL + op.rslot + i0; // in groups
                    char * dst = s->cold_ptr(il, owners[i0]);
                    CUDA_CHECK(cudaMemcpy2D(dst,      s->group_bytes, s->k_dev + ring0*gk, gk, gk, i1 - i0, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy2D(dst + gk, s->group_bytes, s->v_dev + ring0*gv, gv, gv, i1 - i0, cudaMemcpyDeviceToHost));
                }
                i0 = i1;
            }
            for (int32_t i = 0; i < n; ++i) {
                s->cold_valid[owners[i]] = 1;
                s->ring_dirty[op.rslot + i] = 0;
            }
        }
    }

    // a group that this ubatch writes whole needs nothing from the store. The K and V inputs map each written cell,
    // so collect the distinct cells of each group
    std::vector<uint8_t> written_cells;
    for (const auto & op : s->ring_ops) {
        if (op.load && written_cells.empty()) {
            written_cells.assign(s->n_ring, 0);
            for (const int32_t row : s->written_now) {
                written_cells[row/TKV_KPOOL] |= (uint8_t) (1u << (row % TKV_KPOOL));
            }
            break;
        }
    }
    for (const auto & op : s->ring_ops) {
        if (!op.load) {
            continue;
        }
        // a group that comes back to the ring is rewritten: its cached copies are stale from here on
        s->stale_lo = std::min(s->stale_lo, op.g_new);
        s->stale_hi = std::max(s->stale_hi, op.g_new);
        if (written_cells[op.rslot] == (1u << TKV_KPOOL) - 1) {
            continue;
        }
        for (int il = 0; il < s->n_layers; ++il) {
            const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL + op.rslot;
            const char * src = s->cold_ptr(il, op.g_new);
            CUDA_CHECK(cudaMemcpy(s->k_dev + ring0*gk, src,      gk, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s->v_dev + ring0*gv, src + gk, gv, cudaMemcpyHostToDevice));
        }
    }
    const int64_t n_tags = (int64_t) s->n_layers*(s->n_pcache/TKV_KPOOL);
    if (s->flush_tags) {
        CUDA_CHECK(cudaMemset(s->dtag_dev, 0xff, n_tags*sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(s->duse_dev, 0,    n_tags*sizeof(uint32_t)));
        CUDA_CHECK(cudaDeviceSynchronize());
    } else if (s->stale_hi >= 0) {
        tkv_untag_kernel<<<(n_tags + 255)/256, 256>>>(s->dtag_dev, s->duse_dev, n_tags, s->stale_lo, s->stale_hi);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    s->flush_tags = false;
    s->stale_lo   = INT32_MAX;
    s->stale_hi   = -1;

    if (!s->ring_ops.empty()) {
        CUDA_CHECK(cudaMemcpy(s->ring_owner_dev, s->ring_owner.data(), s->n_ring*sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    for (const int32_t row : s->written_now) {
        s->ring_dirty[row/TKV_KPOOL] = 1;
    }
    s->ring_ops.clear();
    s->written_now.clear();
}

// one block per row: -inf everywhere, the tail cells (ring rows of this layer), then keep the cached groups this row
// picks: they are stamped with the epoch so that no claim evicts them
static __global__ void tkv_fill_kernel(
        half * dst, const int32_t * extra, const int32_t * cnt,
        const int32_t * top_k, const float * score, const int32_t * ring_owner, const int32_t * tag, uint32_t * use,
        const int64_t n_kv, const int64_t sd1, const int64_t n_extra, const int64_t se0, const int64_t se1,
        const int64_t ring_base, const int64_t n_ring_cells, const bool vec,
        const int n_top, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1) {
    const int64_t i1 = blockIdx.x;
    half * dst_row = dst + i1*sd1;

    const half ninf = ggml_cuda_cast<half>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(half);
        half fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    if (n_sets > 0) {
        const uint32_t epoch = (uint32_t) cnt[1];
        for (int i = threadIdx.x; i < n_top; i += blockDim.x) {
            const int32_t p = top_k[i1*sk1 + i*sk0];
            if (p < 0 || p >= n_pick || (score && !(score[p*ss0 + i1*ss1] > -INFINITY))) {
                continue;
            }
            if (ring_owner[p % n_ring] == p) {
                continue;
            }
            const int base = ((p >> set_shift) % n_sets)*TKV_WAYS;
#pragma unroll
            for (int w = 0; w < TKV_WAYS; ++w) {
                if (tag[base + w] == p) {
                    use[base + w] = epoch;
                }
            }
        }
    }

    __syncthreads();

    for (int64_t i = threadIdx.x; i < n_extra; i += blockDim.x) {
        const int32_t c = extra[i*se0 + i1*se1];
        if (c >= 0 && c < n_ring_cells) {
            dst_row[ring_base + c] = ggml_cuda_cast<half>(0.0f);
        }
    }
}

// a group a step brings to the device from the host store
static __device__ __forceinline__ void tkv_queue(const int32_t p, const int64_t c0, int32_t * cnt, int32_t * work) {
    const int j = atomicAdd(&cnt[2], 1);
    work[2*j + 0] = p;
    work[2*j + 1] = (int32_t) c0;
}

// one thread per pick: flags each group that is neither in the ring nor in the cache, once. Where the flagged groups go
// is decided in group order by tkv_place_kernel and tkv_spill_kernel, not by which thread ran first: a step then puts
// the same groups in the same rows on every run, and the attention sums them in the same order
static __global__ void tkv_claim_kernel(
        const int32_t * top_k, const float * score, const int32_t * ring_owner, uint32_t * mark, int32_t * cnt,
        const int32_t * tag, uint32_t * use, uint32_t * miss, uint32_t * ovf,
        const int n_top, const int64_t n_all, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1, const bool count_repull) {
    const int64_t idx = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= n_all) {
        return;
    }
    const int r = (int) (idx / n_top);
    const int i = (int) (idx % n_top);

    const int32_t p = top_k[r*sk1 + i*sk0];
    if (p < 0 || p >= n_pick || (score && !(score[p*ss0 + r*ss1] > -INFINITY))) {
        return;
    }
    if (ring_owner[p % n_ring] == p) {
        return;
    }

    const uint32_t epoch = (uint32_t) cnt[1];
    bool hit = false;
    if (n_sets > 0) {
        const int base = ((p >> set_shift) % n_sets)*TKV_WAYS;
#pragma unroll
        for (int w = 0; w < TKV_WAYS; ++w) {
            if (tag[base + w] == p) {
                hit = true;
                use[base + w] = epoch; // no claim of this step evicts it (the fill kernel stamps it too, when it runs)
            }
        }
    }
    if (atomicExch(&mark[p], epoch) == epoch) {
        return;
    }
    atomicAdd(&cnt[3], 1); // distinct groups outside the ring
    if (hit) {
        return;
    }
    if (count_repull && ovf[p] == epoch - 1) {
        atomicAdd(&cnt[7], 1); // the chunk before, of this layer, spilled it: a pull kept spill slots would save
    }
    atomicMax(&cnt[6], p + 1); // the placement scans the groups below the highest flagged one, not the capacity
    if (n_sets > 0) {
        miss[p] = epoch;
    } else {
        ovf[p] = epoch;
        atomicAdd(&cnt[5], 1);
    }
}

// one warp per cache set: its flagged groups in ascending order each take the least recently used way this step has
// not taken (the lowest way on a tie); a group left without one goes to the spill area. The lanes read 32 members of
// the set at a time, lane 0 places the flagged ones among them in order
static __global__ void tkv_place_kernel(
        const uint32_t * miss, uint32_t * ovf, int32_t * cnt, int32_t * tag, uint32_t * use, int32_t * work,
        const int64_t n_pick, const int n_sets, const int set_shift, const int64_t cache_base) {
    const int set  = (int) (((int64_t) blockIdx.x*blockDim.x + threadIdx.x) / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;
    if (set >= n_sets) {
        return;
    }
    const uint32_t epoch = (uint32_t) cnt[1];
    const int64_t  n_hi  = min(n_pick, (int64_t) cnt[6]); // past the highest flagged group nothing is flagged
    const int base = set*TKV_WAYS;
    const int64_t width = (int64_t) 1 << set_shift;
    // member m of the set: group (set + (m/width)*n_sets)*width + m%width, ascending in m
    for (int64_t m0 = 0; (set + (m0/width)*n_sets)*width < n_hi; m0 += WARP_SIZE) {
        const int64_t m = m0 + lane;
        const int64_t p = (set + (m/width)*(int64_t) n_sets)*width + m % width;
        const bool flagged = p < n_hi && miss[p] == epoch;
        uint32_t bits = __ballot_sync(0xffffffff, flagged);
        if (lane != 0) {
            continue;
        }
        while (bits != 0) {
            const int l = __ffs(bits) - 1;
            bits &= bits - 1;
            const int64_t q = (set + ((m0 + l)/width)*(int64_t) n_sets)*width + (m0 + l) % width;
            int best = -1;
            uint32_t best_use = 0;
#pragma unroll
            for (int w = 0; w < TKV_WAYS; ++w) {
                const uint32_t u = use[base + w];
                if (u != epoch && (best < 0 || u < best_use)) {
                    best     = w;
                    best_use = u;
                }
            }
            if (best < 0) {
                ovf[q] = epoch;
                atomicAdd(&cnt[5], 1);
                continue;
            }
            use[base + best] = epoch;
            tag[base + best] = (int32_t) q;
            tkv_queue((int32_t) q, cache_base + (int64_t) (base + best)*TKV_KPOOL, cnt, work);
        }
    }
}

// one block: the groups bound for the spill area take its slots in ascending group order
#define TKV_SPILL_THREADS 1024
static __global__ void tkv_spill_kernel(
        const uint32_t * ovf, int32_t * cnt, int32_t * slot_of, int32_t * work, int32_t * status,
        const int64_t n_pick, const int64_t spill_base, const int64_t spill_groups) {
    const int n_ovf = cnt[5];
    if (n_ovf == 0) {
        return;
    }
    __shared__ int part[TKV_SPILL_THREADS];
    const uint32_t epoch = (uint32_t) cnt[1];
    const int64_t n_hi = min(n_pick, (int64_t) cnt[6]); // the groups bound for the spill area are below it
    const int64_t per = (n_hi + TKV_SPILL_THREADS - 1)/TKV_SPILL_THREADS;
    const int64_t p0  = min(n_hi, (int64_t) threadIdx.x*per);
    const int64_t p1  = min(n_hi, p0 + per);
    int n = 0;
    for (int64_t p = p0; p < p1; ++p) {
        n += ovf[p] == epoch;
    }
    part[threadIdx.x] = n;
    __syncthreads();
    for (int off = 1; off < TKV_SPILL_THREADS; off <<= 1) {
        const int v = threadIdx.x >= off ? part[threadIdx.x - off] : 0;
        __syncthreads();
        part[threadIdx.x] += v;
        __syncthreads();
    }
    int64_t slot = part[threadIdx.x] - n;
    for (int64_t p = p0; p < p1; ++p) {
        if (ovf[p] != epoch) {
            continue;
        }
        if (slot >= spill_groups) {
            status[TKV_ST_OVERFLOW] = 1;
            slot_of[p] = -1;
        } else {
            slot_of[p] = (int32_t) slot;
            tkv_queue((int32_t) p, spill_base + slot*TKV_KPOOL, cnt, work);
        }
        slot++;
    }
    if (threadIdx.x == 0) {
        cnt[0] = n_ovf;
    }
}

// the blocks share the queued pulls: each copies a group from the mapped host store. 16-byte words, every load of a
// thread issued before its stores: a pull waits on PCIe latency, not bandwidth (rows of 16-byte multiples only)
#define TKV_PULL_V4 3
static __global__ void tkv_pull_kernel_v4(
        const int32_t * cnt, const int32_t * work, const int4 * cold, int4 * k_dst, int4 * v_dst,
        const int64_t group_v4, const int v4_k, const int row_v4_k, const int row_v4_v) {
    const int n = cnt[2];
    for (int j = blockIdx.x; j < n; j += gridDim.x) {
        const int64_t p  = work[2*j + 0];
        const int64_t c0 = work[2*j + 1];
        const int4 * src = cold + p*group_v4;
        int4 * kd = k_dst + c0*row_v4_k;
        int4 * vd = v_dst + c0*row_v4_v;
        int4 r[TKV_PULL_V4];
#pragma unroll
        for (int u = 0; u < TKV_PULL_V4; ++u) {
            const int k = threadIdx.x + u*blockDim.x;
            if (k < group_v4) {
                r[u] = src[k];
            }
        }
#pragma unroll
        for (int u = 0; u < TKV_PULL_V4; ++u) {
            const int k = threadIdx.x + u*blockDim.x;
            if (k < v4_k) {
                kd[k] = r[u];
            } else if (k < group_v4) {
                vd[k - v4_k] = r[u];
            }
        }
    }
}

static __global__ void tkv_pull_kernel(
        const int32_t * cnt, const int32_t * work, const uint32_t * cold, uint32_t * k_dst, uint32_t * v_dst,
        const int64_t group_words, const int words_k, const int words_v, const int row_words_k, const int row_words_v) {
    const int n = cnt[2];
    for (int j = blockIdx.x; j < n; j += gridDim.x) {
        const int64_t p  = work[2*j + 0];
        const int64_t c0 = work[2*j + 1];
        const uint32_t * src = cold + p*group_words;
        uint32_t * kd = k_dst + c0*row_words_k;
        uint32_t * vd = v_dst + c0*row_words_v;
        for (int k = threadIdx.x; k < words_k; k += blockDim.x) {
            kd[k] = src[k];
        }
        for (int k = threadIdx.x; k < words_v; k += blockDim.x) {
            vd[k] = src[words_k + k];
        }
    }
}

// one block per row: unmask the cells of its picks; block 0 closes the step
static __global__ void tkv_mark_kernel(
        const int32_t * top_k, const float * score, const int32_t * ring_owner, const int32_t * slot_of, int32_t * cnt,
        const int32_t * tag,
        int32_t * status, half * dst,
        const int n_top, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t ring_base, const int64_t cache_base, const int64_t spill_base, const int64_t n_kv, const int il,
        const int64_t sd1, const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1, const bool stats) {
    const int r = blockIdx.x;
    half * dst_row = dst + r*sd1;
    if (r == 0 && threadIdx.x == 0) {
        // a layer attended in chunks of rows (TKV_CHUNK) runs once per chunk: keep the largest
        status[TKV_ST_SPILL  + il] = max(status[TKV_ST_SPILL + il], cnt[0]);
        status[TKV_ST_UNION  + il] = max(status[TKV_ST_UNION + il], cnt[3]);
        cnt[3] = 0;
        status[TKV_ST_ROWS]        = max(status[TKV_ST_ROWS], (int32_t) gridDim.x);
        if (stats) {
            *(unsigned long long *) (status + TKV_ST_PULLS) += (unsigned long long) cnt[2];
            *(unsigned long long *) (status + TKV_ST_OPS)   += 1ull;
            *(unsigned long long *) (status + TKV_ST_REPULL) += (unsigned long long) cnt[7];
        }
        cnt[7] = 0;
        cnt[0] = 0;
        cnt[2] = 0;
        cnt[5] = 0;
        cnt[6] = 0;
        cnt[1] = cnt[1] + 1; // the next step's epoch, no block of this kernel reads it
    }
    for (int i = threadIdx.x; i < n_top; i += blockDim.x) {
        const int32_t p = top_k[r*sk1 + i*sk0];
        if (p < 0 || p >= n_pick || (score && !(score[p*ss0 + r*ss1] > -INFINITY))) {
            continue;
        }
        int64_t c0 = -1;
        const int rs = p % n_ring;
        if (ring_owner[rs] == p) {
            c0 = ring_base + (int64_t) rs*TKV_KPOOL;
        } else {
            if (n_sets > 0) {
                const int base = ((p >> set_shift) % n_sets)*TKV_WAYS;
#pragma unroll
                for (int w = 0; w < TKV_WAYS; ++w) {
                    if (tag[base + w] == p) {
                        c0 = cache_base + (int64_t) (base + w)*TKV_KPOOL;
                    }
                }
            }
            if (c0 < 0) {
                const int32_t slot = slot_of[p];
                if (slot < 0) {
                    continue;
                }
                c0 = spill_base + (int64_t) slot*TKV_KPOOL;
            }
        }
        if (c0 + TKV_KPOOL > n_kv) {
            status[TKV_ST_OVERFLOW] = 1;
            continue;
        }
#pragma unroll
        for (int k = 0; k < TKV_KPOOL; ++k) {
            dst_row[c0 + k] = ggml_cuda_cast<half>(0.0f);
        }
    }
}

// the cell a live pick of a row occupies after this step's placement, or -1 (dead, not placed, or past the window)
static __device__ __forceinline__ int64_t tkv_pick_cell(
        const int32_t p, const int32_t * ring_owner, const int32_t * slot_of, const int32_t * tag,
        const int n_ring, const int n_sets, const int set_shift,
        const int64_t ring_base, const int64_t cache_base, const int64_t spill_base, const int64_t n_kv) {
    int64_t c0 = -1;
    const int rs = p % n_ring;
    if (ring_owner[rs] == p) {
        c0 = ring_base + (int64_t) rs*TKV_KPOOL;
    } else {
        if (n_sets > 0) {
            const int base = ((p >> set_shift) % n_sets)*TKV_WAYS;
#pragma unroll
            for (int w = 0; w < TKV_WAYS; ++w) {
                if (tag[base + w] == p) {
                    c0 = cache_base + (int64_t) (base + w)*TKV_KPOOL;
                }
            }
        }
        if (c0 < 0) {
            const int32_t slot = slot_of[p];
            if (slot < 0) {
                return -1;
            }
            c0 = spill_base + (int64_t) slot*TKV_KPOOL;
        }
    }
    return c0 + TKV_KPOOL > n_kv ? -1 : c0; // the mark kernel flags the overflow
}

// G5, an attention over 8-query tiles: one block per query ORs the cells it can see (its placed picks and its tail
// cells, the cells the dense mask would leave finite) into its tile's bitmap, the first pass of the attention's
// mask compaction done from the picks instead of a scan of the dense mask
static __global__ void tkv_tile_bits_kernel(
        const int32_t * top_k, const float * score, const int32_t * ring_owner, const int32_t * slot_of, const int32_t * tag,
        const int32_t * extra, uint32_t * bits, const int n_words,
        const int n_top, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t ring_base, const int64_t n_ring_cells, const int64_t cache_base, const int64_t spill_base, const int64_t n_kv,
        const int64_t n_extra, const int64_t se0, const int64_t se1,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1) {
    const int r = blockIdx.x;
    uint32_t * tile = bits + (int64_t) (r/8)*n_words;
    for (int i = threadIdx.x; i < n_top; i += blockDim.x) {
        const int32_t p = top_k[r*sk1 + i*sk0];
        if (p < 0 || p >= n_pick || (score && !(score[p*ss0 + r*ss1] > -INFINITY))) {
            continue;
        }
        const int64_t c0 = tkv_pick_cell(p, ring_owner, slot_of, tag, n_ring, n_sets, set_shift, ring_base, cache_base, spill_base, n_kv);
        if (c0 >= 0) {
            atomicOr(&tile[c0 >> 5], 0xfu << (c0 & 31)); // a group is 4 aligned cells, in one word
        }
    }
    for (int64_t i = threadIdx.x; i < n_extra; i += blockDim.x) {
        const int32_t c = extra[i*se0 + r*se1];
        if (c >= 0 && c < n_ring_cells) {
            const int64_t cc = ring_base + c;
            atomicOr(&tile[cc >> 5], 1u << (cc & 31));
        }
    }
}

// G5, in place of fill + mark: one block per query writes its mask only in the 4-cell groups its tile lists, 0 at its
// own cells and -inf at the others, one 8-byte store per group. The attention reads the mask only at the listed cells,
// so the rest of the row is never written (the dense fill wrote all of it). Block 0 closes the step as mark does
static __global__ void tkv_tile_mask_kernel(
        const int32_t * top_k, const float * score, const int32_t * ring_owner, const int32_t * slot_of, int32_t * cnt,
        const int32_t * tag, const int32_t * extra, const uint32_t * bits, const int n_words,
        int32_t * status, half * dst, const int n_rows,
        const int n_top, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t ring_base, const int64_t n_ring_cells, const int64_t cache_base, const int64_t spill_base,
        const int64_t n_kv, const int il, const int64_t n_extra, const int64_t se0, const int64_t se1,
        const int64_t sd1, const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1, const bool stats) {
    extern __shared__ uint32_t tkv_own[];
    const int r = blockIdx.x;
    if (r == 0 && threadIdx.x == 0) {
        status[TKV_ST_SPILL  + il] = max(status[TKV_ST_SPILL + il], cnt[0]);
        status[TKV_ST_UNION  + il] = max(status[TKV_ST_UNION + il], cnt[3]);
        cnt[3] = 0;
        status[TKV_ST_ROWS]        = max(status[TKV_ST_ROWS], (int32_t) n_rows);
        if (stats) {
            *(unsigned long long *) (status + TKV_ST_PULLS) += (unsigned long long) cnt[2];
            *(unsigned long long *) (status + TKV_ST_OPS)   += 1ull;
            *(unsigned long long *) (status + TKV_ST_REPULL) += (unsigned long long) cnt[7];
        }
        cnt[7] = 0;
        cnt[0] = 0;
        cnt[2] = 0;
        cnt[5] = 0;
        cnt[6] = 0;
        cnt[1] = cnt[1] + 1; // the next step's epoch, no block of this kernel reads it
    }
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        tkv_own[w] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_top; i += blockDim.x) {
        const int32_t p = top_k[r*sk1 + i*sk0];
        if (p < 0 || p >= n_pick || (score && !(score[p*ss0 + r*ss1] > -INFINITY))) {
            continue;
        }
        const int64_t c0 = tkv_pick_cell(p, ring_owner, slot_of, tag, n_ring, n_sets, set_shift, ring_base, cache_base, spill_base, n_kv);
        if (c0 < 0) {
            if (slot_of[p] >= 0 || ring_owner[p % n_ring] == p) {
                status[TKV_ST_OVERFLOW] = 1; // placed, but past the window (tkv_pick_cell)
            }
            continue;
        }
        atomicOr(&tkv_own[c0 >> 5], 0xfu << (c0 & 31));
    }
    for (int64_t i = threadIdx.x; i < n_extra; i += blockDim.x) {
        const int32_t c = extra[i*se0 + r*se1];
        if (c >= 0 && c < n_ring_cells) {
            const int64_t cc = ring_base + c;
            atomicOr(&tkv_own[cc >> 5], 1u << (cc & 31));
        }
    }
    __syncthreads();

    const uint32_t * tile = bits + (int64_t) (r/8)*n_words;
    half * dst_row = dst + r*sd1;
    const half zero = ggml_cuda_cast<half>(0.0f);
    const half ninf = ggml_cuda_cast<half>(-INFINITY);
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        const uint32_t t = tile[w];
        if (t == 0) {
            continue;
        }
        const uint32_t own = tkv_own[w];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            if ((t >> (4*g)) & 0xfu) {
                half v[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v[k] = (own >> (4*g + k)) & 1u ? zero : ninf;
                }
                *(uint2 *) (dst_row + w*32 + 4*g) = *(const uint2 *) v;
            }
        }
    }
}

// in place of fill + mark + the attention's mask compaction (a step #520's sparse plan hands to its attention node):
// one block per query lists the cells of its picks and its ring cells, ascending and once each, the same list the
// dense mask compaction gives, and writes 0 at those cells of the mask; block 0 closes the step as the mark kernel does
#define TKV_LIST_THREADS 512
static __global__ void tkv_list_kernel(
        const int32_t * top_k, const float * score, const int32_t * ring_owner, const int32_t * slot_of, int32_t * cnt,
        const int32_t * tag, const int32_t * extra,
        int32_t * status, half * dst, int32_t * indices, int32_t * counts, const int n_kv_max, const int n_rows,
        const int n_top, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t ring_base, const int64_t n_ring_cells, const int64_t cache_base, const int64_t spill_base,
        const int64_t n_kv, const int il, const int64_t n_extra, const int64_t se0, const int64_t se1,
        const int64_t sd1, const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1, const bool stats) {
    extern __shared__ uint32_t tkv_bits[];
    __shared__ int thread_offsets[TKV_LIST_THREADS/WARP_SIZE]; // warp totals, then warp starts
    __shared__ int row_count;

    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    const int nw  = (int) ((n_kv + 31)/32);
    half * dst_row = dst + r*sd1;
    if (r == 0 && tid == 0) {
        status[TKV_ST_SPILL  + il] = max(status[TKV_ST_SPILL + il], cnt[0]);
        status[TKV_ST_UNION  + il] = max(status[TKV_ST_UNION + il], cnt[3]);
        cnt[3] = 0;
        status[TKV_ST_ROWS]        = max(status[TKV_ST_ROWS], (int32_t) n_rows);
        if (stats) {
            *(unsigned long long *) (status + TKV_ST_PULLS) += (unsigned long long) cnt[2];
            *(unsigned long long *) (status + TKV_ST_OPS)   += 1ull;
            *(unsigned long long *) (status + TKV_ST_REPULL) += (unsigned long long) cnt[7];
        }
        cnt[7] = 0;
        cnt[0] = 0;
        cnt[2] = 0;
        cnt[5] = 0;
        cnt[6] = 0;
        cnt[1] = cnt[1] + 1;
    }
    for (int w = tid; w < nw; w += blockDim.x) {
        tkv_bits[w] = 0;
    }
    __syncthreads();

    const half zero = ggml_cuda_cast<half>(0.0f);
    for (int i = tid; i < n_top; i += blockDim.x) {
        const int32_t p = top_k[r*sk1 + i*sk0];
        if (p < 0 || p >= n_pick || (score && !(score[p*ss0 + r*ss1] > -INFINITY))) {
            continue;
        }
        int64_t c0 = -1;
        const int rs = p % n_ring;
        if (ring_owner[rs] == p) {
            c0 = ring_base + (int64_t) rs*TKV_KPOOL;
        } else {
            if (n_sets > 0) {
                const int base = ((p >> set_shift) % n_sets)*TKV_WAYS;
#pragma unroll
                for (int w = 0; w < TKV_WAYS; ++w) {
                    if (tag[base + w] == p) {
                        c0 = cache_base + (int64_t) (base + w)*TKV_KPOOL;
                    }
                }
            }
            if (c0 < 0) {
                const int32_t slot = slot_of[p];
                if (slot < 0) {
                    continue;
                }
                c0 = spill_base + (int64_t) slot*TKV_KPOOL;
            }
        }
        if (c0 + TKV_KPOOL > n_kv) {
            status[TKV_ST_OVERFLOW] = 1;
            continue;
        }
        // a group is 4 aligned cells: one word holds all of them
        atomicOr(&tkv_bits[c0 >> 5], 0xfu << (c0 & 31));
#pragma unroll
        for (int k = 0; k < TKV_KPOOL; ++k) {
            dst_row[c0 + k] = zero;
        }
    }
    for (int64_t i = tid; i < n_extra; i += blockDim.x) {
        const int32_t c = extra[i*se0 + r*se1];
        if (c >= 0 && c < n_ring_cells) {
            const int64_t cc = ring_base + c;
            atomicOr(&tkv_bits[cc >> 5], 1u << (cc & 31));
            dst_row[cc] = zero;
        }
    }
    __syncthreads();

    // each thread lists a contiguous run of words, a prefix over the threads keeps the cells ascending
    const int wpt = (nw + blockDim.x - 1)/blockDim.x;
    const int w0  = min(tid*wpt, nw);
    const int w1  = min(w0 + wpt, nw);
    int n = 0;
    for (int w = w0; w < w1; ++w) {
        n += __popc(tkv_bits[w]);
    }
    // exclusive prefix over the threads: inside each warp, then over the warp totals
    const int lane = tid % WARP_SIZE;
    const int wid  = tid / WARP_SIZE;
    int incl = n;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) {
            incl += v;
        }
    }
    if (lane == WARP_SIZE - 1) {
        thread_offsets[wid] = incl;
    }
    __syncthreads();
    if (wid == 0) {
        const int nwarps = blockDim.x / WARP_SIZE;
        int t = lane < nwarps ? thread_offsets[lane] : 0;
        int tin = t;
#pragma unroll
        for (int off = 1; off < WARP_SIZE; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffff, tin, off);
            if (lane >= off) {
                tin += v;
            }
        }
        if (lane < nwarps) {
            thread_offsets[lane] = tin - t; // exclusive start of the warp
        }
        if (lane == WARP_SIZE - 1) {
            row_count = min(tin, n_kv_max);
            counts[r] = row_count;
        }
    }
    __syncthreads();
    const int start = thread_offsets[wid] + incl - n;

    int32_t * list = indices + (int64_t) r*n_kv_max;
    int pos = start;
    for (int w = w0; w < w1 && pos < n_kv_max; ++w) {
        uint32_t b = tkv_bits[w];
        while (b && pos < n_kv_max) {
            const int bit = __ffs(b) - 1;
            list[pos++] = w*32 + bit;
            b &= b - 1;
        }
    }
    __syncthreads();
    for (int i = row_count + tid; i < n_kv_max; i += blockDim.x) {
        list[i] = -1;
    }
}

struct tkv_lists_out {
    int32_t * indices;
    int32_t * counts;
    int       n_queries;
    int       n_kv_max;
};

struct tkv_bits_out {
    uint32_t * bits;
    int        n_queries;
    int        n_words;
};

static bool tkv_mask_hook(cudaStream_t stream, ggml_tensor * dst, const tkv_lists_out * lists, const tkv_bits_out * tiles = nullptr);

static bool tkv_mask_hook(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    return tkv_mask_hook(ctx.stream(), dst, nullptr);
}

bool ggml_cuda_tkv_is_tiered(const ggml_tensor * dst) {
    const int il = ggml_get_op_params_i32(dst, 0) - 1;
    const int id = ggml_get_op_params_i32(dst, 1);
    return il >= 0 && id > 0 && id <= (int) g_tkvs.size() && g_tkvs[id - 1] != nullptr;
}

bool ggml_cuda_tkv_lists(ggml_tensor * dst, int32_t * indices, int32_t * counts, int n_queries, int n_kv_max, cudaStream_t stream) {
    const tkv_lists_out out = { indices, counts, n_queries, n_kv_max };
    return tkv_mask_hook(stream, dst, &out);
}

bool ggml_cuda_tkv_bits(ggml_tensor * dst, uint32_t * bits, int n_queries, int n_words, cudaStream_t stream) {
    // the query's own cells are a bitmap in shared memory: a window past about 384K cells builds the dense mask instead,
    // and the attention scans it
    if ((size_t) n_words*sizeof(uint32_t) > 48*1024 - 1024) {
        tkv_mask_hook(stream, dst, nullptr, nullptr);
        return false;
    }
    const tkv_bits_out out = { bits, n_queries, n_words };
    return tkv_mask_hook(stream, dst, nullptr, &out);
}

static bool tkv_mask_hook(cudaStream_t stream, ggml_tensor * dst, const tkv_lists_out * lists, const tkv_bits_out * tiles) {
    const int il = ggml_get_op_params_i32(dst, 0) - 1;
    const int id = ggml_get_op_params_i32(dst, 1);
    if (il < 0 || id <= 0 || id > (int) g_tkvs.size() || g_tkvs[id - 1] == nullptr) {
        return false;
    }
    tkv_state * s = g_tkvs[id - 1];
    GGML_ASSERT(il < s->n_layers);
    GGML_ASSERT(dst->type == GGML_TYPE_F16);

    const ggml_tensor * top_k = dst->src[1];
    const ggml_tensor * score = dst->src[2];
    const ggml_tensor * extra = dst->src[4];

    const int64_t n_kv = dst->ne[0];
    // a ubatch addresses a prefix of the cache sized to the context: while every group outside the ring has a way of
    // its own (n_sets >= groups/4), nothing spills
    const int64_t n_pc = std::min<int64_t>(s->n_pcache, n_kv - s->cache_base - TKV_SPILL_MIN);
    GGML_ASSERT(n_pc >= s->n_cache && n_pc % (TKV_KPOOL*TKV_WAYS) == 0 && n_kv <= s->n_region);
    GGML_ASSERT(ggml_is_contiguous(top_k));
    GGML_ASSERT(dst->ne[2] == 1 && dst->ne[3] == 1);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);
    const size_t sh = sizeof(half);

    const int words_k = (int) (TKV_KPOOL*s->row_k/4);
    const int words_v = (int) (TKV_KPOOL*s->row_v/4);
    const uint32_t * cold_l = (const uint32_t *) s->cold_ptr(il, 0);

    const bool vec = (n_kv*sizeof(half)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_rows = ggml_nrows(dst);
    const int64_t n_top  = top_k->ne[0];

    const int64_t region = (int64_t) il*s->n_region; // first cell of the layer's region
    // every ubatch addresses a prefix of the region of its layer
    char * k_dst = s->k_dev + region*s->row_k;
    char * v_dst = s->v_dev + region*s->row_v;
    const int64_t ring_base    = 0;
    const int64_t cache_base   = s->cache_base;
    const int64_t spill_base   = cache_base + n_pc;
    const int64_t spill_groups = (n_kv - spill_base)/TKV_KPOOL;
    const int     n_sets       = (int) (n_pc/TKV_KPOOL/TKV_WAYS);
    // while the context fits in the cache, a larger ubatch puts TKV_WAYS neighbouring groups in a set: the set of a group
    // stays the same as the cache prefix grows, and no two groups compete for a way. A full cache spreads them
    const int     set_shift    = n_pc < s->n_pcache ? TKV_WAYS_LOG2 : 0;
    int32_t *  tag = s->dtag_dev + il*(s->n_pcache/TKV_KPOOL);
    uint32_t * use = s->duse_dev + il*(s->n_pcache/TKV_KPOOL);

    const int64_t sk0 = top_k->nb[0]/si, sk1 = top_k->nb[1]/si;
    const int64_t ss0 = score ? score->nb[0]/sf : 0, ss1 = score ? score->nb[1]/sf : 0;
    const float * score_d = score ? (const float *) score->data : nullptr;

    if (!lists && !tiles) tkv_fill_kernel<<<n_rows, CUDA_TOP_K_MASK_BLOCK_SIZE, 0, stream>>>(
            (half *) dst->data, extra ? (const int32_t *) extra->data : nullptr, s->cnt_dev,
            (const int32_t *) top_k->data, score_d, s->ring_owner_dev, tag, use,
            n_kv, dst->nb[1]/sh, extra ? extra->ne[0] : 0, extra ? extra->nb[0]/si : 0, extra ? extra->nb[1]/si : 0,
            ring_base, s->n_ring_cells, vec,
            (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, sk0, sk1, ss0, ss1);
    CUDA_CHECK(cudaGetLastError());

    const int64_t n_all = n_rows*n_top;
    tkv_claim_kernel<<<(n_all + 255)/256, 256, 0, stream>>>(
            (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->mark_dev, s->cnt_dev,
            tag, use, s->miss_dev, s->ovf_dev,
            (int) n_top, n_all, s->n_groups, s->n_ring, n_sets, set_shift, sk0, sk1, ss0, ss1,
            tkv_stats_on() && s->last_il == il);
    s->last_il = il;
    CUDA_CHECK(cudaGetLastError());
    if (n_sets > 0) {
        tkv_place_kernel<<<(n_sets + 7)/8, 8*WARP_SIZE, 0, stream>>>(
                s->miss_dev, s->ovf_dev, s->cnt_dev, tag, use, s->work_dev,
                s->n_groups, n_sets, set_shift, cache_base);
        CUDA_CHECK(cudaGetLastError());
    }
    tkv_spill_kernel<<<1, TKV_SPILL_THREADS, 0, stream>>>(
            s->ovf_dev, s->cnt_dev, s->slot_dev, s->work_dev, s->status,
            s->n_groups, spill_base, spill_groups);
    CUDA_CHECK(cudaGetLastError());

    const int64_t n_pull_blocks = std::min<int64_t>(4096, std::max<int64_t>(256, n_all/2));
    const bool v4 = s->row_k % 16 == 0 && s->row_v % 16 == 0 && (uintptr_t) cold_l % 16 == 0 &&
        (uintptr_t) k_dst % 16 == 0 && (uintptr_t) v_dst % 16 == 0 && s->group_bytes/16 <= (size_t) 128*TKV_PULL_V4;
    if (v4) {
        tkv_pull_kernel_v4<<<n_pull_blocks, 128, 0, stream>>>(
                s->cnt_dev, s->work_dev, (const int4 *) cold_l, (int4 *) k_dst, (int4 *) v_dst,
                (int64_t) (s->group_bytes/16), (int) (TKV_KPOOL*s->row_k/16), (int) (s->row_k/16), (int) (s->row_v/16));
    } else {
        tkv_pull_kernel<<<n_pull_blocks, 128, 0, stream>>>(
                s->cnt_dev, s->work_dev, cold_l, (uint32_t *) k_dst, (uint32_t *) v_dst,
                (int64_t) (s->group_bytes/4), words_k, words_v, (int) (s->row_k/4), (int) (s->row_v/4));
    }
    CUDA_CHECK(cudaGetLastError());

    if (lists) {
        GGML_ASSERT(lists->n_queries <= n_rows);
        const size_t smem = (size_t) ((n_kv + 31)/32)*sizeof(uint32_t);
        tkv_list_kernel<<<lists->n_queries, TKV_LIST_THREADS, smem, stream>>>(
                (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->slot_dev, s->cnt_dev,
                tag, extra ? (const int32_t *) extra->data : nullptr,
                s->status, (half *) dst->data, lists->indices, lists->counts, lists->n_kv_max, (int) n_rows,
                (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, ring_base, s->n_ring_cells, cache_base, spill_base,
                n_kv, il, extra ? extra->ne[0] : 0, extra ? extra->nb[0]/si : 0, extra ? extra->nb[1]/si : 0,
                dst->nb[1]/sh, sk0, sk1, ss0, ss1, tkv_stats_on());
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const int32_t * extra_d = extra ? (const int32_t *) extra->data : nullptr;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const int64_t se0 = extra ? extra->nb[0]/si : 0, se1 = extra ? extra->nb[1]/si : 0;
    if (tiles) {
        GGML_ASSERT(tiles->n_queries <= n_rows && tiles->n_words == (int) ((n_kv + 31)/32));
        const int n_tiles = (tiles->n_queries + 7)/8;
        CUDA_CHECK(cudaMemsetAsync(tiles->bits, 0, (size_t) n_tiles*tiles->n_words*sizeof(uint32_t), stream));
        tkv_tile_bits_kernel<<<tiles->n_queries, 256, 0, stream>>>(
                (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->slot_dev, tag, extra_d, tiles->bits, tiles->n_words,
                (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, ring_base, s->n_ring_cells, cache_base, spill_base, n_kv,
                n_extra, se0, se1, sk0, sk1, ss0, ss1);
        CUDA_CHECK(cudaGetLastError());
        GGML_ASSERT(dst->nb[1] % 8 == 0 && (uintptr_t) dst->data % 8 == 0);
        tkv_tile_mask_kernel<<<tiles->n_queries, 256, tiles->n_words*sizeof(uint32_t), stream>>>(
                (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->slot_dev, s->cnt_dev,
                tag, extra_d, tiles->bits, tiles->n_words, s->status, (half *) dst->data, (int) n_rows,
                (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, ring_base, s->n_ring_cells, cache_base, spill_base,
                n_kv, il, n_extra, se0, se1, dst->nb[1]/sh, sk0, sk1, ss0, ss1, tkv_stats_on());
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    tkv_mark_kernel<<<n_rows, 256, 0, stream>>>(
            (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->slot_dev, s->cnt_dev,
            tag,
            s->status, (half *) dst->data,
            (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, ring_base, cache_base, spill_base, n_kv, il,
            dst->nb[1]/sh, sk0, sk1, ss0, ss1, tkv_stats_on());
    CUDA_CHECK(cudaGetLastError());

    return true;
}

static void tkv_read_rows(void * h, int il, int64_t c0, int64_t n, void * dk, void * dv) {
    auto * s = (tkv_state *) h;
    GGML_ASSERT(il >= 0 && il < s->n_layers && c0 >= 0 && c0 + n <= s->n_cells);
    if (n <= 0) {
        return;
    }
    if (s->dirty) {
        tkv_pre_graph(s); // a seat of the ring is pending
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t gk = TKV_KPOOL*s->row_k;
    const size_t gv = TKV_KPOOL*s->row_v;
    const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL; // in groups
    std::vector<char> ring_k, ring_v; // the layer's ring, copied once if a group lives there
    for (int64_t c = c0; c < c0 + n; ) {
        const int64_t g  = c/TKV_KPOOL;
        const int64_t j0 = c%TKV_KPOOL;
        const int64_t m  = std::min<int64_t>(TKV_KPOOL - j0, c0 + n - c);
        char * ok = (char *) dk + (size_t) (c - c0)*s->row_k;
        char * ov = (char *) dv + (size_t) (c - c0)*s->row_v;
        const int32_t rs = (int32_t) (g % s->n_ring);
        if (s->ring_owner[rs] == g) {
            if (ring_k.empty()) {
                ring_k.resize(s->n_ring*gk);
                ring_v.resize(s->n_ring*gv);
                CUDA_CHECK(cudaMemcpy(ring_k.data(), s->k_dev + ring0*gk, ring_k.size(), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ring_v.data(), s->v_dev + ring0*gv, ring_v.size(), cudaMemcpyDeviceToHost));
            }
            memcpy(ok, ring_k.data() + rs*gk + j0*s->row_k, m*s->row_k);
            memcpy(ov, ring_v.data() + rs*gv + j0*s->row_v, m*s->row_v);
        } else if (s->cold_valid[g]) {
            const char * src = s->cold_ptr(il, g);
            memcpy(ok, src      + j0*s->row_k, m*s->row_k);
            memcpy(ov, src + gk + j0*s->row_v, m*s->row_v);
        } else {
            memset(ok, 0, m*s->row_k);
            memset(ov, 0, m*s->row_v);
        }
        c += m;
    }
}

// cold_valid of the restored groups is set by tkv_seat, once every layer holds them
static bool tkv_write_rows(void * h, int il, int64_t c0, int64_t n, const void * sk, const void * sv) {
    auto * s = (tkv_state *) h;
    GGML_ASSERT(il >= 0 && il < s->n_layers && c0 >= 0 && c0 + n <= s->n_cells);
    if (n <= 0) {
        return true;
    }
    if (s->dirty) {
        tkv_pre_graph(s);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const int64_t gz = (c0 + n - 1)/TKV_KPOOL;
    s->g_hi = std::max<int64_t>(s->g_hi, gz);
    if (s->lazy && !tkv_commit(s, s->g_hi)) {
        return false;
    }
    const size_t gk = TKV_KPOOL*s->row_k;
    const size_t gv = TKV_KPOOL*s->row_v;
    const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL;
    for (int64_t c = c0; c < c0 + n; ) {
        const int64_t g  = c/TKV_KPOOL;
        const int64_t j0 = c%TKV_KPOOL;
        const int64_t m  = std::min<int64_t>(TKV_KPOOL - j0, c0 + n - c);
        const char * ik = (const char *) sk + (size_t) (c - c0)*s->row_k;
        const char * iv = (const char *) sv + (size_t) (c - c0)*s->row_v;
        const int32_t rs = (int32_t) (g % s->n_ring);
        if (s->ring_owner[rs] == g) {
            // the ring holds the group: write there, the flush brings it to the store
            CUDA_CHECK(cudaMemcpy(s->k_dev + (ring0 + rs)*gk + j0*s->row_k, ik, m*s->row_k, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s->v_dev + (ring0 + rs)*gv + j0*s->row_v, iv, m*s->row_v, cudaMemcpyHostToDevice));
            s->ring_dirty[rs] = 1;
        } else {
            char * dst = s->cold_ptr(il, g);
            memcpy(dst      + j0*s->row_k, ik, m*s->row_k);
            memcpy(dst + gk + j0*s->row_v, iv, m*s->row_v);
        }
        c += m;
    }
    // copies of the old rows may sit in the device cache
    s->flush_tags = true;
    return true;
}

// G7: a long prompt leaves its store pinned, and with experts on the CPU idle pinned memory is what their pages are
// evicted for (Alt 1C: 15-20% of -cmoe decode). Once the cells are gone, unpin and free the chunks past the first
// 16,384 groups (64K cells) when that releases more than 1 GiB; a later long prompt pins them again (about 0.65 s
// at 560K)
static void tkv_unpin_idle(tkv_state * s) {
    if (!s->lazy) {
        return;
    }
    const size_t keep_min = tkv_round_up(std::min<size_t>((size_t) s->n_groups, 16384)*s->group_bytes, s->chunk);
    if (s->commit <= keep_min || (s->commit - keep_min)*s->n_layers < ((size_t) 1 << 30)) {
        return;
    }
    // nothing may read the registrations while they go
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t keep = 0;
    size_t n    = 0;
    while (n < s->pinned.size() && s->pinned_from[n] < keep_min) {
        n++;
    }
    keep = n < s->pinned.size() ? s->pinned_from[n] : s->commit;
    for (size_t i = n; i < s->pinned.size(); ++i) {
        cudaHostUnregister(s->pinned[i]);
    }
    for (int il = 0; il < s->n_layers; ++il) {
        madvise(s->cold + (size_t) il*s->cold_stride + keep, s->commit - keep, MADV_DONTNEED);
    }
    GGML_LOG_INFO("%s: tiered KV: unpinned %.1f MiB of host memory\n", __func__, (double) s->n_layers*(s->commit - keep)/1048576.0);
    s->pinned.resize(n);
    s->pinned_from.resize(n);
    s->commit = keep;
}

static void tkv_forget(void * h) {
    auto * s = (tkv_state *) h;
    if (tkv_stats_on()) {
        CUDA_CHECK(cudaDeviceSynchronize());
        auto * pulls = (unsigned long long *) (s->status + TKV_ST_PULLS);
        auto * ops   = (unsigned long long *) (s->status + TKV_ST_OPS);
        auto * rep   = (unsigned long long *) (s->status + TKV_ST_REPULL);
        GGML_LOG_INFO("TKV stats: %llu mask ops, %llu groups pulled from the store (%.2f GB), %llu of them spilled by the "
                "layer's chunk before (%.2f GB)\n", *ops, *pulls, (double) *pulls*s->group_bytes/1e9, *rep,
                (double) *rep*s->group_bytes/1e9);
        *pulls = 0;
        *ops   = 0;
        *rep   = 0;
    }
    // the cells are gone: no group of the store holds anything a later write must load, and no ring group needs its
    // flush (a seat of a restored state sets cold_valid again)
    std::fill(s->cold_valid.begin(), s->cold_valid.end(), 0);
    std::fill(s->ring_dirty.begin(), s->ring_dirty.end(), 0);
    s->flush_tags = true;
    s->dirty      = true; // pre_graph drops them before the next graph
    s->drop_peak  = true;
    s->g_hi       = -1;
    tkv_unpin_idle(s);
}

static void tkv_drop_from(void * h, int64_t c0) {
    auto * s = (tkv_state *) h;
    if (c0 < 0 || c0 >= s->n_cells) {
        return;
    }
    const int64_t g_cut = c0/TKV_KPOOL;                        // a group with kept cells below c0 stays valid
    const int64_t g0    = c0 % TKV_KPOOL == 0 ? g_cut : g_cut + 1;
    const int64_t g_end = std::min<int64_t>(s->n_groups, s->g_hi + 1);
    for (int64_t g = g0; g < g_end; ++g) {
        s->cold_valid[g] = 0;
    }
    for (int32_t rs = 0; rs < s->n_ring; ++rs) {
        if (s->ring_owner[rs] >= g0) {
            s->ring_dirty[rs] = 0;
        }
    }
    // the cached copies of the cut groups (and of the boundary group, whose cells past c0 change) go before the next
    // graph: the ring ops of their rewrites no longer load, so they no longer drop them one by one. A group the ring
    // owns has no cached copy (claim skips ring hits, a group that came back to the ring was untagged then), so a cut
    // inside the ring, a rejected draft, untags nothing
    int64_t g_first = g_end;
    for (int64_t g = g_cut; g < g_end; ++g) {
        if (s->ring_owner[g % s->n_ring] != g) {
            g_first = g;
            break;
        }
    }
    if (g_first < g_end) {
        s->stale_lo = std::min<int32_t>(s->stale_lo, (int32_t) g_first);
        s->stale_hi = std::max<int32_t>(s->stale_hi, (int32_t) (g_end - 1));
        s->dirty    = true;
    }
}

static void tkv_seat(void * h, int64_t c0, int64_t c1) {
    auto * s = (tkv_state *) h;
    if (c1 <= c0) {
        return;
    }
    const int64_t g1 = (c1 - 1)/TKV_KPOOL;
    for (int64_t g = c0/TKV_KPOOL; g <= g1; ++g) {
        s->cold_valid[g] = 1;
    }
    const int64_t g0 = std::max<int64_t>(c0/TKV_KPOOL, g1 - s->n_ring + 1);
    for (int64_t g = g0; g <= g1; ++g) {
        const int32_t rs = (int32_t) (g % s->n_ring);
        if (s->ring_owner[rs] != g) {
            // the next graph (or state call) flushes the old owner and loads the group, as for a write
            s->ring_ops.push_back({ rs, s->ring_owner[rs], (int32_t) g, s->cold_valid[g] != 0 });
            s->ring_owner[rs] = (int32_t) g;
        }
    }
    s->dirty = true;
}

static const ggml_tkv_api g_tkv_api = {
    /* .create      = */ tkv_create,
    /* .destroy     = */ tkv_destroy,
    /* .map_write   = */ tkv_map_write,
    /* .take_peak   = */ tkv_take_peak,
    /* .read_rows   = */ tkv_read_rows,
    /* .write_rows  = */ tkv_write_rows,
    /* .seat        = */ tkv_seat,
    /* .forget      = */ tkv_forget,
    /* .drop_from   = */ tkv_drop_from,
};

const void * ggml_cuda_tkv_get_api() {
    return &g_tkv_api;
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // a planned node runs at its attention node, tiered or not (qsa-topk-sparse.cu)
    if (ggml_cuda_qsa_topk_sparse_skip(dst)) {
        return;
    }
    if (tkv_mask_hook(ctx, dst)) {
        return;
    }
    ggml_cuda_top_k_mask_run(ctx, dst);
}
