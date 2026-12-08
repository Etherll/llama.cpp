#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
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
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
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
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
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
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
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

static void ggml_cuda_op_top_k_mask_base(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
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

// ---------------------------------------------------------------------------------------------------------------------
// TKV (experiment): tiered KV cache, see ggml-tkv.h
//
// Device K/V tensor (shared by all layers): [ ring of layer 0 | ring of layer 1 | ... | scratch ]
//   ring     the most recent cells of a layer, written by SET_ROWS: cell c of group g sits at 4*(g % n_ring) + c % 4
//   scratch  the picked groups that are not in the ring, pulled from the host store right before the attention
// Per attention layer the mask op runs three kernels, with no host involvement and no stream sync:
//   fill     -inf mask rows, the tail cells of the ring, a fresh epoch
//   claim    one block per pick: the first block to claim a group takes a scratch slot and copies the group from the
//            mapped host store (the others of that group, in any row, see the claim and leave)
//   mark     unmask the cells of every pick
// The host only maintains the rings: once per ubatch, before its graph, it flushes ring groups that are about to be
// overwritten into the host store.
// ---------------------------------------------------------------------------------------------------------------------
#include "ggml-tkv.h"

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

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
#define TKV_ST_ROWS     1     // rows of the last step
#define TKV_ST_PULLED   16    // + layer: groups pulled by the last step
#define TKV_ST_SPILL    80    // + layer: spill slots the last step used
#define TKV_ST_UNION    144   // + layer: distinct groups outside the ring the last step picked
#define TKV_ST_DMISS    2     // picked groups of the current mask op that are only in the file
#define TKV_WAYS        4     // ways of a cache set
#define TKV_SPILL_MIN   8192  // spill cells of a larger ubatch while the context fits in the cache
#define TKV_ST_WORDS    256

struct tkv_ring_op {
    int32_t rslot;
    int32_t g_old;
    int32_t g_new;
    bool    load;
};

// a few threads for the reads of the file tier
struct tkv_workers {
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::function<void(int)> fn;
    std::atomic<int> next{0};
    int n = 0, active = 0;
    uint64_t gen = 0;
    bool stop = false;

    void start(int n_threads) {
        for (int t = 0; t < n_threads; ++t) {
            th.emplace_back([this] {
                uint64_t seen = 0;
                std::unique_lock<std::mutex> lock(m);
                for (;;) {
                    cv.wait(lock, [&] { return stop || gen != seen; });
                    if (stop) {
                        return;
                    }
                    seen = gen;
                    lock.unlock();
                    for (int i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
                        fn(i);
                    }
                    lock.lock();
                    if (--active == 0) {
                        cv_done.notify_one();
                    }
                }
            });
        }
    }
    void run(int n_items, const std::function<void(int)> & f) {
        if (n_items <= 2 || th.empty()) {
            for (int i = 0; i < n_items; ++i) {
                f(i);
            }
            return;
        }
        std::unique_lock<std::mutex> lock(m);
        fn     = f;
        n      = n_items;
        next   = 0;
        active = (int) th.size();
        ++gen;
        cv.notify_all();
        cv_done.wait(lock, [&] { return active == 0; });
    }
    ~tkv_workers() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }
};

struct tkv_state {
    // file tier: host memory holds n_pool groups of a layer, every flushed group is also in the file
    bool      disk = false, direct = false;
    int       fd_w = -1, fd_r = -1;
    int64_t   n_pool = 0;            // groups of one layer in host memory
    int32_t * ram_slot = nullptr;    // mapped, [layer][group] slot in host memory or -1
    uint8_t * ram_ref  = nullptr;    // mapped, [layer][slot] used since the clock hand passed
    int32_t * dmiss    = nullptr;    // mapped, groups of a mask op that are only in the file: group, device cell
    int32_t * work2    = nullptr;    // mapped, pulls of such groups from the stage
    int32_t * cnt2     = nullptr;    // mapped, [2] their count
    char *    stage    = nullptr;    // mapped
    int64_t   stage_groups = 0;
    std::vector<int32_t> ram_owner;  // [layer][slot] group or -1
    std::vector<int32_t> ram_hand;
    int64_t   n_disk_only = 0;       // groups (of any layer) that are only in the file
    uint64_t  n_disk_reads = 0, n_disk_steps = 0;
    int64_t   t_disk_us = 0;
    tkv_workers workers;

    int     n_layers = 0;
    size_t  row_k = 0, row_v = 0, group_bytes = 0;
    int64_t n_cells = 0, n_groups = 0, n_ring_cells = 0, n_cache = 0, n_pcache = 0, n_scratch = 0, pcache_base = 0, cache_base = 0, spill_base = 0, n_total = 0, n_dec = 0, n_region = 0;
    int32_t *  dtag_dev = nullptr; // [layer][slot] group of a decode cache slot
    uint32_t * duse_dev = nullptr; // [layer][slot] epoch of its last use
    int32_t *  ptag_dev = nullptr; // the same for the prefill cache
    uint32_t * puse_dev = nullptr;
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
    std::vector<int32_t> written_now;
    bool dirty = false;

    char * cold      = nullptr; // pinned, mapped: [layer][group] -> K rows | V rows
    size_t cold_size = 0;
    size_t cold_stride = 0;     // bytes per layer
    // without the file tier the store is reserved for the whole context and pinned in chunks as the cells fill up:
    // pinned memory cannot be reclaimed, and idle pinned memory is what weights on the CPU would page through
    bool    lazy     = false;
    size_t  commit   = 0;       // bytes per layer pinned so far
    size_t  chunk    = 0;       // unit of pinning, a multiple of a group: copies of a run of groups stop at its end
    int64_t chunk_groups = 0;
    int64_t g_hi     = -1;      // highest group written
    std::vector<void *> pinned;

    int32_t *  status    = nullptr; // mapped
    uint32_t * mark_dev  = nullptr; // [n_groups] epoch of the last claim
    int32_t *  slot_dev  = nullptr; // [n_groups] scratch slot of the claim
    int32_t *  cnt_dev   = nullptr; // [0] slots taken, [1] epoch

    // stats
    int64_t peak_groups = -1; // of prefill ubatches
    int64_t peak_union  = 0;
    uint64_t n_steps = 0, n_pulled = 0, n_picked = 0, n_flush_groups = 0, n_loads = 0, n_overflow = 0;
    int64_t  t_flush_us = 0, t_pre_us = 0;
    uint64_t stat_every = 0;

    // a slot of host memory; without the file tier the slot of a group is the group
    char * cold_ptr(int il, int64_t slot) const { return cold + (size_t) il*cold_stride + (size_t) slot*group_bytes; }
};

// the caches by id - 1, a context of a draft model has its own
static std::vector<tkv_state *> g_tkvs;

// lazy store: pin the groups up to g, and one chunk beyond, as the picks of an indexer may run past the written cells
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
    const size_t cap  = tkv_round_up((size_t) s->n_pool*s->group_bytes, 4096);
    const size_t want = std::min(cap, tkv_round_up((size_t) (g + 1 + 4096)*s->group_bytes, s->chunk));
    if (want > s->commit) {
        std::vector<void *> regs = tkv_pin(s, s->commit, want);
        if (regs.empty()) {
            return false;
        }
        s->pinned.insert(s->pinned.end(), regs.begin(), regs.end());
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
    // a layer's region: ring, spill slots of a decode step, cache, spill area of larger ubatches. The sets of the cache
    // are laid out in order and a decode step uses the first ones: a group's set there is its set in the whole cache
    // whenever that one lies in the prefix, so both kinds of ubatch share the entries of the prefix
    s->n_pcache     = p->n_pcache;
    s->cache_base   = p->n_ring + TKV_R_MAX*TKV_TOP_MAX*TKV_KPOOL;
    s->n_dec        = s->cache_base + p->n_cache;
    s->spill_base   = s->cache_base + p->n_pcache;
    s->n_region     = s->spill_base + p->n_scratch;
    GGML_ASSERT(s->n_dec % 256 == 0 && s->n_region % 256 == 0);
    p->n_fixed = s->spill_base;
    p->n_cache_base = s->cache_base;
    p->n_spill_min  = TKV_SPILL_MIN;
    s->n_total      = (int64_t) p->n_layers*s->n_region;
    GGML_ASSERT(s->n_total == p->n_total);
    p->n_region = s->n_region;
    GGML_ASSERT(s->row_k % 4 == 0 && s->row_v % 4 == 0);
    s->k_dev = (char *) p->k_dev;
    s->v_dev = (char *) p->v_dev;
    p->n_dec = s->n_dec;

    s->ring_owner.assign(s->n_ring, -1);
    s->ring_dirty.assign(s->n_ring, 0);
    s->cold_valid.assign(s->n_groups, 0);

    s->n_pool = p->n_ram > 0 && p->n_ram < s->n_groups ? std::max<int64_t>(p->n_ram, 4*s->n_ring) : s->n_groups;
    s->disk   = s->n_pool < s->n_groups;
    const char * env_lazy = getenv("LLAMA_TKV_LAZY");
    s->lazy = !s->disk && !(env_lazy && atoi(env_lazy) == 0);
    if (s->lazy) {
        // a chunk holds whole groups and whole pages, then a group never spans two registrations
        const auto lcm = [](size_t a, size_t b) { size_t x = a, y = b; while (y) { const size_t t = x % y; x = y; y = t; } return a/x*b; };
        s->chunk  = lcm(s->group_bytes, 4096);
        s->chunk *= std::max<size_t>(1, (32u << 20)/s->chunk);
        s->chunk_groups  = (int64_t) (s->chunk/s->group_bytes);
        s->cold_stride   = tkv_round_up((size_t) s->n_pool*s->group_bytes, s->chunk);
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
        s->cold_stride = (size_t) s->n_pool*s->group_bytes;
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

    if (s->disk) {
        const char * dir = p->file_dir ? p->file_dir : ".";
        s->fd_w = open(dir, O_TMPFILE | O_RDWR, 0600);
        if (s->fd_w < 0 || ftruncate(s->fd_w, (off_t) GGML_PAD((size_t) s->n_layers*s->n_groups*s->group_bytes, 4096)) != 0) {
            GGML_LOG_ERROR("%s: cannot create the KV file in '%s'\n", __func__, dir);
            cudaFreeHost(s->cold);
            delete s;
            return nullptr;
        }
        // reads bypass the page cache, it would only be a second copy of what host memory was sized to hold
        char path[64];
        snprintf(path, sizeof(path), "/proc/self/fd/%d", s->fd_w);
        s->fd_r   = open(path, O_RDONLY | O_DIRECT);
        s->direct = s->fd_r >= 0;
        GGML_ASSERT(s->group_bytes + 2*4096 <= 16384);

        s->stage_groups = 16384;
        GGML_ASSERT(s->n_ring <= s->stage_groups);
        const size_t n_tab = (size_t) s->n_layers*s->n_groups;
        CUDA_CHECK(cudaHostAlloc((void **) &s->ram_slot, n_tab*sizeof(int32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **) &s->ram_ref, (size_t) s->n_layers*s->n_pool, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **) &s->dmiss, 2*(s->n_region/TKV_KPOOL + 1)*sizeof(int32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **) &s->work2, 2*s->stage_groups*sizeof(int32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **) &s->cnt2, 16*sizeof(int32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **) &s->stage, s->stage_groups*s->group_bytes, cudaHostAllocMapped));
        for (size_t i = 0; i < n_tab; ++i) {
            s->ram_slot[i] = -1;
        }
        memset(s->ram_ref, 0, (size_t) s->n_layers*s->n_pool);
        memset(s->cnt2, 0, 16*sizeof(int32_t));
        s->ram_owner.assign((size_t) s->n_layers*s->n_pool, -1);
        s->ram_hand.assign(s->n_layers, 0);
        s->workers.start(16);
        GGML_LOG_INFO("%s: tiered KV: file tier in '%s' (%.1f MiB, direct reads %d), host memory holds %lld of %lld groups per layer\n", __func__,
                dir, (double) s->n_layers*s->n_groups*s->group_bytes/1048576.0, s->direct, (long long) s->n_pool, (long long) s->n_groups);
    }

    CUDA_CHECK(cudaHostAlloc((void **) &s->status, TKV_ST_WORDS*sizeof(int32_t), cudaHostAllocMapped));
    memset(s->status, 0, TKV_ST_WORDS*sizeof(int32_t));
    // the kernels read the ring owners per pick, so they sit in device memory
    CUDA_CHECK(cudaMalloc((void **) &s->ring_owner_dev, s->n_ring*sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(s->ring_owner_dev, 0xff, s->n_ring*sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc((void **) &s->mark_dev, s->n_groups*sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(s->mark_dev, 0, s->n_groups*sizeof(uint32_t)));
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
        const size_t np = 1;
        CUDA_CHECK(cudaMalloc((void **) &s->dtag_dev, nd*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &s->duse_dev, nd*sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc((void **) &s->ptag_dev, np*sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc((void **) &s->puse_dev, np*sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(s->dtag_dev, 0xff, nd*sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(s->duse_dev, 0,    nd*sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(s->ptag_dev, 0xff, np*sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(s->puse_dev, 0,    np*sizeof(uint32_t)));
    }

    const char * e = getenv("LLAMA_TKV_STATS");
    s->stat_every = e ? (uint64_t) atoll(e) : 0;

    GGML_LOG_INFO("%s: tiered KV: %d layers, %lld cells in %.1f MiB of %shost memory; device: %lld ring cells per layer + %lld scratch cells "
            "(%.1f MiB), decode window %lld cells\n", __func__, s->n_layers, (long long) s->n_cells, (double) s->n_layers*s->n_pool*s->group_bytes/1048576.0, s->lazy ? "lazily pinned " : "pinned ",
            (long long) s->n_ring_cells, (long long) s->n_scratch, s->n_total*(s->row_k + s->row_v)/1048576.0, (long long) s->n_dec);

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

static void tkv_print_stats(void * h) {
    auto * s = (tkv_state *) h;
    if (s == nullptr || s->n_steps == 0) {
        return;
    }
    fprintf(stderr, "TKV: %llu ubatches, groups pulled from RAM per layer %.1f of %.1f picked outside the ring, host %.1f us/ubatch | ring: flushed %llu groups, loaded %llu, %.1f ms\n",
            (unsigned long long) s->n_steps, (double) s->n_pulled/s->n_steps/s->n_layers, (double) s->n_picked/s->n_steps/s->n_layers, (double) s->t_pre_us/s->n_steps,
            (unsigned long long) s->n_flush_groups, (unsigned long long) s->n_loads, s->t_flush_us/1e3);
    if (s->disk && s->n_disk_steps > 0) {
        fprintf(stderr, "TKV: file tier: %.1f reads per mask op, %.1f us per mask op, %lld groups only in the file\n",
                (double) s->n_disk_reads/s->n_disk_steps, (double) s->t_disk_us/s->n_disk_steps, (long long) s->n_disk_only);
        s->n_disk_reads = s->n_disk_steps = 0;
        s->t_disk_us = 0;
    }
    s->n_steps = s->n_pulled = s->n_picked = 0;
    s->t_pre_us = 0;
}

static void tkv_destroy(void * h) {
    auto * s = (tkv_state *) h;
    if (s == nullptr) {
        return;
    }
    tkv_print_stats(s);
    cudaDeviceSynchronize();
    cudaFree(s->mark_dev);
    cudaFree(s->slot_dev);
    cudaFree(s->cnt_dev);
    cudaFree(s->work_dev);
    cudaFree(s->dtag_dev);
    cudaFree(s->duse_dev);
    cudaFree(s->ptag_dev);
    cudaFree(s->puse_dev);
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
    if (s->disk) {
        cudaFreeHost(s->ram_slot);
        cudaFreeHost(s->ram_ref);
        cudaFreeHost(s->dmiss);
        cudaFreeHost(s->work2);
        cudaFreeHost(s->cnt2);
        cudaFreeHost(s->stage);
        if (s->fd_r >= 0) {
            close(s->fd_r);
        }
        close(s->fd_w);
    }
    for (auto & t : g_tkvs) {
        if (t == s) {
            t = nullptr;
        }
    }
    delete s;
}

static int tkv_take_peak(void * h, int * n_union) {
    auto * s = (tkv_state *) h;
    // the last ubatch reports when the device is done with it
    CUDA_CHECK(cudaDeviceSynchronize());
    int64_t peak = s->peak_groups;
    if (s->status[TKV_ST_ROWS] > TKV_R_MAX) {
        for (int il = 0; il < s->n_layers; ++il) {
            peak = std::max<int64_t>(peak, s->status[TKV_ST_SPILL + il]);
            s->peak_union = std::max<int64_t>(s->peak_union, s->status[TKV_ST_UNION + il]);
            // counted, the same step is not counted again by the next call or by the next graph
            s->status[TKV_ST_SPILL + il] = 0;
            s->status[TKV_ST_UNION + il] = 0;
        }
    }
    s->status[TKV_ST_ROWS] = 0;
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
    s->written_now.push_back(rs);
    s->dirty = true;

    return (int64_t) rs*TKV_KPOOL + cell % TKV_KPOOL;
}

// once per ubatch, before its graph: wait for the device, flush ring groups that are about to be overwritten, bring
// back groups that continue (a truncated sequence), publish the ring owners
static void tkv_pre_graph(tkv_state * s);

// file tier: read one group of a layer
static void tkv_disk_read(const tkv_state * s, int il, int64_t g, char * dst) {
    const int64_t gb  = (int64_t) s->group_bytes;
    const int64_t off = ((int64_t) il*s->n_groups + g)*gb;
    if (s->direct) {
        thread_local char * buf = (char *) aligned_alloc(4096, 16384);
        const int64_t a0  = off & ~4095LL;
        const int64_t len = GGML_PAD(off + gb - a0, 4096);
        const ssize_t r = pread(s->fd_r, buf, len, a0);
        GGML_ASSERT(r >= off - a0 + gb && "TKV: short read of the KV file");
        memcpy(dst, buf + (off - a0), gb);
    } else {
        const ssize_t r = pread(s->fd_w, dst, gb, off);
        GGML_ASSERT(r == gb && "TKV: short read of the KV file");
    }
}

// file tier: a slot of host memory for a group, by the clock; the group it held stays in the file
static int32_t tkv_ram_alloc(tkv_state * s, int il) {
    int32_t * owner = s->ram_owner.data() + (size_t) il*s->n_pool;
    uint8_t * ref   = s->ram_ref + (size_t) il*s->n_pool;
    int32_t & hand  = s->ram_hand[il];
    for (int64_t n = 0; n < 2*s->n_pool + 1; ++n) {
        const int32_t slot = hand;
        hand = (int32_t) ((hand + 1) % s->n_pool);
        if (owner[slot] < 0) {
            return slot;
        }
        if (ref[slot]) {
            ref[slot] = 0;
            continue;
        }
        s->ram_slot[(size_t) il*s->n_groups + owner[slot]] = -1;
        owner[slot] = -1;
        s->n_disk_only++;
        return slot;
    }
    GGML_ABORT("TKV: no host memory slot");
}

// file tier: put a group into host memory; only while the device is idle
static void tkv_ram_put(tkv_state * s, int il, int64_t g, const char * src, bool was_in_file_only) {
    int32_t & rs = s->ram_slot[(size_t) il*s->n_groups + g];
    if (rs < 0) {
        const int32_t slot = tkv_ram_alloc(s, il);
        s->ram_owner[(size_t) il*s->n_pool + slot] = (int32_t) g;
        rs = slot;
        if (was_in_file_only) {
            s->n_disk_only--;
        }
    }
    memcpy(s->cold_ptr(il, rs), src, s->group_bytes);
    s->ram_ref[(size_t) il*s->n_pool + rs] = 1;
}

void ggml_cuda_tkv_pre_graph() {
    for (tkv_state * s : g_tkvs) {
        if (s != nullptr && s->dirty) {
            tkv_pre_graph(s);
        }
    }
}

// drop the cached copies of the groups [lo, hi]
static __global__ void tkv_untag_kernel(int32_t * tag, const int64_t n, const int32_t lo, const int32_t hi) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n && tag[i] >= lo && tag[i] <= hi) {
        tag[i] = -1;
    }
}

static void tkv_pre_graph(tkv_state * s) {
    s->dirty = false;
    const int64_t t0 = ggml_time_us();

    // the previous graph may still run (prefill), it reads the published ring owners and the host store
    CUDA_CHECK(cudaDeviceSynchronize());

    if (s->lazy && !tkv_commit(s, s->g_hi)) {
        GGML_ABORT("TKV: out of host memory for the KV store, lower -c or use the file tier (LLAMA_TKV_RAM_MB)");
    }

    if (s->status[TKV_ST_OVERFLOW] != 0) {
        // a ubatch picked more groups than the cache and the spill area hold: its rows left out the groups that found
        // no room. Halve the next ubatches (the peak reads as a full spill area, see tkv_ub_limit)
        s->status[TKV_ST_OVERFLOW] = 0;
        s->peak_groups = std::max<int64_t>(s->peak_groups, s->n_scratch/TKV_KPOOL);
        if (s->n_overflow++ % 64 == 0) {
            GGML_LOG_WARN("TKV: the spill area (%lld cells) was too small for a ubatch (%llu times): some picks of its rows "
                    "were left out, the next ubatches are smaller; LLAMA_TKV_SCRATCH raises it\n",
                    (long long) s->n_scratch, (unsigned long long) s->n_overflow);
        }
    }
    for (int il = 0; il < s->n_layers; ++il) {
        s->n_pulled += s->status[TKV_ST_PULLED + il];
        s->n_picked += s->status[TKV_ST_UNION  + il];
        if (s->status[TKV_ST_ROWS] > TKV_R_MAX) {
            s->peak_groups = std::max<int64_t>(s->peak_groups, s->status[TKV_ST_SPILL + il]);
            s->peak_union  = std::max<int64_t>(s->peak_union,  s->status[TKV_ST_UNION + il]);
        }
        s->status[TKV_ST_PULLED + il] = 0;
        s->status[TKV_ST_SPILL  + il] = 0;
        s->status[TKV_ST_UNION  + il] = 0;
    }
    s->n_steps++;

    const size_t gk = TKV_KPOOL*s->row_k;
    const size_t gv = TKV_KPOOL*s->row_v;
    const int64_t tf0 = ggml_time_us();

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
                for (int il = 0; il < s->n_layers && s->disk; ++il) {
                    // to the stage, from there to the file (one write per run) and to host memory
                    const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL + op.rslot + i0; // in groups
                    const size_t bytes = (size_t) (i1 - i0)*s->group_bytes;
                    CUDA_CHECK(cudaMemcpy2D(s->stage,      s->group_bytes, s->k_dev + ring0*gk, gk, gk, i1 - i0, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy2D(s->stage + gk, s->group_bytes, s->v_dev + ring0*gv, gv, gv, i1 - i0, cudaMemcpyDeviceToHost));
                    const off_t off = (off_t) (((size_t) il*s->n_groups + owners[i0])*s->group_bytes);
                    for (size_t done = 0; done < bytes; ) {
                        const ssize_t w = pwrite(s->fd_w, s->stage + done, bytes - done, off + (off_t) done);
                        GGML_ASSERT(w > 0 && "TKV: cannot write the KV file");
                        done += (size_t) w;
                    }
                    for (int32_t i = i0; i < i1; ++i) {
                        const bool in_file_only = s->cold_valid[owners[i]] && s->ram_slot[(size_t) il*s->n_groups + owners[i]] < 0;
                        tkv_ram_put(s, il, owners[i], s->stage + (size_t) (i - i0)*s->group_bytes, in_file_only);
                    }
                }
                for (int il = 0; il < s->n_layers && !s->disk; ++il) {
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
            s->n_flush_groups += n;
        }
    }

    // a group that this ubatch writes whole needs nothing from the store
    std::vector<uint8_t> n_written;
    for (const auto & op : s->ring_ops) {
        if (op.load && n_written.empty()) {
            n_written.assign(s->n_ring, 0);
            for (const int32_t rs : s->written_now) {
                n_written[rs]++;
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
        if (n_written[op.rslot] >= TKV_KPOOL) {
            continue;
        }
        for (int il = 0; il < s->n_layers; ++il) {
            const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL + op.rslot;
            const char * src = nullptr;
            if (!s->disk) {
                src = s->cold_ptr(il, op.g_new);
            } else if (s->ram_slot[(size_t) il*s->n_groups + op.g_new] >= 0) {
                src = s->cold_ptr(il, s->ram_slot[(size_t) il*s->n_groups + op.g_new]);
            } else {
                tkv_disk_read(s, il, op.g_new, s->stage);
                src = s->stage;
            }
            CUDA_CHECK(cudaMemcpy(s->k_dev + ring0*gk, src,      gk, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s->v_dev + ring0*gv, src + gk, gv, cudaMemcpyHostToDevice));
        }
        s->n_loads++;
    }
    const int64_t n_tags = (int64_t) s->n_layers*(s->n_pcache/TKV_KPOOL);
    if (s->flush_tags) {
        CUDA_CHECK(cudaMemset(s->dtag_dev, 0xff, n_tags*sizeof(int32_t)));
        CUDA_CHECK(cudaDeviceSynchronize());
    } else if (s->stale_hi >= 0) {
        tkv_untag_kernel<<<(n_tags + 255)/256, 256>>>(s->dtag_dev, n_tags, s->stale_lo, s->stale_hi);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    s->flush_tags = false;
    s->stale_lo   = INT32_MAX;
    s->stale_hi   = -1;

    if (!s->ring_ops.empty()) {
        CUDA_CHECK(cudaMemcpy(s->ring_owner_dev, s->ring_owner.data(), s->n_ring*sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    for (const int32_t rs : s->written_now) {
        s->ring_dirty[rs] = 1;
    }
    s->ring_ops.clear();
    s->written_now.clear();

    const int64_t t1 = ggml_time_us();
    s->t_flush_us += t1 - tf0;
    s->t_pre_us   += t1 - t0;

    if (s->stat_every > 0 && s->n_steps >= s->stat_every) {
        tkv_print_stats(s);
    }
}

void ggml_cuda_tkv_before_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
}

// a mask op of a cache with the file tier may wait for the host in the middle of the graph
bool ggml_cuda_tkv_mask_needs_sync(const ggml_tensor * dst) {
    const int id = ggml_get_op_params_i32(dst, 1);
    return ggml_get_op_params_i32(dst, 0) > 0 && id > 0 && id <= (int) g_tkvs.size() && g_tkvs[id - 1] != nullptr && g_tkvs[id - 1]->disk;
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

// one thread per pick: a group that is neither in the ring nor in the cache is claimed by one thread, which takes the
// least recently used way of its set (or a spill slot when the whole set is in use by this step) and queues the pull
static __global__ void tkv_claim_kernel(
        const int32_t * top_k, const float * score, const int32_t * ring_owner, uint32_t * mark, int32_t * slot_of, int32_t * cnt,
        int32_t * tag, uint32_t * use, int32_t * work,
        const int32_t * ram_slot, uint8_t * ram_ref, int32_t * dmiss,
        int32_t * status,
        const int n_top, const int64_t n_all, const int64_t n_pick, const int n_ring, const int n_sets, const int set_shift,
        const int64_t cache_base, const int64_t spill_base, const int64_t spill_groups,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1) {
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
    long long c0 = -1;
    bool hit = false;
    const int base = n_sets > 0 ? ((p >> set_shift) % n_sets)*TKV_WAYS : 0;
    if (n_sets > 0) {
#pragma unroll
        for (int w = 0; w < TKV_WAYS; ++w) {
            hit = hit || tag[base + w] == p;
        }
    }
    if (atomicExch(&mark[p], epoch) == epoch) {
        return;
    }
    atomicAdd(&cnt[3], 1); // distinct groups outside the ring
    if (hit) {
        return;
    }
    if (n_sets > 0) {
        for (int attempt = 0; attempt < 2*TKV_WAYS && c0 < 0; ++attempt) {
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
                break;
            }
            if (atomicCAS(&use[base + best], best_use, epoch) == best_use) {
                tag[base + best] = p;
                c0 = cache_base + (long long) (base + best)*TKV_KPOOL;
            }
        }
    }
    if (c0 < 0) {
        const int slot = atomicAdd(&cnt[0], 1);
        if (slot >= spill_groups) {
            status[TKV_ST_OVERFLOW] = 1;
            slot_of[p] = -1;
            return;
        }
        slot_of[p] = slot;
        c0 = spill_base + (long long) slot*TKV_KPOOL;
    }
    // where the group is: host memory (the slot of a group is the group without the file tier), or only the file,
    // then the host brings it before the attention
    int32_t src = p;
    if (ram_slot) {
        src = ram_slot[p];
        if (src < 0) {
            const int jd = atomicAdd(&cnt[4], 1);
            dmiss[2*jd + 0] = p;
            dmiss[2*jd + 1] = (int32_t) c0;
            return;
        }
        ram_ref[src] = 1;
    }
    const int j = atomicAdd(&cnt[2], 1);
    work[2*j + 0] = src;
    work[2*j + 1] = (int32_t) c0;
}

// the blocks share the queued pulls: each copies a group from the mapped host store
static __global__ void tkv_pull_kernel(
        const int32_t * cnt, const int32_t * work, const uint32_t * cold, uint32_t * k_dst, uint32_t * v_dst,
        const int64_t group_words, const int words_k, const int words_v, const int row_words_k, const int row_words_v,
        int32_t * status) {
    const int n = cnt[2];
    if (status && blockIdx.x == 0 && threadIdx.x == 0) {
        status[TKV_ST_DMISS] = cnt[4];
    }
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
        const int64_t sd1, const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1) {
    const int r = blockIdx.x;
    half * dst_row = dst + r*sd1;
    if (r == 0 && threadIdx.x == 0) {
        status[TKV_ST_PULLED + il] = cnt[2];
        status[TKV_ST_SPILL  + il] = cnt[0];
        status[TKV_ST_UNION  + il] = cnt[3];
        cnt[3] = 0;
        status[TKV_ST_ROWS]        = gridDim.x;
        cnt[0] = 0;
        cnt[2] = 0;
        cnt[4] = 0;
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

static bool tkv_mask_hook(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int il = ggml_get_op_params_i32(dst, 0) - 1;
    const int id = ggml_get_op_params_i32(dst, 1);
    if (il < 0 || id <= 0 || id > (int) g_tkvs.size() || g_tkvs[id - 1] == nullptr) {
        return false;
    }
    tkv_state * s = g_tkvs[id - 1];
    GGML_ASSERT(il < s->n_layers);
    GGML_ASSERT(dst->type == GGML_TYPE_F16);

    cudaStream_t stream = ctx.stream();

    const ggml_tensor * top_k = dst->src[1];
    const ggml_tensor * score = dst->src[2];
    const ggml_tensor * extra = dst->src[4];

    const int64_t n_kv = dst->ne[0];
    // every ubatch addresses a prefix of the region of its layer
    const bool local = true;
    const bool dec   = n_kv == s->n_dec;
    // a larger ubatch addresses a prefix of the cache sized to the context: while every group outside the ring has
    // a way of its own (n_sets >= groups/4), nothing spills
    const int64_t n_pc = dec ? s->n_cache : std::min<int64_t>(s->n_pcache, n_kv - s->cache_base - TKV_SPILL_MIN);
    GGML_ASSERT(dec || (n_pc >= s->n_cache && n_pc % (TKV_KPOOL*TKV_WAYS) == 0 && n_kv <= s->n_region));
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
    char * k_dst = s->k_dev + (local ? region*s->row_k : 0);
    char * v_dst = s->v_dev + (local ? region*s->row_v : 0);
    const int64_t ring_base    = local ? 0 : region;
    const int64_t cache_base   = s->cache_base;
    const int64_t spill_base   = dec ? s->n_ring_cells : cache_base + n_pc;
    const int64_t spill_groups = dec ? TKV_R_MAX*TKV_TOP_MAX : (n_kv - spill_base)/TKV_KPOOL;
    const int     n_sets       = (int) (n_pc/TKV_KPOOL/TKV_WAYS);
    // while the context fits in the cache, a larger ubatch puts four neighbouring groups in a set: the set of a group
    // stays the same as the cache prefix grows, and no two groups compete for a way. A full cache spreads them
    const int     set_shift    = !dec && n_pc < s->n_pcache ? 2 : 0;
    int32_t *  tag = s->dtag_dev + il*(s->n_pcache/TKV_KPOOL);
    uint32_t * use = s->duse_dev + il*(s->n_pcache/TKV_KPOOL);

    const int64_t sk0 = top_k->nb[0]/si, sk1 = top_k->nb[1]/si;
    const int64_t ss0 = score ? score->nb[0]/sf : 0, ss1 = score ? score->nb[1]/sf : 0;
    const float * score_d = score ? (const float *) score->data : nullptr;

    static const bool kprof = getenv("LLAMA_TKV_KPROF") != nullptr;
    static int64_t kp_t[4] = {0, 0, 0, 0};
    static int kp_n = 0;
    int64_t kp_last = 0;
    if (kprof) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        kp_last = ggml_time_us();
    }
    auto kp_lap = [&](int i) {
        if (kprof) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int64_t now = ggml_time_us();
            kp_t[i] += now - kp_last;
            kp_last = now;
        }
    };

    tkv_fill_kernel<<<n_rows, CUDA_TOP_K_MASK_BLOCK_SIZE, 0, stream>>>(
            (half *) dst->data, extra ? (const int32_t *) extra->data : nullptr, s->cnt_dev,
            (const int32_t *) top_k->data, score_d, s->ring_owner_dev, tag, use,
            n_kv, dst->nb[1]/sh, extra ? extra->ne[0] : 0, extra ? extra->nb[0]/si : 0, extra ? extra->nb[1]/si : 0,
            ring_base, s->n_ring_cells, vec,
            (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, sk0, sk1, ss0, ss1);
    CUDA_CHECK(cudaGetLastError());

    kp_lap(0);
    const int64_t n_all = n_rows*n_top;
    tkv_claim_kernel<<<(n_all + 255)/256, 256, 0, stream>>>(
            (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->mark_dev, s->slot_dev, s->cnt_dev,
            tag, use, s->work_dev,
            s->disk ? s->ram_slot + (size_t) il*s->n_groups : nullptr, s->disk ? s->ram_ref + (size_t) il*s->n_pool : nullptr, s->dmiss,
            s->status,
            (int) n_top, n_all, s->n_groups, s->n_ring, n_sets, set_shift, cache_base, spill_base, spill_groups,
            sk0, sk1, ss0, ss1);
    CUDA_CHECK(cudaGetLastError());

    kp_lap(1);
    const int64_t n_pull_blocks = std::min<int64_t>(4096, std::max<int64_t>(256, n_all/2));
    tkv_pull_kernel<<<n_pull_blocks, 128, 0, stream>>>(
            s->cnt_dev, s->work_dev, cold_l, (uint32_t *) k_dst, (uint32_t *) v_dst,
            (int64_t) (s->group_bytes/4), words_k, words_v, (int) (s->row_k/4), (int) (s->row_v/4),
            s->disk ? s->status : nullptr);
    CUDA_CHECK(cudaGetLastError());

    if (s->disk && s->n_disk_only > 0) {
        // file tier: the groups that are in neither the device cache nor host memory. Wait for the kernels that named
        // them, read them, hand them to the device, and keep them in host memory
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int64_t t0 = ggml_time_us();
        const int n_miss = s->status[TKV_ST_DMISS];
        s->status[TKV_ST_DMISS] = 0;
        for (int n0 = 0; n0 < n_miss; n0 += (int) s->stage_groups) {
            const int m = std::min<int>((int) s->stage_groups, n_miss - n0);
            const int32_t * dm = s->dmiss + 2*n0;
            s->workers.run(m, [&](int j) {
                tkv_disk_read(s, il, dm[2*j], s->stage + (size_t) j*s->group_bytes);
                s->work2[2*j + 0] = j;
                s->work2[2*j + 1] = dm[2*j + 1];
            });
            s->cnt2[2] = m;
            tkv_pull_kernel<<<std::min(4096, std::max(64, m)), 128, 0, stream>>>(
                    s->cnt2, s->work2, (const uint32_t *) s->stage, (uint32_t *) k_dst, (uint32_t *) v_dst,
                    (int64_t) (s->group_bytes/4), words_k, words_v, (int) (s->row_k/4), (int) (s->row_v/4),
                    nullptr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int j = 0; j < m; ++j) {
                tkv_ram_put(s, il, dm[2*j], s->stage + (size_t) j*s->group_bytes, true);
            }
        }
        s->n_disk_reads += n_miss;
        s->n_disk_steps++;
        s->t_disk_us += ggml_time_us() - t0;
    }

    kp_lap(2);
    tkv_mark_kernel<<<n_rows, 256, 0, stream>>>(
            (const int32_t *) top_k->data, score_d, s->ring_owner_dev, s->slot_dev, s->cnt_dev,
            tag,
            s->status, (half *) dst->data,
            (int) n_top, s->n_groups, s->n_ring, n_sets, set_shift, ring_base, cache_base, spill_base, n_kv, il,
            dst->nb[1]/sh, sk0, sk1, ss0, ss1);
    CUDA_CHECK(cudaGetLastError());
    kp_lap(3);
    if (kprof && ++kp_n == 1000) {
        fprintf(stderr, "KPROF: rows %lld n_kv %lld: fill %.1f us, claim %.1f us, pull %.1f us, mark %.1f us\n", (long long) n_rows, (long long) n_kv,
                kp_t[0]/1e3, kp_t[1]/1e3, kp_t[2]/1e3, kp_t[3]/1e3);
        kp_n = 0;
        kp_t[0] = kp_t[1] = kp_t[2] = kp_t[3] = 0;
    }

    return true;
}

// file tier: the groups [g0, g0 + n) of a layer, in one read. The file holds the latest copy of every group that
// left the ring (a flush writes the file and host memory)
static void tkv_disk_read_run(const tkv_state * s, int il, int64_t g0, int64_t n, char * dst) {
    const int64_t off = ((int64_t) il*s->n_groups + g0)*(int64_t) s->group_bytes;
    const int64_t len = n*(int64_t) s->group_bytes;
    const int     fd  = s->direct ? s->fd_r : s->fd_w;
    const int64_t a0  = s->direct ? off & ~4095LL : off;
    const int64_t al  = s->direct ? GGML_PAD(off + len - a0, 4096) : len;
    char * buf = s->direct ? (char *) aligned_alloc(4096, al) : dst;
    for (int64_t done = 0; done < al; ) {
        const ssize_t r = pread(fd, buf + done, al - done, a0 + done);
        GGML_ASSERT(r > 0 && "TKV: short read of the KV file");
        done += r;
    }
    if (s->direct) {
        memcpy(dst, buf + (off - a0), len);
        free(buf);
    }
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
    const int64_t ga = c0/TKV_KPOOL;
    const int64_t gz = (c0 + n - 1)/TKV_KPOOL;
    std::vector<char> ring_k, ring_v; // the layer's ring, copied once if a group lives there
    std::vector<char> filebuf;        // file tier: the groups of the range
    if (s->disk) {
        filebuf.resize((gz - ga + 1)*s->group_bytes);
        tkv_disk_read_run(s, il, ga, gz - ga + 1, filebuf.data());
    }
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
            const char * src = s->disk ? filebuf.data() + (g - ga)*s->group_bytes : s->cold_ptr(il, g);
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
    const int64_t ga = c0/TKV_KPOOL;
    const int64_t gz = (c0 + n - 1)/TKV_KPOOL;
    s->g_hi = std::max<int64_t>(s->g_hi, gz);
    if (s->lazy && !tkv_commit(s, s->g_hi)) {
        return false;
    }
    const size_t gk = TKV_KPOOL*s->row_k;
    const size_t gv = TKV_KPOOL*s->row_v;
    const size_t ring0 = (size_t) il*s->n_region/TKV_KPOOL;
    std::vector<char> filebuf; // file tier: the groups of the range, patched and written back in one go
    if (s->disk) {
        filebuf.resize((gz - ga + 1)*s->group_bytes);
        tkv_disk_read_run(s, il, ga, gz - ga + 1, filebuf.data());
    }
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
            char * dst = s->disk ? filebuf.data() + (g - ga)*s->group_bytes : s->cold_ptr(il, g);
            memcpy(dst      + j0*s->row_k, ik, m*s->row_k);
            memcpy(dst + gk + j0*s->row_v, iv, m*s->row_v);
        }
        c += m;
    }
    if (s->disk) {
        const off_t off = (off_t) (((size_t) il*s->n_groups + ga)*s->group_bytes);
        for (size_t done = 0; done < filebuf.size(); ) {
            const ssize_t w = pwrite(s->fd_w, filebuf.data() + done, filebuf.size() - done, off + (off_t) done);
            GGML_ASSERT(w > 0 && "TKV: cannot write the KV file");
            done += (size_t) w;
        }
        // host memory keeps its copies current; a group new to the store is only in the file
        for (int64_t g = ga; g <= gz; ++g) {
            if (s->ring_owner[g % s->n_ring] == g) {
                continue;
            }
            const int32_t slot = s->ram_slot[(size_t) il*s->n_groups + g];
            if (slot >= 0) {
                memcpy(s->cold_ptr(il, slot), filebuf.data() + (g - ga)*s->group_bytes, s->group_bytes);
            } else if (!s->cold_valid[g]) {
                s->n_disk_only++;
            }
        }
    }
    // copies of the old rows may sit in the device cache
    s->flush_tags = true;
    return true;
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
    /* .print_stats = */ tkv_print_stats,
    /* .take_peak   = */ tkv_take_peak,
    /* .read_rows   = */ tkv_read_rows,
    /* .write_rows  = */ tkv_write_rows,
    /* .seat        = */ tkv_seat,
};

const void * ggml_cuda_tkv_get_api() {
    return &g_tkv_api;
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (tkv_mask_hook(ctx, dst)) {
        return;
    }
    ggml_cuda_op_top_k_mask_base(ctx, dst);
}
