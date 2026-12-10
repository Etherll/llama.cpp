#pragma once
// TKV (experiment): tiered KV cache for sparse (top-k) attention.
//
// The K/V cache of every layer lives in pinned host memory that is mapped into the device address space. The device
// holds one K and one V tensor shared by all layers, a fixed region per layer: a ring of the most recent cells, a
// set-associative cache of groups (4 cells) and a spill area. Before each attention the mask op pulls the picked groups
// that are in neither the ring nor the cache from the host store, deduplicated across the rows of the ubatch. Once per
// ubatch, before its graph, the host waits for the device and flushes the ring groups that are about to be overwritten.
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tkv_params {
    int      n_layers;
    size_t   row_k;       // bytes of one K cell row
    size_t   row_v;       // bytes of one V cell row
    int64_t  n_cells;     // logical cells
    int64_t  n_ring;      // device cells of one layer's ring, multiple of 4
    int64_t  n_cache;     // device cells of the smallest cache prefix a ubatch addresses, multiple of 16
    int64_t  n_pcache;    // device cells of one layer's whole cache, a multiple of n_cache
    int64_t  n_scratch;   // device cells of one layer's spill area for larger ubatches
    int64_t  n_total;     // device cells of the shared tensor, checked against the layout
    void *   k_dev;       // device base of the shared K tensor
    void *   v_dev;
    int64_t  n_fixed;     // out: cells of a layer's region before the spill area
    int      id;          // out: id of this cache, 1.., for op_params[1] of the mask nodes ([0] is the layer + 1)
    int64_t  n_region;    // out: cells of a layer's region, larger ubatches address a prefix of it
    // out: a larger ubatch addresses [ring | cache prefix | spill] with n_kv cells: the cache prefix
    // is min(n_pcache, n_kv - n_cache_base - n_spill_min), the spill area the cells after it
    int64_t  n_cache_base;
    int64_t  n_spill_min;
};

struct ggml_tkv_api {
    void *  (*create)(struct ggml_tkv_params * params);
    void    (*destroy)(void * h);
    // ring row (relative to the layer's ring) of a logical cell that is about to be written
    int64_t (*map_write)(void * h, int64_t cell);
    // most spill cells a prefill ubatch used since the last call, -1 without data
    // n_union: the most cells of distinct groups outside the ring that such a ubatch picked
    int     (*take_peak)(void * h, int * n_union);
    // state save/restore: the K and V rows of the cells [cell0, cell0 + n) of a layer, wherever they live; the device
    // must be idle. write_rows returns false when host memory for the store runs out
    void    (*read_rows)(void * h, int il, int64_t cell0, int64_t n, void * k, void * v);
    bool    (*write_rows)(void * h, int il, int64_t cell0, int64_t n, const void * k, const void * v);
    // after a restore: the ring takes the newest groups of the cells [cell0, cell1), as the attention reads it as the
    // most recent cells
    void    (*seat)(void * h, int64_t cell0, int64_t cell1);
    // cells were removed: drop the device cache's copies and its use history, so the next prompt places its groups as
    // on a fresh cache and gives the same results
    void    (*forget)(void * h);
    // the cells from cell0 on were removed and the cells before it kept (a truncated sequence): the store holds nothing
    // a later write of those cells must load, and the device cache's copies of their groups are dropped
    void    (*drop_from)(void * h, int64_t cell0);
};

#ifdef __cplusplus
}
#endif
