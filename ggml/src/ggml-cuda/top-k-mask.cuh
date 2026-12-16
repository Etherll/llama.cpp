#include "common-context.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// TKV (experiment), see ggml-tkv.h
const void * ggml_cuda_tkv_get_api();
void ggml_cuda_tkv_pre_graph();
// a TOP_K_MASK node of a tiered cache
bool ggml_cuda_tkv_is_tiered(const ggml_tensor * dst);
// a planned tiered node at its attention node: places and pulls its groups, then writes the attention's index lists
// (n_kv_max per query) in place of the dense mask
bool ggml_cuda_tkv_lists(ggml_tensor * dst, int32_t * indices, int32_t * counts, int n_queries, int n_kv_max, cudaStream_t stream);
// in place of the dense mask for an attention over 8-query tiles: bits[g*n_words + w] gets the cells tile g lists, and
// the mask is written only at those cells (0 at a query's own cells, -inf at the tile's others)
bool ggml_cuda_tkv_bits(ggml_tensor * dst, uint32_t * bits, int n_queries, int n_words, cudaStream_t stream);
