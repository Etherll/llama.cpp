#include "common.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// TKV (experiment), see ggml-tkv.h
const void * ggml_cuda_tkv_get_api();
void ggml_cuda_tkv_before_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_tkv_pre_graph();
bool ggml_cuda_tkv_mask_needs_sync(const ggml_tensor * dst);
