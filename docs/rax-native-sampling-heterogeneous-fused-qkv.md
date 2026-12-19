# GPU sampling, archive compaction, heterogeneous expert paging and QKV producers

- GPU/backend top-k is used on ordinary sampled requests when the
  pinned llama graph accepts the sampler; temperature, top-p and RNG
  remain request-local. Full logits remain for greedy, top-k disabled,
  observation and knowledge. The upstream backend can fall back to
  full sampled logits. Disable graph selection with
  ROOTS_RAX_BACKEND_TOP_K=0. Backend top-k tie boundaries may differ
  from the CPU selector, so seeded reproducibility is scoped to the
  same arithmetic and selection backend.
- Set ROOTS_RAX_COMPACT_ARCHIVE_MIB=1024 on a normal launch to migrate
  a larger pinned operation owner. A checksum-verified, heat-prioritized
  rehash creates a smaller sibling and then updates the owner. Old
  files are never removed automatically. Reuse the new owner on later
  launches; unset the migration control once completed. An existing
  destination is not overwritten.
- ROOTS_RAX_HETEROGENEOUS_PAGING=1 opts into mixed Q4_K/Q5_K/Q6_K/
  Q8_0/Q5_0 gate/up/down projection paging in the elastic worker route.
  Keep expert/active route counts uniform and at most 256 tensors.
  Physical slots use max expert size; exact DMA uses each expert size.
  Padded records have per-tensor logical key/output extents and zero
  tails. Compact RCP and hierarchical partial memo stay on uniform
  catalogs. Mixed source identity uses a new catalog; old archives
  remain intact. This is not fully variable-sized allocation or
  arbitrary expert counts, and the old standalone archive diagnostic
  requires the uniform route.
- ROOTS_RAX_FUSED_QKV=1 enables a real two/three-producer CUDA kernel
  for adjacent same-layer Q/K/V matrices on the qualified fixed
  resident route. Prepare input once, launch a flattened row grid,
  write each original output. No math or ownership change to norm,
  RoPE, KV publication, or downstream mesh. Unsupported types, mixed
  layouts, aliased buffers, active operation memo, nonadjacent producers
  and unqualified matrices retain the original graph path.
  This is producer fusion, not yet a single fused projection-to-
  attention kernel. Paged models do not automatically have qualified
  fixed QKV producer records. Full end-to-end fusion and Vulkan
  equivalents remain separate work.

No tests, builds or GPU measurements were run.
