# Source quantization variants

The outer GGUF file label (Q4_K_M, IQ4_XS, Q6_K, etc.) is not a
tensor format. One GGUF can contain multiple actual GGML types.
The native roots-quant-tile tool enumerates the linked engine's
non-interleaved row decoders, uses their actual block geometry,
and reads bounded rows by 64-bit offsets. This covers supported
K-quants, I-quants and ordinary float formats without a new
hand-written decoder for each. Unsupported types are reported.
The adapter trusts local GGUF catalog geometry, checks full
tensor extent, alignment, finite decoded values and source stability.
This is not a general untrusted-model parser.

The owner-only worker inventories local R:/models GGUF files
(including individual shards) without loading an entire model.
It samples one dense and one routed-expert tile per available
actual decoder type, where present, selecting an actual expert
index for 3-D expert tensors. File size does not limit tile import.
Full model/shard-set loading remains governed by the llama loader,
the memory admission policy and compatible architecture support.

Each tile is at most 128 x 1024 float values. Its common RAC1
exponent and precision are optimized once against decoded source
values at 1%, 2.5%, 5% NRMSE targets. Split row chunks are made
from the packed representation, not requantized. All three RIX1
execution paths run against exact encoded arithmetic; report
compression relative to source bytes, output error and timing.
A profile which cannot meet the numerical gate is rejected.
If the original GGML representation is smaller/faster or
RAC1 is unsupported, keep it as a native fallback candidate.
No automatic full-model replacement or source-precision recovery
is claimed. Quantizing an already quantized model can only
preserve or further approximate that source, not restore weights
lost to its original quantization.

Qualification uses installed complete local files; IQ variants
not yet downloaded cannot receive a real-data pass. Synthetic
or registry support is not a full-model qualification. No weights
are downloaded/uploaded or overwritten; temporary float tiles
are removed on exit. The existing separate MoE route probe still
requires a complete supported single-file model fitting admission.

## Route-selected Gemma expert qualification

The focused MoE worker defaults to the user-provided Gemma 4 26B A4B
Q4_K_M local GGUF, with workflow input or repository-variable overrides
for other variants. It retains the existing physical RAM admission gate
and captures stock CPU router selections, then replays actual observed
expert requests and sizes. From first/middle/last observed layers it
selects the most frequently requested expert (stable tie-breaking) and
extracts its actual named expert projection slices with the GGML adapter.
Router weights are not modified. A bounded tile-level candidate decision
uses at most 2.5% additional weight NRMSE and requires at least 5% savings
for both packed execution bytes and RIX1 archive bytes including record
overhead. Otherwise the source representation remains the candidate.
This is a storage/precision test, not measured native-vs-RIX speed,
token-level quality, or live model replacement. Byte-budget replay still
uses stock expert sizes and assumed rates; do not apply sampled ratios
to all experts. All temporary traces and decoded tiles remain local.
