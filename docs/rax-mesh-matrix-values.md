# Mesh matrix integration service

Extract the existing score matrix arithmetic into kv-mesh-matrix.cuh and
add V-transpose times normalized weights, sharing the native m16n8k16
fragment contract. First automatic admission is F16 128-wide, four query
heads per group, full 16-row TMA tile, with sufficient shared memory.
Two half components per weight retain more precision than a single
F16 conversion. Nonfinite values, weakly represented weights, masked
or guarded tiles retain the scalar implementation. Value MMA is not
bit-identical to the previous FP32 FMA sequence. Numerical route and
segment archive identity are versioned; old archives are preserved.
Projection archives still compare exact input bytes before reuse.

Per-slot weight publication and integration credits do not stall the
independent supplier. Two extra slot-local barriers and finite checks
have a cost; actual performance and numerical quality must be measured.
The first implementation is deliberately narrow rather than claiming
matrix integration on all CUDA/Vulkan hardware. No tests or builds run.
