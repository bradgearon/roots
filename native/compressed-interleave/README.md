# RIX1 interleaved compressed row execution

A local qualification prototype combining RCP1 lossless storage/transfer
wrapping and RAC1 executable weight chunks. Each independent row tile
stores a first-row index, shape, binary exponent and error provenance,
a structure-of-arrays descriptor directory and packed lane words.
RCP1 wrapping is selected only when the entire encoded word stream
is smaller; otherwise retain raw RAC1 words. No additional quantization.

RIX1 is a bounded sequential record (magic, little-endian header, payload,
FNV-1a checksum). A reader checks size, sequence, shape, budget, checksum
and decoded RAC1 structural/numeric safety before device admission.
The per-record packed allocation limit is caller-supplied. Verification
temporarily expands the outer wrapper in RAM, but never reconstructs
dense weights. The test retains the verified compressed records in RAM.
RIX1 is not a replacement for RAX1 or RFF1 or a general model archive.

## Actual interleaved execution

* Host unwrap: prepare inner RAC1 in bounded pinned RAM, DMA to GPU,
  assemble descriptors and execute existing DP4A matrix kernel.
* Device unwrap: DMA the compact RCP1 stream, run lossless RCP1 unpack
  on the GPU into an inner RAC1 slot, then execute DP4A.
* Hybrid: assign every fourth row chunk to the existing packed CPU
  backend, transfer only its int64 output rows, and execute remaining
  chunks on GPU. This is a fixed experimental policy, not optimized MoE
  expert routing.

Reuse one or two pinned/device slots and independent nonblocking copy
and compute streams. Upload completion events gate computation; slot
reuse waits on its last consumer. CPU and GPU write disjoint output
ranges, so they need no floating-point reduction. All buffers remain
owned through retirement; failure drains streams before reuse. Upload
the packed activation once; the final result audit is outside timings.
No full dense weight allocation. GPU reservation counters include
both outer/inner buffers, descriptors, activation and output; allocator
overhead and driver resources excluded. Pinned reservation includes
weight and CPU-output staging. File read and initial validation are
outside repeated execution timing. Actual overlap is possible, but
wall-time comparison is not proof of independent physical copy engines.

## Mesh integration boundary

The independent bounded records and istream reader can be fed by a local
file or an authorized mesh-range stream. A future Axon/RootsMap provider
should bind model identity and record index/offset/length to a signed or
authenticated manifest, validate replay/generation and byte budgets,
and expose the exact same reader. FNV only detects accidental corruption;
it does not authenticate a peer or prove encoder accuracy. Authenticate
before admission; never accept arbitrary remote DMA addresses. Receive
into registered pinned buffers, or use qualified RDMA/device ingress
only when its provider supports the exact memory mapping. Existing
address-based planner chooses a route; live network transport and
remote GPU execution are not implemented here. Weights and activation
payloads are not uploaded by the worker.

The focused test uses 2081x4096 synthetic weights, 128-row chunks,
mixed wrapper/raw records and a partial tail. It serializes locally,
validates the archive, checks corruption, sequence and budget rejection,
then compares all three routes with one and two slots against independent
CPU integer results. No real-model performance or token parity claim.
