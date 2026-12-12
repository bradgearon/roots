# Private Axon memory RPC

The native header-only memory fabric implements local objects, arena
allocation, asynchronous jobs, overlapped file ingress and bounded
read-only lease RPC. `DesktopMemoryRpcChannel` adapts the binary RPC
packets to the existing REP/2 TLS channel, using its authenticated
PeerId rather than an identity supplied by the remote payload.

This adapter is intentionally not connected to the public Axon listener.
Production activation requires a private capability (memory.read.v1),
explicit owner grants, per-peer byte/rate limits, a native dispatch
bridge and a dedicated negotiated session. Do not interleave with public
knowledge frames or existing multiplexed requests. Set a cancellation
deadline and close failed sessions. Revoke native leases on disconnect,
expiry, block/revoke, object invalidation or owner shutdown.

Control plane: announce eligible named immutable objects, request a
specific object and range, approve a short-lived peer-bound lease.
Data plane: use describe/read/close packets in memory-rpc.h; chunks
are bounded to 1 MiB and checked before allocation. The initial client
pulls sequentially; throughput over a high-latency network will be
limited by round trips. A future negotiated window/stream may pipeline
chunks; it must retain the same authorization and range bounds.

Host interop: implement a narrow C ABI around an existing native
rpc::service, with caller-owned input/output buffers, no C++ exceptions
crossing the boundary, and owner-managed lifetime. The managed dispatch
delegate is where that bridge or an authenticated local worker IPC
belongs. Do not export arbitrary memory pointers or arbitrary execute
functions. This change adds the channel adapter, not the native bridge
or the live capability negotiation.

Peer DMA: an independently qualified transport may replace the staged
data plane after mapping registration, compatible hardware topology,
per-peer access authorization, driver completion and visibility fences.
It does not replace RPC or authentication. Until qualified, use bounded
ordinary host staging. A device-address export alone is not evidence
of an actual NVMe or NIC peer transfer.
