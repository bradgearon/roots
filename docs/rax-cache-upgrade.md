# RAX operation archive upgrades

A linked library fingerprint is not proof that an archive is corrupt.
The runtime now distinguishes binary identity (legacy/diagnostics) from
the routed operation contract. The in-tree runtime contract hashes the
CUDA source, recursively included local dependencies, generated kernel
inputs, compiler configuration and selected host dispatch sources.
Changes to the diagnostic-only retry helper or incidental library bytes
do not rekey the contract. Other linked numerical libraries and prebuilt
RAX libraries still use conservative binary hashes.

Old pins have no source contract. If their legacy compatibility matches
the current exact binary, they migrate automatically. Otherwise, for a
known-compatible update only, run the same model command once with
--accept-cache-upgrade (direct hosts can use ROOTS_RAX_ACCEPT_CACHE_UPGRADE=1).
This keeps the exact same pinned archive and slots; it does not select
an unrelated file or create a replacement. The new pin is written only
after the existing archive header and all indexed record integrity checks
pass. This is an explicit compatibility assertion, not mathematical
requalification of every cached output. Do not use it after weight,
arithmetic, key layout, or incompatible kernel policy changes.

Subsequent launches need no flag when the operation contract is unchanged.
The numerical build hash remains available to other cache types.
