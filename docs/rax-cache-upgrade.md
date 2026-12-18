# Model-owned RAX operation archives

Local pinned routed operation caches are independent of compiler, linked
library, driver-build and kernel-source fingerprints. An existing owner
selects its original archive identity and capacity. No build approval,
synthetic verification or extra restore pass is performed.

The V1 owner record retains its original physical format. Its former
compatibility fingerprint field is now a structural schema ID. Existing
V1 owners automatically update that metadata after ordinary archive open,
retaining the same archive path and payloads. Fresh archives use the
model/source-and-geometry schema identity; legacy lookup remains available
for unpinned installations.

Model source generation and ordered projection geometry still identify
the owner. Normal header/extent checks, record integrity and exact
activation/ordered expert-ID equality remain part of reading data.
Reusing records after arithmetic changes can yield stale numerical
results; the runtime no longer attempts to detect such changes by build
fingerprint for these pinned archives.

Future serialized record layout changes require a versioned converter.
Supported older formats may then be upgraded automatically. Unknown
formats must be preserved rather than reinterpreted. No new record
layout was introduced by this change. Other cache types retain their
existing policies.

The adaptive retention policy can overwrite cold occupied slots.
The old host-side empty-only assertion has been removed. Normal bounds,
status, overwrite accounting and dirty-record publication still apply.
