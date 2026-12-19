# Archive read and prompt owner follow-up

Keep legacy operation imports independent of the new sequence snapshot
capacity. Explicit elastic prompt capacity is handled by the separate
owner (bounded by the 64 MiB existing record/queue limit), not by changing
operation archive geometry. Capacity is in the new sequence namespace.

Full operation restore merges up to 16 adjacent empty slots / 512 KiB
gaps when the per-block amplification budget permits. Total requested
payload before retries is at most three times the indexed data per
block; bounded restores retain their existing policy. Unindexed headers
are still cleared and each indexed payload checked independently.
If a merged read fails, retry only the actual indexed runs. The supplied
6240-record archive performed 2648 reads of ~296 MB; this change trades
some bandwidth for fewer small reads. Actual benefit depends on drive
latency and throughput, and has not been benchmarked.
