# Edge timing and Oracle Cloud comparison

The Windows edge measurement runs the compiled 5×5 integer box blur five times on the 16 MiB input and records elapsed time outside the process. It therefore includes process launch and the local file read. See `edge_metrics.json` for the raw trials, input SHA-256 and output checksum.

For the Oracle E2.1.Micro comparison scenario, 0.159193 s at one-eighth of the edge throughput corresponds to 1.273544 s of execution. Uploading 16 MiB at 16 Mbit/s with 0.11 s allowed for SSH setup gives 8.499 s. Those two scenario inputs are independent. The assumption of one-eighth throughput is a comparison condition, since a fractional OCPU allocation does not determine the performance ratio for different CPUs and the Oracle VM can burst.

To replace those figures with measurements, first use `scp` to copy the existing `image.raw` and time the transfer separately. Compile `blur.c` with GCC and `-O3 -std=c11` on both machines, then run `benchmark.py` with the same input and compare output checksums.
