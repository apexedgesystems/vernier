# Recorded Nsight tool output

What `nsys` and `ncu` printed on the Jetson AGX Thor reference rig (Nsight
Systems 2025.3.2, Nsight Compute 2025.3.1) for demo 02's reports.
`tests/nsight_report.rs` replays these through fake `nsys` and `ncu`
executables (the two `_grouped` ncu outputs only for an import that has lost
the C numeric locale, which a passing run does not), `tests/bench.rs` replays
`nsys_stats_no_kernels.out` for `bench run --profile nsight`, and the reader's
unit tests parse some of them, so `bench nsight-parse` and `bench run` are
tested against real output on any machine. Trailing blanks are removed;
nothing else is edited.

| File                                           | Command                                                                                                                                                                                                                      |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nsys_stats_<report>.out`                      | `nsys stats --report <report> --format csv <export>.sqlite`, for the four CUDA summaries of `bench run --profile nsight` on G0, after `nsys export --type sqlite`                                                            |
| `nsys_stats_no_kernels.out`                    | the same for `cuda_gpu_kern_sum`, on a report that holds no kernel (exit 0)                                                                                                                                                  |
| `nsys_stats_beside_runner_export.err`          | `nsys stats --report cuda_gpu_kern_sum --format csv profile.nsys-rep` with the export `bench run` left beside the report: the refusal (stderr, exit 1)                                                                       |
| `ncu_import_per_kernel.out`                    | `LC_NUMERIC=C ncu --import kernel_profile.ncu-rep --csv --print-summary per-kernel` for `bench run --profile ncu` on the two kernel tests                                                                                    |
| `ncu_import_per_kernel_base_units.out`         | the same with `--print-units base`                                                                                                                                                                                           |
| `ncu_import_per_kernel_grouped.out`            | `LANG=en_US.UTF-8 LC_NUMERIC=en_US.UTF-8 ncu --import kernel_profile.ncu-rep --csv --print-summary per-kernel` on the same report, in a locale that groups thousands                                                         |
| `ncu_import_per_kernel_base_units_grouped.out` | the same with `--print-units base`                                                                                                                                                                                           |
| `ncu_import_one_metric_missing.out`            | `ncu --import kernel_profile.ncu-rep --csv --print-summary per-kernel` for `bench run --profile ncu --profile-args '--metrics <sm>,<dram>'`, the SM and DRAM throughput metrics, on one test: the GPU has no `dram__` metric |
| `ncu_import_no_metric_row.out`                 | the same for an `ncu --metrics <dram>` typed by hand on that test: the header, and no row                                                                                                                                    |
| `ncu_without_import.out`                       | `ncu --csv --print-summary per-kernel kernel_profile.ncu-rep`, without `--import` (stdout, exit 1)                                                                                                                           |
| `ncu_import_damaged.out`                       | what `ncu --import` printed for a truncated copy of that report (exit 1)                                                                                                                                                     |

The `expected_*.csv` files are the CSVs the command writes from the outputs
above: `expected_nsys_summaries.csv` for the Nsight Systems report read as
`run/profile.nsys-rep` (also what a folder with that report and a truncated
Nsight Compute report yields), `expected_ncu_metrics.csv` for the Nsight
Compute report read in base units as `Bin.ncu/kernel_profile.ncu-rep`, the
same bytes the command writes with the real ncu, in any locale, from the report
the per-kernel summaries come from, and `expected_all_reports.csv` for a folder,
`bench-out`, with both, found there as `bench-out/Bin.nsight/profile.nsys-rep`
and `bench-out/Bin.ncu/kernel_profile.ncu-rep`. A row's `file` cell names its
report as the command was given it or found it under a directory, so a test
that reads a report under another name expects that name there. The
command must write them byte for byte, CRLF line ends included, which
`.gitattributes` keeps.
