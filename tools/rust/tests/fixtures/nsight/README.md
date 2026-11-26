# Recorded Nsight tool output

What `nsys` and `ncu` printed for demo 02's reports: on the Jetson AGX Thor
reference rig (Nsight Systems 2025.3.2, Nsight Compute 2025.3.1), for the
reports walkthrough 11 reads, and on an NVIDIA RTX 5000 Ada Generation Laptop
GPU (Nsight Compute 2026.2.0), for a report of the same two kernel tests read
in base units. The table names each file's machine. `tests/nsight_report.rs`
replays these through fake `nsys` and `ncu` executables, and the reader's unit
tests parse them, so `bench nsight-parse` is tested against real output on any
machine. Trailing blanks are removed; nothing else is edited.

| File                                   | Machine      | Command                                                                                                                                                                |
| -------------------------------------- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nsys_stats_<report>.out`              | Thor         | `nsys stats --report <report> --format csv <export>.sqlite`, for the four CUDA summaries of `bench run --profile nsight` on G0, after `nsys export --type sqlite`      |
| `nsys_stats_no_kernels.out`            | Thor         | the same for `cuda_gpu_kern_sum`, on a report that holds no kernel (exit 0)                                                                                            |
| `nsys_stats_beside_runner_export.err`  | Thor         | `nsys stats --report cuda_gpu_kern_sum --format csv profile.nsys-rep` with the export `bench run` left beside the report: the refusal (stderr, exit 1)                 |
| `ncu_import_per_kernel.out`            | Thor         | `ncu --import kernel_profile.ncu-rep --csv --print-summary per-kernel` for `bench run --profile ncu` on the two kernel tests                                           |
| `ncu_import_per_kernel_base_units.out` | RTX 5000 Ada | the same with `--print-units base`, for the report `bench run --profile ncu` on the two kernel tests wrote there                                                       |
| `ncu_import_one_metric_missing.out`    | Thor         | the same as `ncu_import_per_kernel.out` with `--profile-args '--metrics <sm>,<dram>'`, the SM and DRAM throughput metrics, on one test: the GPU has no `dram__` metric |
| `ncu_import_no_metric_row.out`         | Thor         | the same for an `ncu --metrics <dram>` typed by hand on that test: the header, and no row                                                                              |
| `ncu_without_import.out`               | Thor         | `ncu --csv --print-summary per-kernel kernel_profile.ncu-rep`, without `--import` (stdout, exit 1)                                                                     |
| `ncu_import_damaged.out`               | Thor         | what `ncu --import` printed for a truncated copy of that report (exit 1)                                                                                               |

The `expected_*.csv` files are the CSVs the command writes from the outputs
above: `expected_nsys_summaries.csv` for the Nsight Systems report read as
`run/profile.nsys-rep` (also what a folder with that report and a truncated
Nsight Compute report yields), `expected_ncu_metrics.csv` for the Nsight
Compute report read in base units as `Bin.ncu/kernel_profile.ncu-rep`, which is
also the CSV the command wrote with the real ncu on the RTX 5000 Ada from the
report `ncu_import_per_kernel_base_units.out` was recorded from, and
`expected_all_reports.csv` for a folder with both. A row's `file` cell names
its report as the command was given it, so a test that reads a report under
another name expects that name there. The command must write them byte for
byte, CRLF line ends included, which `.gitattributes` keeps.
