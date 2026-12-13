# perf stat reports

The reports `PerfStatReport_uTest.cpp` reads with the perf backend's reader.

| Files                                                                                               | What each is                                                                                                                   |
| --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `hybrid_x86_default.txt`                                                                            | the `stat.txt` the backend wrote with perf 6.8.12 on a hybrid x86 machine (`cpu_atom` and `cpu_core` rows), the default layout |
| `hybrid_x86_l1_event.txt`                                                                           | the same, with `--profile-args "-e L1-dcache-load-misses"`                                                                     |
| `hybrid_x86_csv.txt`, `hybrid_x86_interval.txt`, `hybrid_x86_per_thread.txt`, `hybrid_x86_json.txt` | the same, with `-x,`, `-I 100`, `--per-thread` and `-j`                                                                        |
| `pi4_step3.txt` to `pi4_step7.txt`, `pi4_adding_an_event.txt`                                       | walkthrough 02's report blocks from the Raspberry Pi 4, steps 3 to 7 and Adding an Event                                       |

Each `hybrid_x86_*` file is one run's bytes, trailing blanks removed: perf pads
its lines with blanks, and the format lane strips trailing blanks from every
text file. The reader splits a line on blanks, so it reads either form the same
way. Each `pi4_*` file is the page's block as the page shows it.
