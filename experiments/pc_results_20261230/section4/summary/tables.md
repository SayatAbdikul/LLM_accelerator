## Batch 1

### Cycles per step (batch 1)

| Schedule | What it is | p0 | p1 | p2 | p62 | p63 | p254 | p255 | p510 | p511 | Sum | `array` sum ÷ this sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | stock program; runner without the vector unit | 15,076,513 | 17,714,099 | 17,714,387 | 17,731,667 | 17,731,956 | 17,786,964 | 17,787,251 | 17,860,692 | 17,860,979 | 157,264,508 (9 steps) | 1.0000 |
| `vector` | stock program with vector scores; runner with the vector unit | 15,076,513 | 16,314,407 | 16,314,695 | 16,331,975 | 16,332,264 | 16,387,272 | 16,387,559 | 16,461,000 | 16,461,287 | 146,066,972 (9 steps) | 1.0767 |

### One change at a time (batch 1)

Sums run over the positions both schedules completed. A ratio above 1 means the change saves cycles.

| Change | With | Without | Steps | Cycles with | Cycles without | Without ÷ with | Cycles saved per step | Without ÷ with, decode steps only |
|---|---|---|---|---|---|---|---|---|
| Vector scores instead of array scores, stock program | `vector` | `array` | 9 | 146,066,972 | 157,264,508 | 1.0767 | 1,244,171 | 1.0855 |

### Every complete schedule against the fastest array schedules (batch 1)

Fastest schedule that uses no vector unit: `array` (157,264,508 cycles over 9 steps).

| Schedule | Cycles | Fastest array schedule ÷ this | Fastest primary ÷ this | Tokens/s at 30 ns (assumed) | Tokens/s at 40 ns (assumed) | Mean step time at 30 ns, s | Mean step time at 40 ns, s |
|---|---|---|---|---|---|---|---|
| `array` | 157,264,508 | 1.0000 | — | 1.908 | 1.431 | 0.524 | 0.699 |
| `vector` | 146,066,972 | 1.0767 | — | 2.054 | 1.540 | 0.487 | 0.649 |

### Activity, summed over each schedule's steps (batch 1)

| Schedule | Steps | Cycles | Array busy cycles | Vector busy cycles | Vector dispatches | SFU busy cycles | Instructions retired | DMA read bytes | DMA write bytes | Bytes moved per cycle | Share of the 16-byte ceiling | Instruction-fetch stall cycles | SYNC wait cycles, dma | SYNC wait cycles, sfu | SYNC wait cycles, systolic | Cache bytes changed | Products with a row mark | Simulation wall time, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | 9 | 157,264,508 | 98,548,614 | 0 | 0 | 4,961,799 | 836,286 | 1,452,170,304 | 52,413,120 | 9.567 | 59.8 % | 5,210,415 | 32,947,727 | 4,854,897 | 97,852,671 | 161,482 | 0 | 2,860 |
| `vector` | 9 | 146,066,972 | 91,876,230 | 2,838,528 | 1,152 | 4,961,799 | 831,870 | 1,452,170,304 | 52,413,120 | 10.301 | 64.4 % | 5,210,415 | 32,947,727 | 4,854,897 | 94,018,815 | 161,482 | 0 | 1,562 |

### Agreement across schedules and with the software model (batch 1)

| Position | Schedules | Hardware logits and cache identical across schedules | Same input cache | Software runs identical across schedules | Input cache is | Hardware logits and cache equal the plain software run | GELU words differing | Largest GELU difference, FP16 units | Logit words differing | Rows with another top-1 token | Cache bytes differing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | yes | yes | yes | software history | 2 of 2 | 440 | 3 | 0 | 0 | 0 |
| 1 | 2 | yes | yes | yes | software history | 2 of 2 | 42 | 2 | 0 | 0 | 0 |
| 2 | 2 | yes | yes | yes | software history | 2 of 2 | 123 | 2 | 0 | 0 | 0 |
| 62 | 2 | yes | yes | yes | software history | 2 of 2 | 111 | 3 | 0 | 0 | 0 |
| 63 | 2 | yes | yes | yes | software history | 2 of 2 | 120 | 3 | 0 | 0 | 0 |
| 254 | 2 | yes | yes | yes | software history | 0 of 2 | 134 | 3 | 50,257 | 0 | 5,788 |
| 255 | 2 | yes | yes | yes | previous hardware output | 2 of 2 | 146 | 2 | 0 | 0 | 0 |
| 510 | 2 | yes | yes | yes | software history | 2 of 2 | 166 | 3 | 0 | 0 | 0 |
| 511 | 2 | yes | yes | yes | software history | 2 of 2 | 111 | 3 | 0 | 0 | 0 |

### Steps whose logits or cache differ from the plain software run (batch 1)

Taken from the difference records of the `array` schedule. In every one of these steps the software model with the hardware's GELU outputs substituted reproduced the hardware's whole data image. The fifth column passes over tensors that differ by no more than the GELU band of 3 FP16 units: at batch 1 those are unused buffer rows that still hold copies of GELU outputs.

| Position | Companion run reproduces the hardware image | GELU words differing | By size of the GELU difference | First tensor other than a GELU output that differs by more than the band, in allocation order | Logit rows differing | Logit words differing | Largest logit difference | Largest logit difference, FP16 units | Rows with another top-1 token | Cache bytes differing | Largest cache difference, INT8 steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 254 | yes | 134 of 36,864 | 1 unit: 114, 2 units: 17, 3 units: 3 | `block3_fc2_w8a16_out_fp32`: 667 words, largest 0.00195312 | 1 of 1 | 50,257 of 50,257 | 1.375 | 22 | 0 | 5,788 of 18,874,368 | 4 |

## Batch 16

### Cycles per step (batch 16)

| Schedule | What it is | p0 | p1 | p2 | p62 | p63 | p254 | p255 | p510 | p511 | Sum | `array` sum ÷ this sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | stock program; runner without the vector unit | 46,191,466 | 46,481,263 | 46,485,874 | 46,762,368 | 46,766,959 | 47,647,101 | 47,651,696 | 48,826,756 | 48,831,342 | 425,644,825 (9 steps) | 1.0000 |
| `stock_full` | stock program; pilot runner | 46,191,466 | 46,481,263 | 46,485,874 | 46,762,368 | 46,766,959 | 47,647,101 | 47,651,696 | 48,826,756 | 48,831,342 | 425,644,825 (9 steps) | 1.0000 |
| `vector` | stock program with vector scores; runner with the vector unit | 46,191,466 | 40,822,471 | 40,827,082 | 41,103,576 | 41,108,167 | 41,988,309 | 41,992,904 | 43,167,964 | 43,172,550 | 380,374,489 (9 steps) | 1.1190 |
| `separate_full` | primary: one product per head, full rows | 56,978,986 | 57,268,783 | 57,273,394 | 57,549,888 | 57,554,479 | 58,434,621 | 58,439,216 | 59,614,276 | 59,618,862 | 522,732,505 (9 steps) | 0.8143 |
| `separate_live` | primary: one product per head, active rows | 50,343,466 | 50,633,263 | 50,637,874 | 50,914,368 | 50,918,959 | 51,799,101 | 51,803,696 | 52,978,756 | 52,983,342 | 463,012,825 (9 steps) | 0.9193 |
| `packed_full` | primary: packed heads, full rows | 49,999,978 | 50,289,775 | 50,294,386 | 50,570,880 | 50,575,471 | 51,455,613 | 51,460,208 | 52,635,268 | 52,639,854 | 459,921,433 (9 steps) | 0.9255 |
| `packed_live` | primary: packed heads, active rows | 49,262,698 | 49,552,495 | 49,557,106 | 49,833,600 | 49,838,191 | 50,718,333 | 50,722,928 | 51,897,988 | 51,902,574 | 453,285,913 (9 steps) | 0.9390 |
| `separate_skip_zero_full` | separate heads, full rows, single-head clears skipped | 56,799,298 | 57,089,095 | 57,093,706 | 57,370,200 | 57,374,791 | 58,254,933 | 58,259,528 | 59,434,588 | 59,439,174 | 521,115,313 (9 steps) | 0.8168 |
| `separate_skip_zero_live` | separate heads, active rows, single-head clears skipped | 50,163,778 | 50,453,575 | 50,458,186 | 50,734,680 | 50,739,271 | 51,619,413 | 51,624,008 | 52,799,068 | 52,803,654 | 461,395,633 (9 steps) | 0.9225 |
| `packed_trim` | packed heads, active rows, clears shortened to the live rows | 49,176,298 | 49,466,095 | 49,470,706 | 49,747,200 | 49,751,791 | 50,631,933 | 50,636,528 | 51,811,588 | 51,816,174 | 452,508,313 (9 steps) | 0.9406 |

### The four primary schedules, 36 steps (batch 16)

| Head products | Full rows, cycles | Active rows, cycles | Full ÷ active |
|---|---|---|---|
| separate | 522,732,505 | 463,012,825 | 1.1290 |
| packed | 459,921,433 | 453,285,913 | 1.0146 |
| separate ÷ packed | 1.1366 | 1.0215 |  |

### One change at a time (batch 16)

Sums run over the positions both schedules completed. A ratio above 1 means the change saves cycles.

| Change | With | Without | Steps | Cycles with | Cycles without | Without ÷ with | Cycles saved per step | Without ÷ with, decode steps only |
|---|---|---|---|---|---|---|---|---|
| Packed heads instead of separate, full rows | `packed_full` | `separate_full` | 9 | 459,921,433 | 522,732,505 | 1.1366 | 6,979,008 | 1.1362 |
| Packed heads instead of separate, active rows | `packed_live` | `separate_live` | 9 | 453,285,913 | 463,012,825 | 1.0215 | 1,080,768 | 1.0214 |
| Active rows instead of full, separate heads | `separate_live` | `separate_full` | 9 | 463,012,825 | 522,732,505 | 1.1290 | 6,635,520 | 1.1286 |
| Active rows instead of full, packed heads | `packed_live` | `packed_full` | 9 | 453,285,913 | 459,921,433 | 1.0146 | 737,280 | 1.0146 |
| Value prefetch on (stock program) instead of off, packed heads, full rows | `stock_full` | `packed_full` | 9 | 425,644,825 | 459,921,433 | 1.0805 | 3,808,512 | 1.0803 |
| Single-head clears skipped, separate heads, full rows | `separate_skip_zero_full` | `separate_full` | 9 | 521,115,313 | 522,732,505 | 1.0031 | 179,688 | 1.0031 |
| Single-head clears skipped, separate heads, active rows | `separate_skip_zero_live` | `separate_live` | 9 | 461,395,633 | 463,012,825 | 1.0035 | 179,688 | 1.0035 |
| Clears shortened to the live rows, packed heads, active rows | `packed_trim` | `packed_live` | 9 | 452,508,313 | 453,285,913 | 1.0017 | 86,400 | 1.0017 |
| Vector scores instead of array scores, stock program | `vector` | `array` | 9 | 380,374,489 | 425,644,825 | 1.1190 | 5,030,037 | 1.1355 |
| Pilot runner instead of the stock runner, same stock program | `stock_full` | `array` | 9 | 425,644,825 | 425,644,825 | 1.0000 | 0 | 1.0000 |

### Every complete schedule against the fastest array schedules (batch 16)

Fastest schedule that uses no vector unit: `array`, `stock_full` (425,644,825 cycles over 9 steps). Fastest of the four primary schedules: `packed_live` (453,285,913 cycles).

| Schedule | Cycles | Fastest array schedule ÷ this | Fastest primary ÷ this | Tokens/s at 30 ns (assumed) | Tokens/s at 40 ns (assumed) | Mean step time at 30 ns, s | Mean step time at 40 ns, s |
|---|---|---|---|---|---|---|---|
| `array` | 425,644,825 | 1.0000 | 1.0649 | 11.277 | 8.458 | 1.419 | 1.892 |
| `stock_full` | 425,644,825 | 1.0000 | 1.0649 | 11.277 | 8.458 | 1.419 | 1.892 |
| `vector` | 380,374,489 | 1.1190 | 1.1917 | 12.619 | 9.464 | 1.268 | 1.691 |
| `separate_full` | 522,732,505 | 0.8143 | 0.8671 | 9.183 | 6.887 | 1.742 | 2.323 |
| `separate_live` | 463,012,825 | 0.9193 | 0.9790 | 10.367 | 7.775 | 1.543 | 2.058 |
| `packed_full` | 459,921,433 | 0.9255 | 0.9856 | 10.437 | 7.827 | 1.533 | 2.044 |
| `packed_live` | 453,285,913 | 0.9390 | 1.0000 | 10.589 | 7.942 | 1.511 | 2.015 |
| `separate_skip_zero_full` | 521,115,313 | 0.8168 | 0.8698 | 9.211 | 6.908 | 1.737 | 2.316 |
| `separate_skip_zero_live` | 461,395,633 | 0.9225 | 0.9824 | 10.403 | 7.802 | 1.538 | 2.051 |
| `packed_trim` | 452,508,313 | 0.9406 | 1.0017 | 10.608 | 7.956 | 1.508 | 2.011 |

### Activity, summed over each schedule's steps (batch 16)

| Schedule | Steps | Cycles | Array busy cycles | Vector busy cycles | Vector dispatches | SFU busy cycles | Instructions retired | DMA read bytes | DMA write bytes | Bytes moved per cycle | Share of the 16-byte ceiling | Instruction-fetch stall cycles | SYNC wait cycles, dma | SYNC wait cycles, sfu | SYNC wait cycles, systolic | Cache bytes changed | Products with a row mark | Simulation wall time, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | 9 | 425,644,825 | 200,860,470 | 0 | 0 | 79,498,170 | 1,875,370 | 2,719,003,200 | 109,728,960 | 6.646 | 41.5 % | 10,164,259 | 119,935,833 | 79,129,260 | 198,354,447 | 2,545,287 | 0 | 3,743 |
| `stock_full` | 9 | 425,644,825 | 200,860,470 | 0 | 0 | 79,498,170 | 1,875,370 | 2,719,003,200 | 109,728,960 | 6.646 | 41.5 % | 10,164,259 | 119,935,833 | 79,129,260 | 198,354,447 | 2,545,287 | 0 | 3,824 |
| `vector` | 9 | 380,374,489 | 149,644,086 | 45,416,448 | 18,432 | 79,498,170 | 1,909,162 | 2,700,128,832 | 109,728,960 | 7.387 | 46.2 % | 10,504,387 | 80,481,849 | 79,101,804 | 192,116,751 | 2,545,287 | 0 | 3,477 |
| `separate_full` | 9 | 522,732,505 | 263,344,950 | 0 | 0 | 79,498,170 | 2,013,610 | 2,719,003,200 | 109,728,960 | 5.411 | 33.8 % | 8,404,939 | 154,183,173 | 79,101,612 | 262,532,367 | 2,545,287 | 0 | 5,068 |
| `separate_live` | 9 | 463,012,825 | 203,625,270 | 0 | 0 | 79,498,170 | 2,013,610 | 2,719,003,200 | 109,728,960 | 6.109 | 38.2 % | 8,404,939 | 154,183,173 | 79,101,612 | 202,812,687 | 2,545,287 | 20,736 | 4,750 |
| `packed_full` | 9 | 459,921,433 | 200,860,470 | 0 | 0 | 79,498,170 | 1,892,650 | 2,719,003,200 | 109,728,960 | 6.150 | 38.4 % | 7,965,379 | 154,619,817 | 79,122,348 | 200,092,815 | 2,545,287 | 0 | 4,323 |
| `packed_live` | 9 | 453,285,913 | 194,224,950 | 0 | 0 | 79,498,170 | 1,892,650 | 2,719,003,200 | 109,728,960 | 6.241 | 39.0 % | 7,965,379 | 154,619,817 | 79,122,348 | 193,457,295 | 2,545,287 | 3,456 | 5,331 |
| `separate_skip_zero_full` | 9 | 521,115,313 | 263,344,950 | 0 | 0 | 79,498,170 | 1,930,666 | 2,697,769,536 | 109,728,960 | 5.387 | 33.7 % | 7,064,119 | 154,176,261 | 79,081,092 | 262,532,367 | 2,545,287 | 0 | 4,596 |
| `separate_skip_zero_live` | 9 | 461,395,633 | 203,625,270 | 0 | 0 | 79,498,170 | 1,930,666 | 2,697,769,536 | 109,728,960 | 6.085 | 38.0 % | 7,064,119 | 154,176,261 | 79,081,092 | 202,812,687 | 2,545,287 | 20,736 | 4,378 |
| `packed_trim` | 9 | 452,508,313 | 194,224,950 | 0 | 0 | 79,498,170 | 1,892,650 | 2,706,616,896 | 109,728,960 | 6.224 | 38.9 % | 7,637,059 | 154,172,265 | 79,122,348 | 193,457,295 | 2,545,287 | 3,456 | 4,369 |

### Agreement across schedules and with the software model (batch 16)

| Position | Schedules | Hardware logits and cache identical across schedules | Same input cache | Software runs identical across schedules | Input cache is | Hardware logits and cache equal the plain software run | GELU words differing | Largest GELU difference, FP16 units | Logit words differing | Rows with another top-1 token | Cache bytes differing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | yes | yes | yes | software history | 0 of 10 | 6,802 | 3 | 50,257 | 1 | 13,186 |
| 1 | 10 | yes | yes | yes | previous hardware output | 10 of 10 | 837 | 3 | 0 | 0 | 0 |
| 2 | 10 | yes | yes | yes | previous hardware output | 10 of 10 | 1,158 | 3 | 0 | 0 | 0 |
| 62 | 10 | yes | yes | yes | software history | 10 of 10 | 1,440 | 3 | 0 | 0 | 0 |
| 63 | 10 | yes | yes | yes | software history | 0 of 10 | 1,504 | 3 | 730,832 | 1 | 33,805 |
| 254 | 10 | yes | yes | yes | software history | 10 of 10 | 1,579 | 3 | 0 | 0 | 0 |
| 255 | 10 | yes | yes | yes | software history | 0 of 10 | 1,385 | 3 | 758,364 | 0 | 10,316 |
| 510 | 10 | yes | yes | yes | software history | 10 of 10 | 1,586 | 3 | 0 | 0 | 0 |
| 511 | 10 | yes | yes | yes | software history | 10 of 10 | 1,700 | 3 | 0 | 0 | 0 |

### Steps whose logits or cache differ from the plain software run (batch 16)

Taken from the difference records of the `array` schedule. In every one of these steps the software model with the hardware's GELU outputs substituted reproduced the hardware's whole data image. The fifth column passes over tensors that differ by no more than the GELU band of 3 FP16 units: at batch 1 those are unused buffer rows that still hold copies of GELU outputs.

| Position | Companion run reproduces the hardware image | GELU words differing | By size of the GELU difference | First tensor other than a GELU output that differs by more than the band, in allocation order | Logit rows differing | Logit words differing | Largest logit difference | Largest logit difference, FP16 units | Rows with another top-1 token | Cache bytes differing | Largest cache difference, INT8 steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | yes | 6,802 of 589,824 | 1 unit: 5,328, 2 units: 1,213, 3 units: 261 | `block2_fc2_w8a16_out_fp32`: 19 words, largest 0.25 | 1 of 1 | 50,257 of 50,257 | 0.71875 | 57 | 1 | 13,186 of 301,989,888 | 2 |
| 63 | yes | 1,504 of 589,824 | 1 unit: 1,319, 2 units: 158, 3 units: 27 | `block1_fc2_w8a16_out_fp32`: 651 words, largest 0.00537109 | 16 of 16 | 730,832 of 804,112 | 5 | 65 | 1 | 33,805 of 301,989,888 | 5 |
| 255 | yes | 1,385 of 589,824 | 1 unit: 1,191, 2 units: 174, 3 units: 20 | `block7_fc2_w8a16_out_fp32`: 683 words, largest 0.00756836 | 16 of 16 | 758,364 of 804,112 | 1.5 | 24 | 0 | 10,316 of 301,989,888 | 4 |

## Effect of the differences on the predicted tokens

From the logits captures (`section4/logits_capture/<name>/analysis.json`): reruns of single blocks that keep the software and the hardware logits of every stored row. Targets are the next token of each stream.

| Capture | Positions | Stored rows | Rows with differing logits | Rows with another top-1 token | Largest software top-1 margin among those rows | Largest logit difference | Largest log-probability difference | Mean target NLL, software | Mean target NLL, hardware | Largest per-row target NLL difference | Top-1 equals target, software / hardware |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b16_packed_live_blk0` | 0, 1, 2 | 33 | 1 | 1 | 0.0078125 | 0.71875 | 0.3256 | 7.163188 | 7.163111 | 0.0025 | 1 / 1 |
| `b16_packed_live_blk1` | 62, 63 | 32 | 16 | 1 | 0 | 5 | 0.7499 | 3.656810 | 3.652018 | 0.1821 | 9 / 9 |
| `b16_packed_live_blk2` | 254, 255 | 32 | 16 | 0 | — | 1.5 | 0.5645 | 3.878190 | 3.879232 | 0.1283 | 9 / 9 |
| `b1_array_blk2` | 254, 255 | 2 | 1 | 0 | — | 1.375 | 0.4685 | 3.412353 | 3.427862 | 0.0310 | 0 / 0 |
| `selftest_tiny_b16_packed_live` | 0, 1, 2 | 33 | 0 | 0 | — | 0 | 0.0000 | — | — | — | — |

