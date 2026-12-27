# Box-only CPU results

Each row is a complete run on the same 2,772 cases. The first pose must fall within 2 Å of the experimental pose and pass all 20 physical checks. Failures count as misses. The rows are sorted by valid recoveries, then by time.

Use the name in the first column with [the example command](README.md#run-one-example). The five control rows come from the [frozen CPU comparison](../trim/COMPARISON.md).

## Valid first poses

| Method | Hits | Recovery | Mean seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `leyden` | 1,247 | 44.99% | 8.32 | 409 | 484 | 99 | 34 | 221 |
| `lanyard` | 1,209 | 43.61% | 7.95 | 396 | 478 | 89 | 34 | 212 |
| `lugwall` | 1,190 | 42.93% | 7.68 | 392 | 460 | 89 | 34 | 215 |
| `meniscus` | 1,190 | 42.93% | 8.61 | 383 | 477 | 88 | 34 | 208 |
| `sound` | 1,187 | 42.82% | 7.72 | 384 | 473 | 86 | 34 | 210 |
| `jibwall` | 1,183 | 42.68% | 7.18 | 385 | 471 | 95 | 29 | 203 |
| `barque` | 1,171 | 42.24% | 7.16 | 383 | 471 | 87 | 36 | 194 |
| `sandbar` | 1,170 | 42.21% | 8.48 | 360 | 475 | 94 | 31 | 210 |
| `lugsail` | 1,163 | 41.96% | 7.63 | 389 | 459 | 87 | 33 | 195 |
| `lagoon` | 1,161 | 41.88% | 7.93 | 374 | 464 | 85 | 30 | 208 |
| `reef` | 1,156 | 41.70% | 7.52 | 375 | 463 | 82 | 29 | 207 |
| `cove` | 1,155 | 41.67% | 7.62 | 383 | 467 | 81 | 32 | 192 |
| `jibwind` | 1,145 | 41.31% | 7.14 | 383 | 465 | 91 | 28 | 178 |
| `nacre` | 1,135 | 40.95% | 7.32 | 375 | 462 | 82 | 29 | 187 |
| `jetty` | 1,130 | 40.76% | 7.69 | 369 | 461 | 82 | 30 | 188 |
| `jib` | 1,125 | 40.58% | 6.12 | 375 | 458 | 87 | 28 | 177 |
| `triple` | 1,121 | 40.44% | 6.48 | 360 | 463 | 82 | 29 | 187 |
| `mantle` | 1,106 | 39.90% | 6.18 | 354 | 456 | 83 | 30 | 183 |
| `safeguard` | 1,102 | 39.75% | 5.49 | 346 | 450 | 90 | 32 | 184 |
| `steered` | 1,102 | 39.75% | 7.24 | 349 | 460 | 83 | 29 | 181 |
| `pennant` | 1,093 | 39.43% | 5.88 | 356 | 445 | 83 | 30 | 179 |
| `harbor` | 1,093 | 39.43% | 7.44 | 364 | 417 | 86 | 30 | 196 |
| `tack` | 1,088 | 39.25% | 5.49 | 344 | 448 | 83 | 30 | 183 |
| `schooner` | 1,086 | 39.18% | 5.62 | 367 | 401 | 85 | 30 | 203 |
| `shroud` | 1,066 | 38.46% | 6.72 | 363 | 413 | 85 | 30 | 175 |
| GNINA default | 1,063 | 38.35% | 52.78 | 345 | 392 | 96 | 31 | 199 |
| `reach` | 1,056 | 38.10% | 7.47 | 358 | 414 | 82 | 30 | 172 |
| `hybrid` | 1,053 | 37.99% | 5.74 | 347 | 416 | 86 | 28 | 176 |
| `caravel` | 1,040 | 37.52% | 6.89 | 357 | 407 | 76 | 30 | 170 |
| `rings` | 1,020 | 36.80% | 5.23 | 353 | 389 | 76 | 30 | 172 |
| `mixed` | 1,014 | 36.58% | 6.82 | 345 | 394 | 72 | 28 | 175 |
| `twin` | 1,010 | 36.44% | 5.64 | 317 | 412 | 74 | 28 | 179 |
| `shoal` | 976 | 35.21% | 3.58 | 329 | 367 | 83 | 31 | 166 |
| GNINA fast | 976 | 35.21% | 36.63 | 299 | 359 | 89 | 30 | 199 |
| `sprit` | 971 | 35.03% | 4.92 | 304 | 388 | 77 | 25 | 177 |
| `launch` | 945 | 34.09% | 4.66 | 296 | 378 | 70 | 26 | 175 |
| `flexible` | 939 | 33.87% | 3.39 | 322 | 359 | 63 | 30 | 165 |
| `rigid` | 939 | 33.87% | 3.82 | 319 | 352 | 67 | 29 | 172 |
| `davit` | 939 | 33.87% | 6.21 | 307 | 340 | 76 | 27 | 189 |
| `full` | 893 | 32.22% | 3.23 | 314 | 320 | 62 | 25 | 172 |
| `sail` | 882 | 31.82% | 5.58 | 307 | 308 | 63 | 27 | 177 |
| `skiff` | 832 | 30.01% | 2.93 | 258 | 319 | 66 | 27 | 162 |
| `core` | 794 | 28.64% | 2.94 | 272 | 268 | 66 | 22 | 166 |
| smina | 675 | 24.35% | 43.26 | 187 | 244 | 59 | 27 | 158 |
| AutoDock Vina | 665 | 23.99% | 53.18 | 172 | 258 | 52 | 24 | 159 |
| QuickVina 2 | 644 | 23.23% | 22.13 | 178 | 246 | 52 | 24 | 144 |
| `dory` | 608 | 21.93% | 2.95 | 230 | 197 | 47 | 18 | 116 |

## Original and additional cases

The original and added columns sum to the total. The additions comprise 463 PoseX-CD, 178 Wierbowski and 37 Tide cases. The other columns describe overlapping subsets. The independent pockets use a different ligand to define the box. The apo cases use a mapped site and the redocks use the experimental query centroid.

| Method | Original 2,094 | Added 678 | PoseX original 463 | PoseX added 463 | Cross-docks 2,464 | Independent 2,229 | Apo 235 | Redocks 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `leyden` | 925 | 322 | 230 | 254 | 1,026 | 974 | 52 | 221 |
| `lanyard` | 884 | 325 | 223 | 255 | 997 | 945 | 52 | 212 |
| `lugwall` | 883 | 307 | 217 | 243 | 975 | 920 | 55 | 215 |
| `meniscus` | 866 | 324 | 226 | 251 | 982 | 929 | 53 | 208 |
| `sound` | 865 | 322 | 220 | 253 | 977 | 928 | 49 | 210 |
| `jibwall` | 876 | 307 | 233 | 238 | 980 | 935 | 45 | 203 |
| `barque` | 854 | 317 | 224 | 247 | 977 | 927 | 50 | 194 |
| `sandbar` | 851 | 319 | 228 | 247 | 960 | 917 | 43 | 210 |
| `lugsail` | 859 | 304 | 217 | 242 | 968 | 914 | 54 | 195 |
| `lagoon` | 854 | 307 | 222 | 242 | 953 | 900 | 53 | 208 |
| `reef` | 853 | 303 | 222 | 241 | 949 | 896 | 53 | 207 |
| `cove` | 841 | 314 | 218 | 249 | 963 | 914 | 49 | 192 |
| `jibwind` | 847 | 298 | 232 | 233 | 967 | 922 | 45 | 178 |
| `nacre` | 833 | 302 | 222 | 240 | 948 | 895 | 53 | 187 |
| `jetty` | 826 | 304 | 218 | 243 | 942 | 887 | 55 | 188 |
| `jib` | 829 | 296 | 223 | 235 | 948 | 905 | 43 | 177 |
| `triple` | 814 | 307 | 216 | 247 | 934 | 890 | 44 | 187 |
| `mantle` | 807 | 299 | 218 | 238 | 923 | 872 | 51 | 183 |
| `safeguard` | 791 | 311 | 209 | 241 | 918 | 877 | 41 | 184 |
| `steered` | 792 | 310 | 211 | 249 | 921 | 881 | 40 | 181 |
| `pennant` | 800 | 293 | 217 | 228 | 914 | 871 | 43 | 179 |
| `harbor` | 818 | 275 | 208 | 209 | 897 | 854 | 43 | 196 |
| `tack` | 781 | 307 | 207 | 241 | 905 | 865 | 40 | 183 |
| `schooner` | 828 | 258 | 202 | 199 | 883 | 841 | 42 | 203 |
| `shroud` | 798 | 268 | 209 | 204 | 891 | 847 | 44 | 175 |
| GNINA default | 800 | 263 | 200 | 192 | 864 | 816 | 48 | 199 |
| `reach` | 785 | 271 | 207 | 207 | 884 | 842 | 42 | 172 |
| `hybrid` | 771 | 282 | 198 | 218 | 877 | 837 | 40 | 176 |
| `caravel` | 781 | 259 | 206 | 201 | 870 | 828 | 42 | 170 |
| `rings` | 769 | 251 | 194 | 195 | 848 | 811 | 37 | 172 |
| `mixed` | 766 | 248 | 197 | 197 | 839 | 807 | 32 | 175 |
| `twin` | 739 | 271 | 198 | 214 | 831 | 791 | 40 | 179 |
| `shoal` | 735 | 241 | 185 | 182 | 810 | 771 | 39 | 166 |
| GNINA fast | 744 | 232 | 192 | 167 | 777 | 741 | 36 | 199 |
| `sprit` | 720 | 251 | 188 | 200 | 794 | 763 | 31 | 177 |
| `launch` | 703 | 242 | 183 | 195 | 770 | 745 | 25 | 175 |
| `flexible` | 722 | 217 | 188 | 171 | 774 | 738 | 36 | 165 |
| `rigid` | 723 | 216 | 185 | 167 | 767 | 730 | 37 | 172 |
| `davit` | 701 | 238 | 154 | 186 | 750 | 723 | 27 | 189 |
| `full` | 686 | 207 | 155 | 165 | 721 | 684 | 37 | 172 |
| `sail` | 677 | 205 | 151 | 157 | 705 | 671 | 34 | 177 |
| `skiff` | 618 | 214 | 149 | 170 | 670 | 644 | 26 | 162 |
| `core` | 621 | 173 | 132 | 136 | 628 | 601 | 27 | 166 |
| smina | 514 | 161 | 125 | 119 | 517 | 504 | 13 | 158 |
| AutoDock Vina | 501 | 164 | 134 | 124 | 506 | 493 | 13 | 159 |
| QuickVina 2 | 482 | 162 | 126 | 120 | 500 | 488 | 12 | 144 |
| `dory` | 485 | 123 | 102 | 95 | 492 | 470 | 22 | 116 |

## Ligand flexibility

The groups use the [strict RDKit count of rotatable bonds](flexibility.py) in each starting conformer. Each entry gives valid first poses and the corresponding percentage. These groups also differ in ligand size, target mix and task difficulty. Differences between columns do not isolate the effect of flexibility.

| Method | 0–3 bonds (941) | 4–7 bonds (1,392) | 8+ bonds (439) |
|---|---:|---:|---:|
| `leyden` | 413 (43.9%) | 719 (51.7%) | 115 (26.2%) |
| `lanyard` | 396 (42.1%) | 710 (51.0%) | 103 (23.5%) |
| `lugwall` | 400 (42.5%) | 679 (48.8%) | 111 (25.3%) |
| `meniscus` | 400 (42.5%) | 692 (49.7%) | 98 (22.3%) |
| `sound` | 387 (41.1%) | 697 (50.1%) | 103 (23.5%) |
| `jibwall` | 380 (40.4%) | 697 (50.1%) | 106 (24.1%) |
| `barque` | 388 (41.2%) | 689 (49.5%) | 94 (21.4%) |
| `sandbar` | 372 (39.5%) | 689 (49.5%) | 109 (24.8%) |
| `lugsail` | 387 (41.1%) | 671 (48.2%) | 105 (23.9%) |
| `lagoon` | 399 (42.4%) | 662 (47.6%) | 100 (22.8%) |
| `reef` | 398 (42.3%) | 659 (47.3%) | 99 (22.6%) |
| `cove` | 374 (39.7%) | 681 (48.9%) | 100 (22.8%) |
| `jibwind` | 364 (38.7%) | 682 (49.0%) | 99 (22.6%) |
| `nacre` | 386 (41.0%) | 652 (46.8%) | 97 (22.1%) |
| `jetty` | 383 (40.7%) | 654 (47.0%) | 93 (21.2%) |
| `jib` | 369 (39.2%) | 670 (48.1%) | 86 (19.6%) |
| `triple` | 371 (39.4%) | 649 (46.6%) | 101 (23.0%) |
| `mantle` | 377 (40.1%) | 640 (46.0%) | 89 (20.3%) |
| `safeguard` | 367 (39.0%) | 641 (46.0%) | 94 (21.4%) |
| `steered` | 364 (38.7%) | 645 (46.3%) | 93 (21.2%) |
| `pennant` | 360 (38.3%) | 650 (46.7%) | 83 (18.9%) |
| `harbor` | 375 (39.9%) | 634 (45.5%) | 84 (19.1%) |
| `tack` | 365 (38.8%) | 632 (45.4%) | 91 (20.7%) |
| `schooner` | 357 (37.9%) | 634 (45.5%) | 95 (21.6%) |
| `shroud` | 365 (38.8%) | 622 (44.7%) | 79 (18.0%) |
| GNINA default | 371 (39.4%) | 573 (41.2%) | 119 (27.1%) |
| `reach` | 363 (38.6%) | 617 (44.3%) | 76 (17.3%) |
| `hybrid` | 354 (37.6%) | 609 (43.8%) | 90 (20.5%) |
| `caravel` | 362 (38.5%) | 605 (43.5%) | 73 (16.6%) |
| `rings` | 340 (36.1%) | 600 (43.1%) | 80 (18.2%) |
| `mixed` | 342 (36.3%) | 598 (43.0%) | 74 (16.9%) |
| `twin` | 337 (35.8%) | 592 (42.5%) | 81 (18.5%) |
| `shoal` | 336 (35.7%) | 565 (40.6%) | 75 (17.1%) |
| GNINA fast | 350 (37.2%) | 522 (37.5%) | 104 (23.7%) |
| `sprit` | 325 (34.5%) | 579 (41.6%) | 67 (15.3%) |
| `launch` | 313 (33.3%) | 567 (40.7%) | 65 (14.8%) |
| `flexible` | 319 (33.9%) | 557 (40.0%) | 63 (14.4%) |
| `rigid` | 317 (33.7%) | 564 (40.5%) | 58 (13.2%) |
| `davit` | 306 (32.5%) | 540 (38.8%) | 93 (21.2%) |
| `full` | 299 (31.8%) | 543 (39.0%) | 51 (11.6%) |
| `sail` | 308 (32.7%) | 507 (36.4%) | 67 (15.3%) |
| `skiff` | 287 (30.5%) | 489 (35.1%) | 56 (12.8%) |
| `core` | 292 (31.0%) | 456 (32.8%) | 46 (10.5%) |
| smina | 238 (25.3%) | 370 (26.6%) | 67 (15.3%) |
| AutoDock Vina | 246 (26.1%) | 352 (25.3%) | 67 (15.3%) |
| QuickVina 2 | 236 (25.1%) | 342 (24.6%) | 66 (15.0%) |
| `dory` | 227 (24.1%) | 354 (25.4%) | 27 (6.2%) |

## How close is the first pose?

Every column uses the same first pose, the same 20 physical checks and the same 2,772 cases. Only the RMSD threshold changes. The primary endpoint remains 2 Å. A tighter tolerance can give a different ordering.

| Method | ≤ 0.5 Å | ≤ 1 Å | ≤ 1.5 Å | ≤ 2 Å | ≤ 2.5 Å | ≤ 3 Å |
|---|---:|---:|---:|---:|---:|---:|
| `leyden` | 79 | 483 | 905 | 1,247 | 1,448 | 1,559 |
| `lanyard` | 43 | 371 | 833 | 1,209 | 1,435 | 1,561 |
| `lugwall` | 39 | 340 | 797 | 1,190 | 1,414 | 1,534 |
| `meniscus` | 41 | 357 | 805 | 1,190 | 1,421 | 1,544 |
| `sound` | 44 | 356 | 797 | 1,187 | 1,414 | 1,528 |
| `jibwall` | 34 | 347 | 791 | 1,183 | 1,418 | 1,549 |
| `barque` | 36 | 339 | 800 | 1,171 | 1,395 | 1,520 |
| `sandbar` | 46 | 356 | 791 | 1,170 | 1,398 | 1,520 |
| `lugsail` | 36 | 331 | 774 | 1,163 | 1,377 | 1,491 |
| `lagoon` | 34 | 350 | 783 | 1,161 | 1,398 | 1,523 |
| `reef` | 33 | 350 | 781 | 1,156 | 1,385 | 1,502 |
| `cove` | 41 | 346 | 774 | 1,155 | 1,372 | 1,478 |
| `jibwind` | 34 | 340 | 770 | 1,145 | 1,372 | 1,496 |
| `nacre` | 31 | 337 | 764 | 1,135 | 1,362 | 1,479 |
| `jetty` | 34 | 335 | 767 | 1,130 | 1,359 | 1,496 |
| `jib` | 31 | 320 | 777 | 1,125 | 1,342 | 1,463 |
| `triple` | 28 | 317 | 742 | 1,121 | 1,335 | 1,474 |
| `mantle` | 25 | 312 | 742 | 1,106 | 1,328 | 1,466 |
| `safeguard` | 28 | 311 | 729 | 1,102 | 1,341 | 1,482 |
| `steered` | 27 | 307 | 734 | 1,102 | 1,354 | 1,492 |
| `pennant` | 35 | 326 | 737 | 1,093 | 1,305 | 1,434 |
| `harbor` | 23 | 313 | 756 | 1,093 | 1,342 | 1,496 |
| `tack` | 27 | 310 | 725 | 1,088 | 1,315 | 1,448 |
| `schooner` | 35 | 286 | 715 | 1,086 | 1,314 | 1,441 |
| `shroud` | 27 | 295 | 703 | 1,066 | 1,318 | 1,468 |
| GNINA default | 70 | 370 | 702 | 1,063 | 1,322 | 1,497 |
| `reach` | 24 | 311 | 735 | 1,056 | 1,293 | 1,440 |
| `hybrid` | 24 | 302 | 699 | 1,053 | 1,278 | 1,425 |
| `caravel` | 27 | 290 | 688 | 1,040 | 1,280 | 1,420 |
| `rings` | 26 | 272 | 688 | 1,020 | 1,260 | 1,374 |
| `mixed` | 24 | 292 | 685 | 1,014 | 1,248 | 1,369 |
| `twin` | 28 | 283 | 681 | 1,010 | 1,223 | 1,364 |
| `shoal` | 21 | 238 | 639 | 976 | 1,214 | 1,372 |
| GNINA fast | 64 | 365 | 679 | 976 | 1,154 | 1,275 |
| `sprit` | 32 | 256 | 623 | 971 | 1,190 | 1,320 |
| `launch` | 28 | 241 | 607 | 945 | 1,156 | 1,276 |
| `flexible` | 17 | 243 | 607 | 939 | 1,150 | 1,301 |
| `rigid` | 14 | 240 | 607 | 939 | 1,170 | 1,329 |
| `davit` | 25 | 265 | 621 | 939 | 1,166 | 1,303 |
| `full` | 18 | 222 | 584 | 893 | 1,122 | 1,307 |
| `sail` | 20 | 222 | 563 | 882 | 1,066 | 1,187 |
| `skiff` | 16 | 202 | 525 | 832 | 1,077 | 1,228 |
| `core` | 18 | 199 | 514 | 794 | 1,007 | 1,181 |
| smina | 55 | 249 | 466 | 675 | 847 | 983 |
| AutoDock Vina | 61 | 264 | 478 | 665 | 846 | 963 |
| QuickVina 2 | 52 | 253 | 459 | 644 | 824 | 936 |
| `dory` | 8 | 110 | 384 | 608 | 824 | 954 |

## Paired comparison with GNINA default

A win means that the method recovered the first pose and GNINA missed it. A loss is the reverse. The difference gives each case equal weight. The 95% intervals use 10,000 paired bootstrap draws of receptor groups within each benchmark. The last column gives each receptor group equal weight across the whole panel. All differences are in percentage points.

| Method | Wins | Losses | Difference | 95% interval | Group mean difference |
|---|---:|---:|---:|---:|---:|
| `leyden` | 443 | 259 | +6.64 | +2.51 to +10.89 | +5.57 |
| `lanyard` | 440 | 294 | +5.27 | +1.05 to +9.53 | +4.21 |
| `lugwall` | 422 | 295 | +4.58 | +0.87 to +8.33 | +3.82 |
| `meniscus` | 426 | 299 | +4.58 | +0.79 to +8.47 | +2.66 |
| `sound` | 421 | 297 | +4.47 | +0.32 to +8.70 | +3.58 |
| `jibwall` | 421 | 301 | +4.33 | +0.52 to +8.01 | +1.90 |
| `barque` | 420 | 312 | +3.90 | +0.11 to +7.77 | +0.66 |
| `sandbar` | 412 | 305 | +3.86 | +0.07 to +7.52 | +2.88 |
| `lugsail` | 416 | 316 | +3.61 | -0.09 to +7.36 | +0.05 |
| `lagoon` | 405 | 307 | +3.54 | +0.05 to +7.04 | +1.75 |
| `reef` | 404 | 311 | +3.35 | -0.12 to +6.83 | +1.36 |
| `cove` | 410 | 318 | +3.32 | -0.86 to +7.48 | -0.33 |
| `jibwind` | 406 | 324 | +2.96 | -0.84 to +6.65 | -2.90 |
| `nacre` | 399 | 327 | +2.60 | -0.92 to +6.06 | -2.13 |
| `jetty` | 399 | 332 | +2.42 | -1.12 to +5.92 | -1.99 |
| `jib` | 401 | 339 | +2.24 | -1.37 to +5.67 | -3.53 |
| `triple` | 402 | 344 | +2.09 | -1.57 to +5.69 | -1.88 |
| `mantle` | 385 | 342 | +1.55 | -1.67 to +4.75 | -2.94 |
| `safeguard` | 386 | 347 | +1.41 | -2.03 to +4.74 | -1.86 |
| `steered` | 380 | 341 | +1.41 | -2.16 to +4.83 | -3.18 |
| `pennant` | 378 | 348 | +1.08 | -2.61 to +4.64 | -3.32 |
| `harbor` | 379 | 349 | +1.08 | -2.48 to +4.43 | -0.24 |
| `tack` | 380 | 355 | +0.90 | -2.52 to +4.23 | -2.78 |
| `schooner` | 402 | 379 | +0.83 | -2.92 to +4.37 | +0.03 |
| `shroud` | 365 | 362 | +0.11 | -3.51 to +3.48 | -3.91 |
| `reach` | 361 | 368 | -0.25 | -3.80 to +3.04 | -4.80 |
| `hybrid` | 366 | 376 | -0.36 | -3.89 to +2.82 | -4.43 |
| `caravel` | 352 | 375 | -0.83 | -4.47 to +2.49 | -5.55 |
| `rings` | 372 | 415 | -1.55 | -5.40 to +1.94 | -5.80 |
| `mixed` | 348 | 397 | -1.77 | -5.16 to +1.37 | -5.75 |
| `twin` | 365 | 418 | -1.91 | -5.48 to +1.20 | -4.90 |
| `shoal` | 321 | 408 | -3.14 | -6.66 to -0.04 | -6.37 |
| `sprit` | 334 | 426 | -3.32 | -7.17 to +0.36 | -5.65 |
| `launch` | 331 | 449 | -4.26 | -8.11 to -0.60 | -6.79 |
| `flexible` | 313 | 437 | -4.47 | -8.29 to -1.13 | -8.60 |
| `rigid` | 318 | 442 | -4.47 | -8.21 to -1.22 | -7.57 |
| `davit` | 313 | 437 | -4.47 | -7.48 to -1.33 | -4.26 |
| `full` | 296 | 466 | -6.13 | -10.82 to -2.08 | -8.87 |
| `sail` | 312 | 493 | -6.53 | -9.69 to -3.28 | -6.97 |
| `skiff` | 246 | 477 | -8.33 | -11.89 to -4.98 | -10.11 |
| `core` | 236 | 505 | -9.70 | -13.35 to -6.35 | -10.38 |
| `dory` | 194 | 649 | -16.41 | -20.35 to -12.92 | -21.99 |

These benchmarks informed development. Intervals describe the observed comparisons without adjustment for the number of configurations tried.

### How much does the size of each receptor group matter?

For `leyden`, the profile with the most hits overall, the first difference gives every case equal weight. The second averages differences in recovery rates across receptor groups. Both compare with GNINA default in percentage points. Group wins and losses count groups with more or fewer valid first poses. The last three rows overlap.

| Subset | Cases | `leyden` | GNINA | Per case | Per group | Groups | Won | Lost | Tied |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Astex | 1,112 | 409 | 345 | +5.76 | +1.68 | 65 | 25 | 19 | 21 |
| PoseX-CD | 926 | 484 | 392 | +9.94 | +13.82 | 83 | 38 | 17 | 28 |
| Wierbowski | 356 | 99 | 96 | +0.84 | -2.70 | 86 | 18 | 19 | 49 |
| Tide | 70 | 34 | 31 | +4.29 | +2.72 | 49 | 10 | 7 | 32 |
| PoseBusters | 308 | 221 | 199 | +7.14 | +7.00 | 293 | 58 | 37 | 198 |
| Independent pockets | 2,229 | 974 | 816 | +7.09 | +4.24 | 276 | 90 | 60 | 126 |
| All cross-docks | 2,464 | 1,026 | 864 | +6.57 | +4.09 | 283 | 91 | 62 | 130 |
| All cases | 2,772 | 1,247 | 1,063 | +6.64 | +5.57 | 576 | 149 | 99 | 328 |

## Cost and physical checks

Each job used one CPU thread. Timings cover the complete command on the 2,766 cases with clocks for all controls. The hosts and concurrent loads differed. Compare times with those differences in mind. The [parameter count](ARCHITECTURE.md#what-counts-toward-the-limit) includes fitted coefficients and numerical decision settings. External controls follow their own conventions. The last column counts first poses within 2 Å that failed one or more physical checks.

| Method | Parameters | EPYC CPU | Median seconds | 95th percentile | Within 2 Å | Failed checks |
|---|---:|---|---:|---:|---:|---:|
| `leyden` | 931 | 7713 | 7.98 | 13.15 | 1,272 | 25 |
| `lanyard` | 969 | 7713 | 7.58 | 12.92 | 1,239 | 30 |
| `lugwall` | 498 | 7713 | 7.35 | 12.54 | 1,227 | 37 |
| `meniscus` | 999 | 7713 | 8.21 | 14.06 | 1,226 | 36 |
| `sound` | 981 | 7713 | 7.42 | 12.57 | 1,232 | 45 |
| `jibwall` | 991 | 7713 | 6.82 | 11.50 | 1,219 | 36 |
| `barque` | 996 | 7713 | 6.75 | 11.97 | 1,213 | 42 |
| `sandbar` | 981 | 7713 | 8.06 | 13.86 | 1,218 | 48 |
| `lugsail` | 495 | 7713 | 7.31 | 12.33 | 1,230 | 67 |
| `lagoon` | 992 | 7713 | 7.51 | 13.13 | 1,203 | 42 |
| `reef` | 991 | 7713 | 7.16 | 12.21 | 1,204 | 48 |
| `cove` | 978 | 7713 | 7.33 | 12.26 | 1,230 | 75 |
| `jibwind` | 988 | 7713 | 6.77 | 11.31 | 1,218 | 73 |
| `nacre` | 989 | 7713 | 6.97 | 11.83 | 1,201 | 66 |
| `jetty` | 943 | 7713 | 7.34 | 12.57 | 1,188 | 58 |
| `jib` | 985 | 7713 | 5.75 | 9.90 | 1,192 | 67 |
| `triple` | 999 | 7713 | 6.16 | 10.69 | 1,185 | 64 |
| `mantle` | 986 | 7713 | 5.79 | 10.21 | 1,170 | 64 |
| `safeguard` | 997 | 7702P | 5.10 | 9.49 | 1,157 | 55 |
| `steered` | 999 | 7702P | 6.82 | 12.13 | 1,162 | 60 |
| `pennant` | 997 | 7713 | 5.52 | 9.58 | 1,159 | 66 |
| `harbor` | 999 | 7713 | 7.10 | 12.37 | 1,133 | 40 |
| `tack` | 996 | 7702P | 5.10 | 9.31 | 1,157 | 69 |
| `schooner` | 495 | 7713 | 5.24 | 9.67 | 1,117 | 31 |
| `shroud` | 992 | 7702P | 6.42 | 11.15 | 1,121 | 55 |
| GNINA default | Control | 9575F | 45.41 | 108.94 | 1,131 | 68 |
| `reach` | 996 | 7713 | 7.15 | 12.35 | 1,130 | 74 |
| `hybrid` | 996 | 7713 | 5.33 | 9.68 | 1,115 | 62 |
| `caravel` | 991 | 7713 | 6.59 | 11.30 | 1,121 | 81 |
| `rings` | 487 | 7713 | 4.86 | 8.94 | 1,083 | 63 |
| `mixed` | 487 | 7713 | 6.53 | 11.22 | 1,072 | 58 |
| `twin` | 997 | 7713 | 5.25 | 9.48 | 1,072 | 62 |
| `shoal` | 997 | 7713 | 3.48 | 5.08 | 1,052 | 76 |
| GNINA fast | Control | 9575F | 29.05 | 90.93 | 1,035 | 59 |
| `sprit` | 100 | 7713 | 4.51 | 8.66 | 996 | 25 |
| `launch` | 100 | 7713 | 4.28 | 8.17 | 974 | 29 |
| `flexible` | 487 | 7702P | 3.30 | 4.82 | 1,011 | 72 |
| `rigid` | 487 | 7702P | 3.72 | 5.42 | 992 | 53 |
| `davit` | 100 | 7713 | 5.83 | 10.59 | 955 | 16 |
| `full` | 367 | 7702P | 3.15 | 4.51 | 927 | 34 |
| `sail` | 98 | 7713 | 5.17 | 9.64 | 902 | 20 |
| `skiff` | 100 | 7702P | 2.87 | 4.03 | 856 | 24 |
| `core` | 89 | 7702P | 2.88 | 4.03 | 813 | 19 |
| smina | Control | 9575F | 30.58 | 134.74 | 690 | 15 |
| AutoDock Vina | Control | 9575F | 29.40 | 210.01 | 691 | 26 |
| QuickVina 2 | Control | 9575F | 18.91 | 55.43 | 674 | 30 |
| `dory` | 16 | 7713 | 2.89 | 4.04 | 629 | 21 |

## Reproduce the tables

[breakwater](evidence/breakwater.json) · [clock](evidence/clock.json) · [compass](evidence/compass.json) · [estuary](evidence/estuary.json) · [fairway](evidence/fairway.json) · [guard](evidence/guard.json) · [headland](evidence/headland.json) · [leyden](evidence/leyden.json) · [wherry](evidence/wherry.json)

Run `python -m benchmarks.plumbline.report --check` from the repository root to verify the inputs and compare every table with its [source data](evidence). The [protocol](PROTOCOL.md) explains how to rerun the experiments.
