| bug | fx_alu | fx_barrier | fx_branch | fx_cache | fx_fpu | fx_lsu | basic | arith | caught by |
|---|---|---|---|---|---|---|---|---|---|
| 01_alu_sra_sign | caught (fail) | missed | missed | missed | missed | missed | missed | caught (fail) | 2 of 8 |
| 02_fpu_rne_tie | missed | missed | missed | missed | missed | missed | missed | missed | 0 of 8 |
| 03_fpu_minmax_swap | missed | missed | missed | missed | caught (fail) | missed | missed | missed | 1 of 8 |
| 04_lsu_lb_zext | missed | missed | missed | missed | missed | caught (fail) | missed | missed | 1 of 8 |
| 05_sb_fp_rd | missed | missed | missed | missed | caught (fail) | missed | missed | missed | 1 of 8 |
| 06_tmask_else | caught (fail) | missed | caught (hang) | missed | missed | missed | missed | missed | 2 of 8 |
| 07_bar_early | missed | caught (fail) | missed | missed | missed | missed | missed | missed | 1 of 8 |
| 08_cache_tag_bit0 | missed | missed | missed | caught (fail) | caught (fail) | caught (fail) | missed | missed | 3 of 8 |
