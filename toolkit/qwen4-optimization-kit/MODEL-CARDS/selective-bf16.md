# UD-IQ4_XS + selective / full BF16 dense (server)

**Experimental, not adopted.**

## Checkpoint

Built from UD-IQ4_XS and the UD-Q8_K_XL donor (see [guides/mixed-precision.md](../guides/mixed-precision.md)); recipe scripts `build_native_dense.py`, `selective_server_pack.py`.

## Measured

| Variant | Expert slots on GPU | KLD | Notes |
|---|---|---|---|
| Stock IQ4_XS | 10,240 | 0.0551 | production |
| Full BF16 dense (250 projections) | 8,491 | 0.0489 | lost long-depth decode |
| Selective BF16 (160 QSA/shared upgraded; 90 GDN kept) | 9,858 | 0.0530 | decode 101.7 at 105.8K (0.1.74) |

- **Identical-settings comparison (0.1.77):** decode 130 / 116 / 106 / 95 tok/s, the slowest at long context.
- **Tools:** 30/32.

## Known issues and limits

- Turing has no BF16 tensor cores: the projections run through FP16 paths (`STRATA_BF16_TC=1`), and the stored BF16
  precision is not fully realized.
- No memory advantage; slower at long context.
