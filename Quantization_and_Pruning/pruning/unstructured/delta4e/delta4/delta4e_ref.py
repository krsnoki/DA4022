"""Pure-PyTorch reference decoder for the DELTA4-E v2 format (`d4tc.Delta4EFast2`), CPU or GPU.

It follows the byte-level spec in docs/2_delta4e_tensorcore/DELTA4E.md §4.4 and does not use the CUDA extension,
so it can check the encoder on a machine without a GPU. It is slow (one Python loop per 64x64 tile) and meant for
tests and small matrices, not for inference.

    from d4tc import Delta4EFast2
    from delta4e_ref import decode
    enc = Delta4EFast2(W, pair=2, device="cpu")
    assert torch.equal(decode(enc).view(torch.int16), W.view(torch.int16))     # bit-exact
"""
import torch

BM = BK = 64
_HEADER_BYTES = 48            # 16 int16 checkpoints + npad + nexc, padded to 48 bytes
_SKIP = 0x780                 # exponent index 15: padding, tail or patched nonzero


def _tile_coords(t, rb_count, kc_count, pair):
    """Inverse of the encoder's tile order t = (rb // PH) * (PH * KC) + kc * PH + rb % PH."""
    group, r = divmod(t, pair * kc_count)
    kc, rb_low = divmod(r, pair)
    return group * pair + rb_low, kc


def _unswizzle(pos):
    """Swizzled dense-tile index -> (row, col) inside the 64x64 tile."""
    lr, cs = pos // BK, pos % BK
    lc = ((((cs >> 3) ^ (lr & 7)) & 7) << 3) | (cs & 7)
    return lr, lc


def decode(enc):
    """Rebuild the dense bf16 matrix from a `Delta4EFast2` object (xq=False). Returns a CPU tensor."""
    if getattr(enc, "xq", False):
        raise NotImplementedError("reference decoder covers the default v2 format (xq=False)")
    R, C = enc.shape
    RB, KC, PH = enc.RB, enc.KC, enc.pair
    blob = enc.blob.cpu()
    b16 = blob.view(torch.int16).to(torch.int32) & 0xFFFF
    b32 = blob[: blob.numel() // 4 * 4].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    toff = enc.toff.cpu().to(torch.int64)
    base = int(enc.cb.cpu()[0])
    out = torch.zeros(R, C, dtype=torch.int32)

    for t in range(RB * KC):
        tb = int(toff[t]) * 16
        npad = int(b16[tb // 2 + 16])
        nexc = int(b16[tb // 2 + 17])
        rb, kc = _tile_coords(t, RB, KC, PH)
        tile = torch.zeros(BM * BK, dtype=torch.int32)

        w = b16[(tb + _HEADER_BYTES) // 2:(tb + _HEADER_BYTES) // 2 + npad]
        if npad:
            delta = ((w >> 11) & 15) + 1
            pos = torch.cumsum(delta, 0) - 1                  # positions start at -1
            keep = (w & _SKIP) != _SKIP
            tile[pos[keep]] = (w[keep] & 0x87FF) + (base << 7)  # sign | (index + base) << 7 | mantissa
        if nexc:
            p0 = (tb + _HEADER_BYTES + 2 * npad) // 4
            patch = b32[p0:p0 + nexc]
            tile[(patch >> 16).to(torch.long)] = (patch & 0xFFFF).to(torch.int32)

        lr, lc = _unswizzle(torch.arange(BM * BK))
        dense_tile = torch.zeros(BM, BK, dtype=torch.int32)
        dense_tile[lr, lc] = tile
        out[rb * BM:(rb + 1) * BM, kc * BK:(kc + 1) * BK] = dense_tile

    out = torch.where(out >= 2 ** 15, out - 2 ** 16, out).to(torch.int16)
    return out.view(torch.bfloat16)


def effective_density(enc):
    """Stored bytes / dense bf16 bytes (the number reported as 'bytes per weight relative to dense')."""
    R, C = enc.shape
    return enc.bytes / (2 * R * C)
