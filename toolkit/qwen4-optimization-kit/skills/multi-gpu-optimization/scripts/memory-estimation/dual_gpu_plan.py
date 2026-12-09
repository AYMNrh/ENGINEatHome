#!/usr/bin/env python3
"""Per-GPU and host memory plan for multi-GPU modes, computed BEFORE downloading or loading anything.

  python dual_gpu_plan.py                                  (defaults: 2 x RTX 5070 Ti, 32 GB RAM, Windows, GSQ IQ3_XXS)
  python dual_gpu_plan.py --vram-gib 15.9 15.9 --display-gpu 0 --ram-avail-gib 26 --os linux --model ud-q4kxl
  python dual_gpu_plan.py --model custom --experts-gib 20 --dense-gib 3 --kv-kib 8 --kv-layers 12 --layers 48   (another MoE)

For each mode (A independent instances, B/C one model layer-split over the GPUs) and each context it prints, per GPU:
OS/display share, reserve, CUDA context + workspace, dense weights, drafter, KV on the GPU, and the VRAM left for routed
experts (-> expert residency); for the host: experts kept in RAM, KV in pinned RAM, conversation cache, process overhead,
Engram, total, and Windows commit (RAM + VRAM charged by WDDM). Verdict per row.

Every constant is labelled: MEASURED (our single-GPU runs), DOC (Strata v0.2.29 documentation) or ASSUMED (hypothesis).
Estimates are +-15 %. A row marked OK is only a candidate: confirm with a load-only test and the engine's own log
lines ("layer split", "expert cache N slots", "KV streaming") before longer runs.
"""
import argparse

MODELS = {  # experts GiB, dense GiB (attention, GDN, shared expert, head, embeddings), extra VRAM GiB   [MEASURED: GGUF headers]
    'gsq-iq3xxs': (11.3, 2.4, 0.0), 'gsq-iq3s': (12.2, 2.4, 0.0), 'ud-iq4xs': (16.25, 2.30, 0.0),
    'ud-q4kxl': (19.92, 2.54, 0.0), 'mixq6': (23.55, 3.37, 2.6)}
ENGRAM = {'q8_0': 20.27, 'iq4_nl': 10.73}            # GiB [MEASURED]
KV_KIB = {'int8': 10.6, 'q4_0': 5.6, 'fp16': 21.2}   # KiB per token over the 10 sparse-attention layers [MEASURED / DOC]
MTP_GIB = 0.83                                        # compact MTP pack on the GPU [MEASURED]
SINGLE_FIXED = 0.7       # CUDA context + workspace + KV window, one GPU, one process [MEASURED: 3.6-4.2 GiB total minus dense+MTP]
SPLIT_CARD = 2.0         # buffers per card of a layer split [DOC: gpu_fit.py "each extra card ... an estimated 2 GB"]
OVERHEAD_PROC = 4.5      # host private memory per engine process besides experts/KV [MEASURED: desktop arena 18.6 GiB WS]
WDDM_SPLIT_PIN = 8.0     # under WDDM a multi-GPU run pins at most 8 GiB of the expert arena [DOC: MULTI_GPU.md]


def plan_single(vram, share, reserve, model, ctx, kv, window, mode, conv, ple, ple_gib, os_):
    ex, de, extra = model
    kv_full = KV_KIB[kv] * ctx / 2 ** 20
    kv_gpu = kv_full if window == 0 else min(kv_full, KV_KIB[kv] * window / 2 ** 20)
    fixed = share + reserve + SINGLE_FIXED + de + MTP_GIB + extra + kv_gpu
    room = vram - fixed
    res = max(0.0, min(1.0, room / ex))
    host_ex = ex if mode == 'arena' else ex * (1 - res)
    kv_host = kv_full - kv_gpu if window else 0.0
    eng = ple_gib if ple == 'ram' else 0.0
    host = host_ex + kv_host + conv + OVERHEAD_PROC + eng
    vram_used = fixed - reserve + ex * res
    return dict(res=res, room=room, fixed=fixed, kv_gpu=kv_gpu, host=host, host_ex=host_ex, kv_host=kv_host, eng=eng,
                commit=host + vram_used if os_ == 'windows' else None)


def plan_split(vrams, shares, reserves, model, ctx, kv, window, mode, conv, ple, ple_gib, os_, layers):
    ex, de, extra = model
    n = len(vrams)
    kv_full = KV_KIB[kv] * ctx / 2 ** 20
    # free room per card before experts, if it held an equal share of layers; then layers proportional to room (like "auto")
    base = [vrams[i] - shares[i] - reserves[i] - SPLIT_CARD - (MTP_GIB + extra if i == n - 1 else 0) for i in range(n)]
    tot = sum(max(b, 0.1) for b in base)
    L = [max(3, round(layers * max(b, 0.1) / tot)) for b in base]
    L[-1] = layers - sum(L[:-1])
    cards, host_ex = [], 0.0
    for i in range(n):
        f = L[i] / layers
        kv_c = kv_full * f if window == 0 else min(kv_full * f, KV_KIB[kv] * window / 2 ** 20 * f)
        fixed = shares[i] + reserves[i] + SPLIT_CARD + de * f + kv_c + (MTP_GIB + extra if i == n - 1 else 0)
        room = vrams[i] - fixed
        res = max(0.0, min(1.0, room / (ex * f)))
        host_ex += ex * f * (1 - res)
        cards.append(dict(layers=L[i], fixed=fixed, kv=kv_c, room=room, res=res, used=fixed - reserves[i] + ex * f * res))
    if mode == 'arena':
        host_ex = ex if os_ != 'windows' else ex          # the arena holds every expert in RAM (Windows pins only 8 GiB of it)
    kv_host = 0.0 if window == 0 else max(0.0, kv_full - sum(c['kv'] for c in cards))
    eng = ple_gib if ple == 'ram' else 0.0
    host = host_ex + kv_host + conv + OVERHEAD_PROC + eng
    return dict(cards=cards, host=host, host_ex=host_ex, kv_host=kv_host, eng=eng,
                commit=host + sum(c['used'] for c in cards) if os_ == 'windows' else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vram-gib', type=float, nargs='+', default=[15.92, 15.92], help='usable GiB per GPU (16,303 MiB = 15.92)')
    ap.add_argument('--display-gpu', type=int, default=0, help='GPU driving the display (-1: none)')
    ap.add_argument('--display-share-gib', type=float, help='VRAM the desktop takes on that GPU (default Windows 1.9, Linux 0.5)')
    ap.add_argument('--ram-avail-gib', type=float, default=24.0, help='RAM AVAILABLE with your normal apps open (32 GB machine: ~22-26)')
    ap.add_argument('--commit-headroom-gib', type=float, help='Windows: commit limit minus committed at rest (detect_hardware.py)')
    ap.add_argument('--os', choices=('windows', 'linux'), default='windows')
    ap.add_argument('--model', choices=sorted(MODELS) + ['custom'], default='gsq-iq3xxs')
    ap.add_argument('--experts-gib', type=float); ap.add_argument('--dense-gib', type=float)
    ap.add_argument('--kv-kib', type=float, help='custom model: KV KiB per token (all attention layers)')
    ap.add_argument('--layers', type=int, default=40)
    ap.add_argument('--kv', choices=sorted(KV_KIB), default='int8')
    ap.add_argument('--contexts', type=int, nargs='+', default=[65536, 262144, 524288, 1048576])
    ap.add_argument('--engram', choices=sorted(ENGRAM), default='q8_0'); ap.add_argument('--engram-io', choices=('direct', 'ram'), default='direct')
    ap.add_argument('--expert-mode', choices=('resident', 'arena'), default='resident',
                    help='resident = --resident-experts (RAM holds only experts the GPU lacks); arena = all experts pinned in RAM')
    ap.add_argument('--conv-cache-gib', type=float, default=0.5, help='--conversation-cache-mib per engine, in GiB')
    a = ap.parse_args()
    model = MODELS.get(a.model) or (a.experts_gib, a.dense_gib, 0.0)
    if a.kv_kib: KV_KIB[a.kv] = a.kv_kib
    n = len(a.vram_gib)
    share = a.display_share_gib if a.display_share_gib is not None else (1.9 if a.os == 'windows' else 0.5)
    shares = [share if i == a.display_gpu else 0.0 for i in range(n)]
    reserves = [1.0 if i == a.display_gpu else 0.5 for i in range(n)]
    ple_gib = ENGRAM[a.engram]
    budget = a.ram_avail_gib - 2.0
    print(f'{n} GPUs {a.vram_gib} GiB (display on GPU {a.display_gpu}, share {share} GiB), RAM available {a.ram_avail_gib} GiB '
          f'(keep 2 GiB free -> budget {budget:.1f}), {a.os}, model {a.model} experts {model[0]} GiB dense {model[1]} GiB, '
          f'{a.kv} KV, Engram {a.engram} {a.engram_io}, experts {a.expert_mode}\n')
    if a.engram_io == 'ram':
        print('NOTE: --ple-io ram locks a private Engram copy in EVERY engine process: two instances = two copies.\n')

    def verdict(host, commit, res_list):
        bad = []
        if host > budget: bad.append(f'host {host:.1f} > {budget:.1f} GiB')
        if commit and a.commit_headroom_gib and commit > a.commit_headroom_gib - 1.5: bad.append('commit')
        if min(res_list) < 0.5: bad.append(f'only {min(res_list):.0%} experts on a GPU')
        if min(res_list) <= 0.0: bad.append('no room')
        return 'OK' if not bad else 'NO: ' + ', '.join(bad)

    print('MODE A - one independent instance per GPU (each GPU needs its own copy of dense weights, drafter and KV)')
    for ctx in a.contexts:
        for window in (20480, 0):
            ps = [plan_single(a.vram_gib[i], shares[i], reserves[i], model, ctx, a.kv, window, a.expert_mode, a.conv_cache_gib,
                              a.engram_io, ple_gib, a.os) for i in range(n)]
            host = sum(p['host'] for p in ps)
            commit = sum(p['commit'] for p in ps) if a.os == 'windows' else None
            print(f'  ctx {ctx:>8,} KV {"all on GPU" if window == 0 else "window 20480/GPU"}: '
                  + ' | '.join(f'GPU{i} fixed {p["fixed"]:.1f} experts {p["res"]:.0%}' for i, p in enumerate(ps))
                  + f' | host {host:.1f} GiB (experts {sum(p["host_ex"] for p in ps):.1f}, KV {sum(p["kv_host"] for p in ps):.1f})'
                  + (f' commit~{commit:.0f}' if commit else '') + f'  -> {verdict(host, commit, [p["res"] for p in ps])}')
    print('\nMODE B/C - one model layer-split over all GPUs (each card: its layers, its experts, its KV share; last card + MTP)')
    for ctx in a.contexts:
        for window in (20480, 0):
            p = plan_split(a.vram_gib, shares, reserves, model, ctx, a.kv, window, a.expert_mode, a.conv_cache_gib,
                           a.engram_io, ple_gib, a.os, a.layers)
            print(f'  ctx {ctx:>8,} KV {"all on GPU" if window == 0 else "window 20480"}: '
                  + ' | '.join(f'GPU{i} L{c["layers"]} fixed {c["fixed"]:.1f} (KV {c["kv"]:.1f}) experts {c["res"]:.0%}' for i, c in enumerate(p['cards']))
                  + f' | host {p["host"]:.1f} GiB (experts {p["host_ex"]:.1f}, KV {p["kv_host"]:.1f})'
                  + (f' commit~{p["commit"]:.0f}' if p['commit'] else '') + f'  -> {verdict(p["host"], p["commit"], [c["res"] for c in p["cards"]])}')
    print('\nDisk (final, one model, shared by every instance and mode): GSQ ~39 GB, IQ4_XS ~33 GB, Q4_K_XL ~47 GB, Q6+BF16 mix ~57 GB;'
          ' peak during preparation ~57 / 55 / 74 / 123 GB. Both instances of Mode A read the SAME files (no second copy).')
    print('Assumptions: SINGLE_FIXED 0.7 GiB (measured), SPLIT_CARD 2.0 GiB per card (Strata doc), OVERHEAD_PROC 4.5 GiB per engine'
          ' (measured on one desktop run), WDDM pins at most 8 GiB of an arena on multi-GPU (doc). Confirm every row with a load test.')


if __name__ == '__main__':
    main()
