#!/usr/bin/env python3
"""Will a Qwen4-35B-A3B configuration fit this machine? Run this BEFORE downloading anything.

Estimates, per candidate: GPU expert residency, host RAM, Windows commit, disk during download + conversion (peak) and
after cleanup (final). The model is calibrated on the campaign's measurements (see references/memory-estimation.md):
  * VRAM: dense + MTP + KV window + workspace overhead ~3.6-4.2 GiB, plus --vram-reserve-mib, plus the OS share
    (Windows took ~1.9 GB of a 16 GB card); the rest holds routed experts (the expert cache).
  * Host RAM, arena mode (Windows desktop default): all experts pinned + KV + ~4.5 GiB (+ Engram if --ple-io ram).
    Resident mode (--resident-experts, Linux server): Engram (if ram) + KV + the experts the GPU does not hold + ~9.5 GiB.
  * KV per token: int8 ~10.6 KiB, q4_0 ~5.6 KiB, fp16 ~21 KiB (Qwen4: 10 sparse-attention layers x 2 KV heads x 256).
  * Windows commit: host RAM + the VRAM the GPU uses (WDDM charges it) + ~1 GiB.
Estimates are +-10-15 %; leave headroom. The measured footprint of each validated profile is printed next to it.

  python feasibility.py --hardware hardware.json             (from detect_hardware.py --json)
  python feasibility.py --vram-gib 16 --ram-gib 64 --disk-free-gib 120 --os windows
"""
import argparse, json

GIB = 2 ** 30
# experts / dense GiB (GGUF headers), downloads GB (exact upstream sizes / 1e9), conversion outputs GB
WEIGHTS = {
    'gsq-iq3xxs': dict(experts=11.3, dense=2.4, shard1=15.54, trunk=15.05, pack=1.87),
    'gsq-iq3s': dict(experts=12.2, dense=2.4, shard1=16.61, trunk=16.1, pack=1.87),
    'ud-iq4xs': dict(experts=16.25, dense=2.30, shard1=20.52, trunk=19.9, pack=0.8),
    'ud-q4kxl': dict(experts=19.92, dense=2.54, shard1=24.72, trunk=24.13, pack=0.78),
    'mixq6': dict(experts=23.55, dense=3.37, shard1=30.45, trunk=31.0, pack=3.6, extra=31.9 + 1.9,   # mixed shard + donor ranges
                  vram_extra=2.6),   # BF16 dense projections also get native copies on the GPU (measured)
}
ENGRAM = {'q8_0': dict(gib=20.27, gb=21.76), 'iq4_nl': dict(gib=10.73, gb=11.52)}
KV = {'int8': 10.6, 'q4_0': 5.6, 'fp16': 21.2}   # KiB per token
MTP = dict(download_gb=2.01, pack_gb=0.52, vram_gib=0.83)
CANDIDATES = [  # name, weights, engram, engram io, kv, context, mode, reserve MiB, measured footprint
    ('desktop-gsq-fast', 'gsq-iq3xxs', 'q8_0', 'direct', 'int8', 262144, 'arena', 1024,
     'measured RTX 5070 Ti/64 GB: VRAM 14.1 GB, engine RAM 21.6 GiB, peak commit 93.7 of 100.8 GiB'),
    ('desktop-q4kxl', 'ud-q4kxl', 'q8_0', 'direct', 'int8', 262144, 'arena', 1024,
     'measured: VRAM 14.1 GB, engine RAM 26.5 GiB, peak commit 92.7 GiB (an idle 5 GB app had to be stopped)'),
    ('desktop-max-intelligence', 'mixq6', 'q8_0', 'direct', 'int8', 262144, 'arena', 512,
     'measured: VRAM 15.3 GB, engine private 47.0 GiB, peak commit 89-91 GiB; dedicated GPU only'),
    ('desktop-max-context (1M)', 'mixq6', 'q8_0', 'direct', 'q4_0', 1048576, 'arena', 1024,
     'measured at 1,020,043 tokens: peak commit 92.2 GiB, min available 8.5 GiB, engine private 48.3 GiB'),
    ('server-iq4xs', 'ud-iq4xs', 'iq4_nl', 'ram', 'int8', 262144, 'resident', 512,
     'measured RTX 2080 Ti 22 GB/32 GB: VRAM 21.3 GB, engine RSS 21.6-23.1 GiB, all 10,240 experts on the GPU'),
    ('server-long-context (1M)', 'ud-iq4xs', 'iq4_nl', 'ram', 'q4_0', 1048576, 'resident', 512,
     'measured: VRAM 21.45 GB, engine RSS 26.8 GiB, min available 4.1 GB, 70 MiB swapped in 36 min'),
]


def estimate(c, hw):
    name, w, eng, eio, kv, ctx, mode, reserve, measured = c
    W, E = WEIGHTS[w], ENGRAM[eng]
    kv_gib = KV[kv] * ctx / 2 ** 20
    overhead = 3.9 + MTP['vram_gib'] - 0.83   # dense + MTP + KV window + workspace (calibrated)
    gpu_for_experts = hw['vram_gib'] - hw['os_vram_gib'] - reserve / 1024 - overhead - (W['dense'] - 2.4) - W.get('vram_extra', 0)
    resident = max(0.0, min(1.0, gpu_for_experts / W['experts']))
    if mode == 'arena':
        ram = W['experts'] + kv_gib + 4.5 + (E['gib'] if eio == 'ram' else 0)
    else:
        ram = (E['gib'] if eio == 'ram' else 0) + kv_gib + W['experts'] * (1 - resident) + 9.5
    vram_used = hw['os_vram_gib'] + overhead + W['experts'] * resident + reserve / 1024 * 0.3
    commit = ram + vram_used + 1.0 if hw['os'] == 'windows' else None
    final_disk = W['trunk'] + W['pack'] + E['gb'] + MTP['pack_gb']
    peak_disk = W['shard1'] + E['gb'] + MTP['download_gb'] + W['trunk'] + W['pack'] + MTP['pack_gb'] + W.get('extra', 0)
    problems = []
    if resident < 0.2: problems.append(f'only {resident:.0%} of experts fit on the GPU (expect slow decode)')
    if ram > hw['ram_avail_gib'] - 2: problems.append(f'host RAM {ram:.1f} GiB > available {hw["ram_avail_gib"]:.1f} - 2 GiB headroom')
    if commit and hw.get('commit_headroom_gib') is not None and commit > hw['commit_headroom_gib'] - 1.5:
        problems.append(f'Windows commit need ~{commit:.1f} GiB > current commit headroom {hw["commit_headroom_gib"]:.1f} - 1.5 GiB')
    if peak_disk > hw['disk_free_gb'] - 10: problems.append(f'disk peak {peak_disk:.0f} GB > free {hw["disk_free_gb"]:.0f} - 10 GB')
    if eio == 'ram' and hw['os'] == 'linux' and hw.get('memlock') not in (None, 'unlimited'):
        problems.append('memlock is not unlimited: the Engram would not be locked')
    return dict(candidate=name, expert_residency=round(resident, 2), host_ram_gib=round(ram, 1), vram_gib=round(vram_used, 1),
                windows_commit_gib=round(commit, 1) if commit else None, disk_peak_gb=round(peak_disk), disk_final_gb=round(final_disk),
                verdict='OK' if not problems else 'NO / RISKY', problems=problems, measured=measured)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--hardware', help='JSON from detect_hardware.py')
ap.add_argument('--vram-gib', type=float); ap.add_argument('--ram-gib', type=float, help='RAM AVAILABLE for the engine')
ap.add_argument('--disk-free-gb', type=float); ap.add_argument('--os', choices=('windows', 'linux'))
ap.add_argument('--os-vram-gib', type=float, help='VRAM already used by the desktop/other apps (default: measured or 0)')
ap.add_argument('--json', help='write the table here')
a = ap.parse_args()
hw = {}
if a.hardware:
    inv = json.load(open(a.hardware, encoding='utf-8'))
    g = inv['gpus'][0]; m = inv['memory']
    hw = dict(vram_gib=g['vram_total_mib'] / 1024, os_vram_gib=g['vram_used_mib'] / 1024, ram_avail_gib=m['ram_available_gib'],
              disk_free_gb=max(d['free_gib'] for d in inv['disks']) * GIB / 1e9, os='windows' if 'Windows' in inv['os'] else 'linux',
              commit_headroom_gib=m.get('commit_headroom_gib'), commit_used_gib=m.get('commit_used_gib'), memlock=m.get('memlock'))
for k, v in (('vram_gib', a.vram_gib), ('ram_avail_gib', a.ram_gib), ('disk_free_gb', a.disk_free_gb), ('os', a.os), ('os_vram_gib', a.os_vram_gib)):
    if v is not None: hw[k] = v
hw.setdefault('os_vram_gib', 1.9 if hw.get('os') == 'windows' else 0.0)
if hw['os_vram_gib'] > 4 and a.os_vram_gib is None:
    print(f"WARNING: {hw['os_vram_gib']:.1f} GiB of VRAM is already in use - is an inference engine loaded? Stop it and re-run "
          "detect_hardware.py, or pass --os-vram-gib with the desktop's normal share (Windows: ~1-2 GiB).\n")
missing = [k for k in ('vram_gib', 'ram_avail_gib', 'disk_free_gb', 'os') if k not in hw]
if missing:
    raise SystemExit(f'missing inputs: {missing} (pass --hardware hardware.json or the explicit flags)')
print(f"machine: VRAM {hw['vram_gib']:.1f} GiB (OS/apps {hw['os_vram_gib']:.1f}), RAM available {hw['ram_avail_gib']:.1f} GiB, "
      f"disk free {hw['disk_free_gb']:.0f} GB, {hw['os']}\n")
rows = [estimate(c, hw) for c in CANDIDATES]
for r in rows:
    print(f"{r['verdict']:10s} {r['candidate']:26s} experts on GPU {r['expert_residency']:4.0%}  VRAM ~{r['vram_gib']:4.1f} GiB  "
          f"host RAM ~{r['host_ram_gib']:4.1f} GiB" + (f"  commit ~{r['windows_commit_gib']:.0f} GiB" if r['windows_commit_gib'] else '') +
          f"  disk peak {r['disk_peak_gb']} GB / final {r['disk_final_gb']} GB")
    for p in r['problems']: print(f"{'':11s}- {p}")
    print(f"{'':11s}({r['measured']})")
print('\nResidency matters more than nominal precision: a configuration whose experts all fit on the GPU usually beats a '
      'higher-bit one that streams experts over PCIe. Validate any estimate with a short load test before downloading more.')
if a.json:
    json.dump(dict(hardware=hw, candidates=rows), open(a.json, 'w'), indent=1)
