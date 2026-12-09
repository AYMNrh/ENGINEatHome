#!/usr/bin/env python3
"""Inventory the machine before choosing a model or engine (Windows and Linux, standard library + nvidia-smi).

Reports: GPU name, compute capability (architecture), total/used/free VRAM, driver, CUDA version the driver supports,
PCIe generation/width (current and maximum), approximate memory bandwidth (table lookup), power limit; CPU; physical
RAM and available RAM; Windows commit limit / Linux swap; RLIMIT_MEMLOCK (Linux); free disk space of the given paths and
whether they are SSDs; OS; installed toolchains and engines (nvcc, python, strata, llama-server, docker, wsl).

  python detect_hardware.py [--paths D:/models D:/strata] [--json hardware.json]
The JSON is the input of feasibility.py.
"""
import argparse, ctypes, json, os, platform, re, shutil, subprocess, sys
from pathlib import Path

WIN = os.name == 'nt'
# Peak memory bandwidth (GB/s), public specifications. Used for decode ceilings, not measured here.
BANDWIDTH = {'RTX 5090': 1792, 'RTX 5080': 960, 'RTX 5070 Ti': 896, 'RTX 5070': 672, 'RTX 5060 Ti': 448,
             'RTX 4090': 1008, 'RTX 4080 SUPER': 736, 'RTX 4080': 717, 'RTX 4070 Ti SUPER': 672, 'RTX 4070 Ti': 504,
             'RTX 4070 SUPER': 504, 'RTX 4070': 504, 'RTX 4060 Ti': 288, 'RTX 4060': 272,
             'RTX 3090 Ti': 1008, 'RTX 3090': 936, 'RTX 3080 Ti': 912, 'RTX 3080': 760, 'RTX 3070': 448, 'RTX 3060': 360,
             'RTX 2080 Ti': 616, 'RTX 2080 SUPER': 496, 'RTX 2080': 448, 'RTX 2070': 448, 'TITAN RTX': 672,
             'RTX A6000': 768, 'RTX 6000 Ada': 960, 'A100': 1555, 'H100': 3350, 'L40S': 864, 'V100': 900, 'P100': 732}
ARCH = {'6': 'Pascal', '7.0': 'Volta', '7.5': 'Turing', '8.0': 'Ampere (A100)', '8.6': 'Ampere', '8.9': 'Ada Lovelace',
        '9.0': 'Hopper', '10': 'Blackwell (data center)', '12': 'Blackwell (consumer)'}


def run(cmd, timeout=20):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ''


def gpus():
    q = 'name,compute_cap,memory.total,memory.used,memory.free,driver_version,pcie.link.gen.current,pcie.link.gen.max,' \
        'pcie.link.width.current,pcie.link.width.max,power.limit,power.max_limit'
    out = run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'])
    cuda = re.search(r'CUDA (?:UMD )?Version:\s*([\d.]+)', run(['nvidia-smi']))
    res = []
    for line in out.splitlines():
        v = [x.strip() for x in line.split(',')]
        if len(v) < 12: continue
        name, cc = v[0], v[1]
        arch = ARCH.get(cc) or ARCH.get(cc.split('.')[0], 'unknown')
        bw = next((b for k, b in sorted(BANDWIDTH.items(), key=lambda kv: -len(kv[0])) if k in name), None)
        res.append(dict(name=name, compute_capability=cc, sm=f'sm_{cc.replace(".", "")}', architecture=arch,
                        vram_total_mib=int(v[2]), vram_used_mib=int(v[3]), vram_free_mib=int(v[4]), driver=v[5],
                        driver_cuda=cuda.group(1) if cuda else None, pcie_gen_current=v[6], pcie_gen_max=v[7],
                        pcie_width_current=v[8], pcie_width_max=v[9], power_limit_w=v[10], power_max_w=v[11],
                        memory_bandwidth_gbs=bw,
                        notes=('BF16 tensor cores: no (BF16 runs through FP16/FP32 paths)' if cc.startswith('7') else
                               'BF16 tensor cores: yes' + ('; NVFP4: yes' if cc.startswith(('10', '12')) else ''))))
    return res


def memory():
    if WIN:
        class MS(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                        ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        G = 2 ** 30
        return dict(ram_total_gib=round(m.ullTotalPhys / G, 1), ram_available_gib=round(m.ullAvailPhys / G, 1),
                    commit_limit_gib=round(m.ullTotalPageFile / G, 1), commit_used_gib=round((m.ullTotalPageFile - m.ullAvailPageFile) / G, 1),
                    commit_headroom_gib=round(m.ullAvailPageFile / G, 1),
                    note='On Windows the binding limit is usually COMMIT, not physical RAM: WDDM charges the GPU allocation '
                         'to commit, and pinned arenas / locked Engram are private commit.')
    info = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':'); info[k] = int(v.split()[0]) / 2 ** 20
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        memlock = 'unlimited' if soft == resource.RLIM_INFINITY else f'{soft // 1024} KiB'
    except Exception:
        memlock = '?'
    return dict(ram_total_gib=round(info['MemTotal'], 1), ram_available_gib=round(info['MemAvailable'], 1),
                swap_total_gib=round(info['SwapTotal'], 1), swap_used_gib=round(info['SwapTotal'] - info['SwapFree'], 1),
                memlock=memlock, note='Locking the Engram in RAM (--ple-io ram) needs memlock = unlimited.')


def disk(paths):
    res = []
    for p in paths:
        p = Path(p)
        q = p
        while not q.exists() and q != q.parent: q = q.parent
        u = shutil.disk_usage(q)
        kind = '?'
        if WIN:
            letter = str(q.resolve())[0]
            kind = run(['powershell', '-NoProfile', '-Command',
                        f"(Get-Partition -DriveLetter {letter} | Get-Disk | Get-PhysicalDisk).MediaType"]) or '?'
        else:
            dev = run(['df', '--output=source', str(q)]).splitlines()[-1:]
            name = re.sub(r'^/dev/', '', dev[0]) if dev else ''
            base = re.sub(r'p?\d+$', '', name)
            rot = Path(f'/sys/block/{base}/queue/rotational')
            kind = ('HDD' if rot.read_text().strip() == '1' else 'SSD') if rot.exists() else '?'
        res.append(dict(path=str(p), free_gib=round(u.free / 2 ** 30, 1), total_gib=round(u.total / 2 ** 30, 1), media=kind))
    return res


def tools():
    found = {}
    for t in ('nvcc', 'python3', 'python', 'strata', 'strata.exe', 'llama-server', 'docker', 'wsl', 'git', 'curl'):
        p = shutil.which(t)
        if p: found[t] = p
    if 'nvcc' in found:
        m = re.search(r'release ([\d.]+)', run(['nvcc', '--version']))
        found['nvcc_version'] = m.group(1) if m else '?'
    return found


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--paths', nargs='*', default=[os.getcwd()], help='folders you intend to use for models and runtimes')
ap.add_argument('--json', help='write the inventory here')
a = ap.parse_args()
cpu = platform.processor() or ''
if WIN:
    cpu = run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name']) or cpu
else:
    cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), cpu)
inv = dict(os=f'{platform.system()} {platform.release()} ({platform.version()})', cpu=cpu, cpu_threads=os.cpu_count(),
           python=sys.version.split()[0], gpus=gpus(), memory=memory(), disks=disk(a.paths), tools=tools(),
           wsl=bool(os.environ.get('WSL_DISTRO_NAME')))
if not inv['gpus']:
    print('WARNING: nvidia-smi found no NVIDIA GPU (driver missing?). The validated configurations need an NVIDIA GPU.')
for g in inv['gpus']:
    print(f"GPU  {g['name']}  {g['sm']} {g['architecture']}  VRAM {g['vram_total_mib']} MiB (free {g['vram_free_mib']})  "
          f"driver {g['driver']} (CUDA {g['driver_cuda']})  PCIe gen{g['pcie_gen_current']}/{g['pcie_gen_max']} "
          f"x{g['pcie_width_current']}/{g['pcie_width_max']}  ~{g['memory_bandwidth_gbs'] or '?'} GB/s  power limit {g['power_limit_w']} W")
    print(f"     {g['notes']}")
m = inv['memory']
print('RAM ', {k: v for k, v in m.items() if k != 'note'}); print('     ' + m['note'])
for d in inv['disks']:
    print(f"DISK {d['path']}: {d['free_gib']} GiB free of {d['total_gib']} ({d['media']})")
print('CPU ', inv['cpu'], f"({inv['cpu_threads']} threads)", '| OS', inv['os'], '| WSL' if inv['wsl'] else '')
print('TOOLS', inv['tools'])
if inv['wsl']:
    print('NOTE: running inside WSL2. Native Windows Strata started 3.6x faster and prefilled 24-46 % faster in our tests.')
if a.json:
    Path(a.json).write_text(json.dumps(inv, indent=1), encoding='utf-8'); print('wrote', a.json)
