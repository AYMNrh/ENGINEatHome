#!/usr/bin/env python3
"""Multi-GPU hardware audit: what each GPU really has, how it is connected, and what the host can spare.

  python gpu_topology_audit.py [--json audit.json] [--bandwidth]      (--bandwidth needs PyTorch with CUDA; optional)

Reports, per GPU: index, UUID, name, compute capability, VRAM total/used/free, whether it drives a display, PCIe
generation and width (current AND maximum), bus id, temperature, power limit / max; topology matrix (nvidia-smi topo -m)
and peer-to-peer read support (topo -p2p r, Linux); CPU, motherboard, NUMA nodes, RAM, Windows commit or Linux swap,
memlock; disks. Warnings: asymmetric links (x16 + x4 is common on consumer boards: the x4 slot usually hangs off the
chipset), a GPU that drives the display (less free VRAM and WDDM pressure), links that negotiated below their maximum
(re-check UNDER LOAD: idle cards drop to gen1), no P2P (fine for Strata's layer split, which hands activations over
through pinned RAM; it matters for tensor-parallel engines).
--bandwidth: measures pinned host->device and device->host GB/s per GPU and GPU0<->GPU1 copy GB/s with PyTorch, while
sampling the negotiated PCIe link under that load. Without PyTorch use NVIDIA's cuda-samples bandwidthTest /
p2pBandwidthLatencyTest (see references/hardware-topology.md).
Read-only; changes nothing. Standard library + nvidia-smi.
"""
import argparse, json, os, platform, re, shutil, subprocess, sys, threading, time

WIN = os.name == 'nt'


def sh(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as e:
        return f'<{type(e).__name__}>'


def gpus():
    q = ('index,uuid,name,compute_cap,memory.total,memory.used,memory.free,display_active,display_mode,pcie.link.gen.current,'
         'pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,pci.bus_id,temperature.gpu,power.limit,power.max_limit,driver_version')
    keys = q.split(',')
    rows = []
    for l in sh(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits']).splitlines():
        v = [x.strip() for x in l.split(',')]
        if len(v) == len(keys):
            rows.append(dict(zip(keys, v)))
    return rows


def host():
    h = dict(os=f'{platform.system()} {platform.release()}', cpu_threads=os.cpu_count())
    if WIN:
        ps = lambda c: sh(['powershell', '-NoProfile', '-Command', c])
        h['cpu'] = ps('(Get-CimInstance Win32_Processor).Name')
        h['board'] = ps('$b=Get-CimInstance Win32_BaseBoard; "$($b.Manufacturer) $($b.Product)"')
        h['ram_gib'] = ps('[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)')
        c = ps("(Get-Counter '\\Memory\\Committed Bytes','\\Memory\\Commit Limit','\\Memory\\Available MBytes').CounterSamples.CookedValue").split()
        if len(c) == 3:
            h.update(commit_used_gib=round(float(c[0]) / 2 ** 30, 1), commit_limit_gib=round(float(c[1]) / 2 ** 30, 1),
                     ram_avail_gib=round(float(c[2]) / 1024, 1))
        h['numa_nodes'] = ps('(Get-CimInstance Win32_NumaNode -ErrorAction SilentlyContinue | Measure-Object).Count')
    else:
        h['cpu'] = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?')
        b = lambda f: open(f'/sys/class/dmi/id/{f}').read().strip() if os.path.exists(f'/sys/class/dmi/id/{f}') else '?'
        h['board'] = f'{b("board_vendor")} {b("board_name")}'
        mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
        h.update(ram_gib=round(mi['MemTotal'] / 2 ** 20, 1), ram_avail_gib=round(mi['MemAvailable'] / 2 ** 20, 1),
                 swap_gib=round(mi['SwapTotal'] / 2 ** 20, 1), swap_used_gib=round((mi['SwapTotal'] - mi['SwapFree']) / 2 ** 20, 2))
        h['numa'] = sh(['lscpu']) if shutil.which('lscpu') else '?'
        h['numa'] = '\n'.join(l for l in h['numa'].splitlines() if 'NUMA' in l)
        h['memlock'] = sh(['bash', '-c', 'ulimit -l'])
    return h


def bandwidth(n_gpus):
    try:
        import torch
    except ImportError:
        return {'note': 'PyTorch not installed: use cuda-samples bandwidthTest / p2pBandwidthLatencyTest'}
    if not torch.cuda.is_available():
        return {'note': 'PyTorch has no CUDA'}
    res, size = {}, 512 * 2 ** 20
    links = {}
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            for l in sh(['nvidia-smi', '--query-gpu=index,pcie.link.gen.current,pcie.link.width.current', '--format=csv,noheader,nounits']).splitlines():
                i, g, w = [x.strip() for x in l.split(',')]
                links[i] = max(links.get(i, ('0', '0')), (g, w))
            time.sleep(0.3)
    t = threading.Thread(target=sampler); t.start()
    try:
        host_buf = torch.empty(size, dtype=torch.uint8).pin_memory()
        for i in range(torch.cuda.device_count()):
            dev = torch.empty(size, dtype=torch.uint8, device=f'cuda:{i}')
            for name, fn in (('h2d', lambda: dev.copy_(host_buf, non_blocking=True)), ('d2h', lambda: host_buf.copy_(dev, non_blocking=True))):
                fn(); torch.cuda.synchronize(i)
                t0 = time.time()
                for _ in range(10): fn()
                torch.cuda.synchronize(i)
                res[f'gpu{i}_{name}_GBs'] = round(10 * size / (time.time() - t0) / 1e9, 1)
            del dev
        if torch.cuda.device_count() >= 2:
            res['p2p_access_0_to_1'] = torch.cuda.can_device_access_peer(0, 1)
            a, b = torch.empty(size, dtype=torch.uint8, device='cuda:0'), torch.empty(size, dtype=torch.uint8, device='cuda:1')
            b.copy_(a); torch.cuda.synchronize(0); torch.cuda.synchronize(1)
            t0 = time.time()
            for _ in range(10): b.copy_(a)
            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
            res['gpu0_to_gpu1_GBs'] = round(10 * size / (time.time() - t0) / 1e9, 1)
    finally:
        stop.set(); t.join()
    res['pcie_link_under_load'] = {f'gpu{i}': f'gen{g} x{w}' for i, (g, w) in links.items()}
    return res


def warnings(gs):
    w = []
    widths = {g['index']: int(g['pcie.link.width.max'] or 0) for g in gs}
    if len(set(widths.values())) > 1:
        w.append(f'asymmetric PCIe widths {widths}: the narrower slot is often chipset-attached; expect slower expert '
                 'misses / prompt hand-offs on that GPU (keep it fully resident, or give it fewer layers)')
    for g in gs:
        if g['display_active'].lower() == 'enabled':
            w.append(f'GPU {g["index"]} drives a display: Windows/desktop takes VRAM there; give it the larger --vram-reserve-mib '
                     'or move the monitor to the iGPU or the other card')
        if g['pcie.link.gen.current'] != g['pcie.link.gen.max'] or g['pcie.link.width.current'] != g['pcie.link.width.max']:
            w.append(f'GPU {g["index"]} link now gen{g["pcie.link.gen.current"]} x{g["pcie.link.width.current"]} (max gen'
                     f'{g["pcie.link.gen.max"]} x{g["pcie.link.width.max"]}): idle power saving or a slot limit - re-check under load (--bandwidth)')
    if len(gs) < 2:
        w.append('only one NVIDIA GPU visible: multi-GPU modes do not apply (check the second card in nvidia-smi -L and the BIOS)')
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json'); ap.add_argument('--bandwidth', action='store_true')
    a = ap.parse_args()
    gs = gpus()
    out = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), gpus=gs, list=sh(['nvidia-smi', '-L']), topo=sh(['nvidia-smi', 'topo', '-m']),
               p2p_read=sh(['nvidia-smi', 'topo', '-p2p', 'r']), host=host(), disks=[], warnings=warnings(gs))
    for p in ([f'{c}:/' for c in 'CDEFGH' if os.path.exists(f'{c}:/')] if WIN else ['/', os.path.expanduser('~')]):
        u = shutil.disk_usage(p); out['disks'].append(dict(path=p, free_gb=round(u.free / 1e9), total_gb=round(u.total / 1e9)))
    if a.bandwidth:
        out['bandwidth'] = bandwidth(len(gs))
    for g in gs:
        print(f"GPU {g['index']} {g['name']} sm_{g['compute_cap'].replace('.', '')}  VRAM {g['memory.total']} MiB (free {g['memory.free']})  "
              f"display={g['display_active']}  PCIe gen{g['pcie.link.gen.current']}/{g['pcie.link.gen.max']} x{g['pcie.link.width.current']}/{g['pcie.link.width.max']}  "
              f"bus {g['pci.bus_id']}  {g['temperature.gpu']} C  limit {g['power.limit']}/{g['power.max_limit']} W  uuid {g['uuid'][:20]}...")
    print('\ntopology (nvidia-smi topo -m):\n' + out['topo'])
    print('\nP2P read (topo -p2p r):\n' + out['p2p_read'])
    print('\nhost:', json.dumps(out['host'], indent=1))
    print('disks:', out['disks'])
    if a.bandwidth: print('bandwidth:', out['bandwidth'])
    print('\nWARNINGS:' if out['warnings'] else '\nno warnings', *out['warnings'], sep='\n - ')
    print('\nNot detectable by software: PSU capacity and cable rating, case airflow. Two 5070 Ti draw up to 2x300 W at stock limits:'
          '\ncheck the PSU label (typically >= 850 W for two such cards plus a desktop CPU) before running both at full load.')
    if a.json:
        open(a.json, 'w').write(json.dumps(out, indent=1)); print('wrote', a.json)


if __name__ == '__main__':
    main()
