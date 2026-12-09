# Hardware discovery and topology

What to find out about a multi-GPU machine before planning anything, and how. All commands are read-only.
`scripts/hardware-audit/gpu_topology_audit.py` collects most of it in one run (`--json audit.json` to keep it).

## Checklist

| Item | How | Why it matters |
|---|---|---|
| GPU model, VRAM, compute capability | `nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv` | engine build (sm_120 for RTX 50), per-card budget |
| UUID and PCI bus id | `nvidia-smi -L`, `--query-gpu=uuid,pci.bus_id` | stable identity; indices can change when cards are moved |
| Which card drives the display | `--query-gpu=display_active` | the desktop takes 0.5-2 GB there and adds WDDM pressure |
| PCIe generation and width, current and max | `--query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max` | expert misses, KV streaming and split hand-offs cross this link |
| Topology between cards | `nvidia-smi topo -m` | PIX/PXB/PHB/NODE/SYS: how far apart the cards are |
| Peer-to-peer support | `nvidia-smi topo -p2p r` (Linux) | needed by tensor-parallel engines; not by Strata's layer split |
| Power limit / max, temperature | `--query-gpu=power.limit,power.max_limit,temperature.gpu` | two cards under load: PSU, cooling, throttling |
| CPU, board, NUMA nodes | Windows `Get-CimInstance Win32_Processor / Win32_BaseBoard`; Linux `lscpu`, `/sys/class/dmi/id/` | lane layout (CPU vs chipset slots), threads for host work |
| RAM, available RAM | Windows `Get-Counter '\Memory\Available MBytes'`; Linux `/proc/meminfo` | host budget for experts, KV windows, caches |
| Windows commit limit / committed | `Get-Counter '\Memory\Commit Limit','\Memory\Committed Bytes'` | WDDM charges GPU memory to commit |
| Linux swap, memlock | `/proc/meminfo`, `ulimit -l` | pinned memory needs memlock; swap use = invalid run |
| Disks, free space, type | `Get-PSDrive` / `df -h`, `lsblk -d -o name,rota,model` | direct-read Engram and expert reads come from the SSD |
| Driver version | `nvidia-smi` | engine packages need a minimum driver (CUDA 13 builds: R580+) |

## PCIe on consumer boards

- Typical desktop CPUs give **16 lanes** to graphics. With two cards the board either splits them **x8 + x8** (both
  slots wired to the CPU) or leaves **x16 + x4**, where the second slot hangs off the **chipset** and shares the chipset
  uplink with SSDs, USB and network. The audit flags asymmetric widths.
- PCIe 5.0 x8 ≈ PCIe 4.0 x16 ≈ 25-28 GB/s achievable per direction; 4.0 x4 ≈ 6-7 GB/s. The RTX 5070 Ti is a PCIe 5.0
  x16 card.
- Idle cards drop their link to gen1 to save power: **read the link under load** (`--bandwidth`, or the
  `pcie.link.gen.current` column while a benchmark runs).
- What crosses PCIe in our use: expert misses (cache + arena mode), KV windows streamed from pinned RAM, prompt
  chunks, and split hand-offs (small). A card that holds all its experts and its KV barely uses the link during decode.
- **Rule of thumb:** the card on the narrower or chipset link should be the one with nothing to stream: give it fewer
  layers in a split, or make sure its instance keeps all experts resident in Mode A.

## The display card

- Windows and its compositor use VRAM on the card that drives a monitor (measured on our desktop: ~1.9 GB with a few
  apps open). Browsers and video use more.
- If the CPU has an integrated GPU, plugging the monitor into the motherboard frees both cards (a BIOS "primary
  display" setting may be needed: the owner's decision).
- Otherwise give the display card the larger `--vram-reserve-mib` and, in a split, fewer layers
  (`--vram-reserve-later-mib` exists for the later cards [DOC]).

## P2P and NVLink

- GeForce RTX 50 cards have no NVLink. P2P over PCIe may be reported unsupported, especially under Windows/WDDM.
- Strata's layer split hands activations over through pinned host memory and does **not** need P2P [DOC]. P2P matters
  for tensor-parallel engines (vLLM, SGLang, llama.cpp row split).

## Measuring bandwidth

- `gpu_topology_audit.py --bandwidth` (needs PyTorch with CUDA): pinned host→device and device→host GB/s per card,
  card-to-card copy GB/s, P2P access flag, and the link negotiated under that load.
- Without PyTorch: NVIDIA `cuda-samples` → `bandwidthTest` and `p2pBandwidthLatencyTest` (build from source).
- Expect per-card pinned H2D close to the link's practical rate; a card far below its sibling is on a narrower path.

## Power, cooling and the PSU

- Software cannot read PSU capacity. Two RTX 5070 Ti draw up to ~2x300 W at stock limits plus the CPU: check the PSU
  label and cabling (each card on its own 12V-2x6 / PCIe cables as the manufacturer specifies).
- Two cards stacked in adjacent slots heat each other. Watch temperatures and clocks during stage 4 (together); a card
  that throttles shows as one endpoint slowing down only when both run.
- Power limits are a legitimate tuning tool (our Linux server runs a 2080 Ti at 175 W) but change them only with the
  owner's authorization, and record the value with every measurement.

## Windows vs Linux on two GPUs

| | Windows (WDDM) | Linux |
|---|---|---|
| GPU memory accounting | charged to system commit (RAM + page file) | separate from host RAM |
| Pinned memory | `VirtualLock` / `cudaHostRegister`, 4 KB pages; Strata pins at most 8 GiB of an expert arena on multi-GPU (`STRATA_ARENA_PIN_GIB`) [DOC] | memlock limit; set `LimitMEMLOCK=infinity` for the service |
| Display | usually on one of the cards | can run headless (no display share at all) |
| Validated by us | single RTX 5070 Ti | single RTX 2080 Ti |

With 32 GB of RAM and two busy 16 GB cards, Linux leaves noticeably more headroom. That is a recommendation for the
owner to weigh, not something to change unasked.

## Record this with every result

Card index + UUID + bus id, link (gen/width under load), display attached, driver, engine version, power limit, RAM
available at start, OS. Without it, two results from "the same machine" cannot be compared.
