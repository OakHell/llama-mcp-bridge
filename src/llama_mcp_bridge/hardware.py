"""Cross-platform hardware profiler for llama-mcp-bridge."""

import dataclasses
import platform
import subprocess

__all__ = [
    "DeviceInfo",
    "HardwareSnapshot",
    "SystemProfile",
    "classify_vram_tier",
    "deduplicate_devices",
    "detect_devices",
    "detect_hardware",
    "get_hardware_snapshot",
]


@dataclasses.dataclass(frozen=True)
class DeviceInfo:
    """Represents a single compute/GPU device discovered on the host."""

    device_id: str
    name: str
    vendor: str
    backend: str  # cuda | vulkan | rocm | sycl | metal | cpu
    device_type: str  # discrete | integrated | cpu
    vram_total_mb: int
    vram_free_mb: int
    compute_score: float = 1.0
    backends: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class HardwareSnapshot:
    """Immutable snapshot of hardware tier and resolved residency limits."""

    tier: str
    vram_gb: float
    gpu_vendor: str
    residency_idle_s: float
    residency_models_max: int
    devices: list[DeviceInfo] = dataclasses.field(default_factory=list)

    @property
    def has_multi_gpu(self) -> bool:
        """Return True when >= 2 non-CPU GPU devices are present."""
        gpus = [d for d in self.devices if d.device_type != "cpu"]
        return len(gpus) >= 2

    @property
    def is_asymmetric_multi_gpu(self) -> bool:
        """Return True for heterogeneous/asymmetric multi-GPU rigs."""
        gpus = [d for d in self.devices if d.device_type != "cpu"]
        if len(gpus) < 2:
            return False
        vendors = {d.vendor for d in gpus}
        backends = {d.backend for d in gpus}
        types = {d.device_type for d in gpus}
        vrams = [d.vram_total_mb for d in gpus if d.vram_total_mb > 0]
        vram_ratio = (max(vrams) / min(vrams)) if len(vrams) >= 2 and min(vrams) > 0 else 1.0
        return len(vendors) > 1 or len(backends) > 1 or len(types) > 1 or vram_ratio >= 1.5

    def refresh(self, residency: str = "moderate") -> "HardwareSnapshot":
        """Re-probe host hardware and return a fresh HardwareSnapshot."""
        return get_hardware_snapshot(residency=residency)


@dataclasses.dataclass(frozen=True)
class SystemProfile:
    """Represents the detected system hardware profile."""

    os_name: str
    arch: str
    gpu_vendor: str
    gpu_name: str
    vram_gb: float
    compute_cap: str
    distro_family: str
    tier: str


def classify_vram_tier(vram_gb: float) -> str:
    """Classifies VRAM into standard tiers based on capacity."""
    if vram_gb < 4.0:
        return "minimal"
    if vram_gb < 6.0:
        return "4gb"
    if vram_gb <= 6.5:
        return "6gb"
    if vram_gb <= 9.0:
        return "8gb"
    if vram_gb <= 13.0:
        return "12gb"
    if vram_gb <= 18.0:
        return "16gb"
    return "24gb+"


def _detect_distro_family() -> str:
    """Detects the underlying OS or Linux distribution family."""
    sys_name = platform.system().lower()
    if sys_name != "linux":
        return sys_name
    os_info: dict[str, str] = {}
    if hasattr(platform, "freedesktop_os_release"):
        try:
            os_info = platform.freedesktop_os_release()
        except OSError:
            os_info = {}
    if not os_info:
        try:
            with open("/etc/os-release", encoding="utf-8") as fh:
                for line in fh:
                    if "=" in line:
                        k, v = line.strip().split("=", 1)
                        os_info[k] = v.strip().strip('"')
        except OSError:
            pass
    combined = f"{os_info.get('ID', '')} {os_info.get('ID_LIKE', '')}".lower()
    if "ubuntu" in combined:
        return "ubuntu"
    if "debian" in combined:
        return "debian"
    if any(tag in combined for tag in ("centos", "rocky", "almalinux", "rhel", "fedora")):
        return "rhel"
    if "arch" in combined:
        return "arch"
    return "linux"


def _probe_system_ram_gb() -> float:
    """Return total host RAM in GiB (0.0 if unavailable) for unified-memory GPUs (DGX/RTX Spark, UMA/GTT)."""
    import os
    import sys

    if sys.platform == "win32":
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        try:
            mem = _MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
            if kernel32 is not None and kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) and mem.ullTotalPhys > 0:
                return float(mem.ullTotalPhys) / (1024**3)
        except (OSError, AttributeError, ValueError):
            pass
        return 0.0

    if os.name == "posix":
        try:
            sysconf_names = getattr(os, "sysconf_names", ())
            if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in sysconf_names and "SC_PHYS_PAGES" in sysconf_names:
                return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
        except (OSError, ValueError):
            pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("MemTotal:"):
                        kb = float(ln.split()[1])
                        return kb / (1024**2)
        except (OSError, ValueError):
            pass
    if sys.platform.startswith(("freebsd", "openbsd", "netbsd")):
        try:
            res = subprocess.run(
                ["sysctl", "-n", "hw.physmem"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                return int(res.stdout.strip()) / (1024**3)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return 0.0


def _probe_nvidia() -> tuple[str, float, str] | None:
    """Probes NVIDIA GPU details using nvidia-smi, supporting unified-memory DGX/RTX Spark."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            lines = result.stdout.strip().splitlines()
            best: tuple[str, float, str] | None = None
            sys_name = platform.system().lower()
            arch_low = platform.machine().lower()
            is_arm64 = arch_low in ("arm64", "aarch64")
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    continue
                name = parts[0]
                raw_mem = parts[1].replace("MiB", "").strip()
                raw_cap = parts[2] if len(parts) > 2 else ""
                compute = f"sm_{raw_cap.replace('.', '')}" if raw_cap and not raw_cap.startswith("sm_") else raw_cap
                try:
                    vram_gb = float(raw_mem) / 1024.0
                except ValueError:
                    # Unified memory (e.g. NVIDIA DGX Spark GB10 Linux aarch64 or RTX Spark Windows ARM64)
                    if "not supported" in raw_mem.lower() or "n/a" in raw_mem.lower() or "gb10" in name.lower():
                        sys_ram = _probe_system_ram_gb()
                        if sys_ram > 0:
                            # Linux aarch64 DGX Spark dedicates ~80%; Windows ARM64 RTX Spark shares ~65% with desktop
                            ratio = 0.65 if (sys_name == "windows" and is_arm64) else 0.80
                            vram_gb = round(sys_ram * ratio, 2)
                        else:
                            continue
                    else:
                        continue
                # Prefer highest-VRAM discrete/external GPU (eGPU) over lower-VRAM adapter
                if best is None or vram_gb > best[1]:
                    best = (name, vram_gb, compute)
            return best
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _probe_amd() -> tuple[str, float] | None:
    """Probes AMD GPU details using rocm-smi."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--csv"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            for line in result.stdout.strip().splitlines()[1:]:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    vram_bytes = float(parts[1])
                    return "AMD ROCm", vram_bytes / (1024**3)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _probe_apple() -> tuple[str, float] | None:
    """Probes Apple Silicon unified memory using sysctl."""
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            mem_bytes = int(result.stdout.strip())
            vram = mem_bytes * 0.75 / (1024**3)
            return "Apple Silicon", vram
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _probe_intel_or_vulkan() -> tuple[str, float] | None:
    """Probes Intel GPUs or Vulkan-capable devices."""
    try:
        result = subprocess.run(
            ["lspci", "-k", "-n", "-d", "8086:"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            for line in result.stdout.splitlines():
                low = line.lower()
                if any(tok in low for tok in ("0300:", "0302:", "0380:", "vga", "3d controller", "display controller")):
                    return "Intel", 0.0
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _probe_windows_wmi() -> tuple[str, str, float] | None:
    """Probes non-NVIDIA GPUs on Windows via 64-bit registry qwMemorySize with WMI AdapterRAM fallback."""
    ps_script = (
        "$reg = Get-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\000*' "
        "-Name 'DriverDesc','HardwareInformation.qwMemorySize' -ErrorAction SilentlyContinue | "
        "Where-Object { $_.'HardwareInformation.qwMemorySize' -gt 0 } | "
        "Sort-Object { [int64]$_.'HardwareInformation.qwMemorySize' } -Descending | Select-Object -First 1; "
        "if ($reg) { Write-Output \"$($reg.DriverDesc),$($reg.'HardwareInformation.qwMemorySize')\" } "
        "else { "
        "$wmi = Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM; "
        "if ($wmi) { Write-Output \"$($wmi.Name),$($wmi.AdapterRAM)\" } "
        "}"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            lines = [ln.strip() for ln in result.stdout.strip().splitlines() if ln.strip()]
            # Support both single-line "Name,Bytes" and legacy 2-line CSV output
            data_line = lines[-1]
            parts = [p.strip().strip('"') for p in data_line.rsplit(",", 1)]
            name = parts[0]
            ram_bytes = float(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0.0
            low_name = name.lower()
            if "microsoft basic" in low_name or "vmware" in low_name or "virtualbox" in low_name:
                return None
            vendor = "amd" if "amd" in low_name or "radeon" in low_name else "intel"
            return vendor, name, ram_bytes / (1024**3)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def detect_hardware() -> SystemProfile:
    """Main entry point to detect system hardware profile."""
    os_name = platform.system().lower()
    arch = platform.machine().lower()
    distro_family = _detect_distro_family()

    gpu_vendor = "cpu"
    gpu_name = "CPU"
    vram_gb = 0.0
    compute_cap = ""

    if arch in ("arm64", "aarch64"):
        arch = "arm64"
    if os_name == "darwin" and arch == "arm64":
        apple = _probe_apple()
        if apple:
            gpu_vendor = "apple"
            gpu_name, vram_gb = apple
    elif os_name in ("linux", "windows") or "bsd" in os_name:
        nvidia = _probe_nvidia()
        if nvidia:
            gpu_vendor = "nvidia"
            gpu_name, vram_gb, compute_cap = nvidia
        elif os_name == "windows":
            wmi = _probe_windows_wmi()
            if wmi:
                gpu_vendor, gpu_name, vram_gb = wmi
        elif os_name == "linux":
            amd = _probe_amd()
            if amd:
                gpu_vendor = "amd"
                gpu_name, vram_gb = amd
            else:
                intel = _probe_intel_or_vulkan()
                if intel:
                    gpu_vendor = "intel"
                    gpu_name, vram_gb = intel

    tier = classify_vram_tier(vram_gb)
    return SystemProfile(
        os_name=os_name,
        arch=arch,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2),
        compute_cap=compute_cap,
        distro_family=distro_family,
        tier=tier,
    )


def _normalise_card_key(name: str, vendor: str) -> str:
    """Normalise GPU name/vendor for cross-backend physical card deduplication."""
    cleaned = name.lower().replace("(r)", "").replace("(tm)", "").strip()
    for prefix in ("nvidia ", "amd ", "intel ", "radeon ", "geforce "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return f"{vendor.lower()}:{cleaned}"


def deduplicate_devices(devices: list[DeviceInfo]) -> list[DeviceInfo]:
    """Deduplicate physical cards across native and Vulkan backends, preserving capability flags."""
    native_priority = {"cuda": 0, "rocm": 0, "sycl": 0, "metal": 0, "vulkan": 1, "cpu": 2}
    grouped: dict[str, list[DeviceInfo]] = {}
    backend_counts: dict[tuple[str, str], int] = {}
    for dev in devices:
        base_key = _normalise_card_key(dev.name, dev.vendor)
        idx = backend_counts.get((base_key, dev.backend), 0)
        backend_counts[(base_key, dev.backend)] = idx + 1
        key = f"{base_key}#{idx}"
        grouped.setdefault(key, []).append(dev)

    result: list[DeviceInfo] = []
    for group in grouped.values():
        group.sort(key=lambda d: native_priority.get(d.backend, 9))
        primary = group[0]
        all_backends = tuple(dict.fromkeys(d.backend for d in group))
        result.append(dataclasses.replace(primary, backends=all_backends))
    return result


def detect_devices() -> list[DeviceInfo]:
    """Probe all available GPU/compute backends and return deduplicated DeviceInfo entries."""
    found: list[DeviceInfo] = []
    # 1. NVIDIA CUDA
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    idx, name, total_s, free_s = parts[0], parts[1], parts[2], parts[3]
                    try:
                        total_mb = int(float(total_s))
                        free_mb = int(float(free_s))
                    except ValueError:
                        continue
                    found.append(
                        DeviceInfo(
                            device_id=f"cuda:{idx}",
                            name=name,
                            vendor="nvidia",
                            backend="cuda",
                            device_type="discrete",
                            vram_total_mb=total_mb,
                            vram_free_mb=free_mb,
                            compute_score=2.0,
                            backends=("cuda",),
                        )
                    )
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    # 2. Intel SYCL
    try:
        res = subprocess.run(["sycl-ls"], capture_output=True, text=True, timeout=3, check=False)
        if res.returncode == 0:
            lz_idx = 0
            ocl_idx = 0
            seen_sycl: set[tuple[str, str]] = set()
            for line in res.stdout.splitlines():
                low_line = line.lower()
                is_lz = "level_zero:gpu" in low_line
                is_ocl = "opencl:gpu" in low_line
                if is_lz or is_ocl:
                    name = line.split("]")[-1].strip() or "Intel GPU"
                    dev_slot = line.split("]")[0].rsplit(":", 1)[-1].strip()
                    backend_idx = lz_idx if is_lz else ocl_idx
                    if is_lz:
                        lz_idx += 1
                    else:
                        ocl_idx += 1
                    sycl_key = (dev_slot, name.lower())
                    if sycl_key in seen_sycl:
                        continue
                    seen_sycl.add(sycl_key)
                    found.append(
                        DeviceInfo(
                            device_id=f"sycl:{backend_idx}",
                            name=name,
                            vendor="intel",
                            backend="sycl",
                            device_type="discrete" if "arc" in name.lower() else "integrated",
                            vram_total_mb=16384 if "arc" in name.lower() else 4096,
                            vram_free_mb=16384 if "arc" in name.lower() else 4096,
                            compute_score=1.2,
                            backends=("sycl",),
                        )
                    )
    except (OSError, subprocess.SubprocessError):
        pass

    # 3. Vulkan
    try:
        res = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=3, check=False)
        if res.returncode == 0:
            vk_idx = 0
            for line in res.stdout.splitlines():
                if "deviceName" in line:
                    name = line.split("=", 1)[-1].strip()
                    low = name.lower()
                    if any(cpu_tok in low for cpu_tok in ("llvmpipe", "swiftshader", "lavapipe", "software", "cpu")):
                        vk_idx += 1
                        continue
                    vendor = "nvidia" if "nvidia" in low else ("amd" if "amd" in low or "radeon" in low else ("intel" if "intel" in low else "unknown"))
                    found.append(
                        DeviceInfo(
                            device_id=f"vulkan:{vk_idx}",
                            name=name,
                            vendor=vendor,
                            backend="vulkan",
                            device_type="discrete",
                            vram_total_mb=8192,
                            vram_free_mb=8192,
                            compute_score=1.0,
                            backends=("vulkan",),
                        )
                    )
                    vk_idx += 1
    except (OSError, subprocess.SubprocessError):
        pass

    return deduplicate_devices(found)


def compute_effective_rig_tier(
    devices: list[DeviceInfo],
    fallback_vram_gb: float = 0.0,
) -> tuple[str, float]:
    """Compute rig-level (tier, vram_gb) across all detected devices."""
    gpu_devs = [d for d in devices if d.device_type == "discrete" and d.vram_total_mb > 0]
    if not gpu_devs:
        gpu_devs = [d for d in devices if d.device_type != "cpu" and d.vram_total_mb > 0]
    if not gpu_devs:
        return classify_vram_tier(fallback_vram_gb), round(fallback_vram_gb, 2)
    max_single_gb = max(d.vram_total_mb for d in gpu_devs) / 1024.0
    effective_gb = max(max_single_gb, fallback_vram_gb)
    return classify_vram_tier(effective_gb), round(effective_gb, 2)


def get_hardware_snapshot(
    residency: str = "moderate",
    profile: SystemProfile | None = None,
    devices: list[DeviceInfo] | None = None,
) -> HardwareSnapshot:
    """Return an immutable HardwareSnapshot combining detect_hardware and resolve_residency_settings."""
    from llama_mcp_bridge.presets import resolve_residency_settings

    prof = profile or detect_hardware()
    devs = list(devices) if devices is not None else detect_devices()
    eff_tier, eff_vram_gb = compute_effective_rig_tier(devs, fallback_vram_gb=prof.vram_gb)
    idle_s, models_max = resolve_residency_settings(eff_tier, residency)
    return HardwareSnapshot(
        tier=eff_tier,
        vram_gb=eff_vram_gb,
        gpu_vendor=prof.gpu_vendor,
        residency_idle_s=float(idle_s),
        residency_models_max=int(models_max),
        devices=devs,
    )
