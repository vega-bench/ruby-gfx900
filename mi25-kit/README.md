# AMD Instinct MI25 (`gfx900`) — 250 W Unlock & Bring-Up Kit

Companion hardware/kernel setup for running **dual AMD Instinct MI25** cards (flashed to Radeon Pro WX 9100) at full 250 W performance with [`vega-bench/ruby-gfx900`](https://github.com/vega-bench/ruby-gfx900).

> **Thermal warning:** The MI25 is a **passive datacenter heatsink** card designed for high-static-pressure server airflow. **Do not raise power past 75–90 W without dedicated high-CFM ducted airflow** and active HBM2/junction monitoring (keep HBM2 `< 80 °C`, junction `< 85 °C`, edge `< 75 °C`). Both cards in our reference build were repasted across the GPU die and HBM2 interposer with **PTM7950** and cooled with a sealed PCIe intake duct + external high-static-pressure exhaust fan.

---

## 1. Kernel Boot Parameters

Add `amdgpu.ppfeaturemask=0xffffffff` to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then run `sudo update-grub` and reboot. This exposes writable `pp_table` and `pp_power_profile_mode` sysfs nodes.

## 2. 16 GiB ReBAR (Dell Precision 5820 / Skylake-E Workstations)

Stock Dell Precision 5820 BIOS (`2.51.1`) defaults Intel's hidden `MMIO High Granularity Size` (`SocketCommonRcConfig`, GUID `4402ca38-808f-4279-bcec-5baf8d59092f`, offset `0x04`, `UINT16`) to `0x0000` (1 GiB), trapping Vega 10 at a 256 MiB BAR0 window.

Using an EDK2 UEFI shell + `setup_var.efi`, setting `SocketCommonRcConfig:0x04(2) = 0x0003` (`64G`) gives every root bus a 64 GiB 64-bit MMIOH window so `amdgpu` maps the full **16 GiB BAR0** automatically (`mem_info_vis_vram_total = 17163091968`). Clearing CMOS reverts it if needed.

## 3. Why `vega10_avfs_keep` Matters (The 140 mV Trap)

Flashing an MI25 to the signed WX 9100 VBIOS unlocks standard workstation compatibility, but caps `SocketPowerLimit` at **170 W** (stock MI25 is 260–300 W).

You can raise `SocketPowerLimit` at runtime with [`upp`](https://github.com/sibradzic/upp) (bypassing Vega 10's PSP RSA VBIOS signature check)—**but** `amdgpu` automatically sends a `DisableSmuFeatures(AVFS)` message whenever a custom `pp_table` is written, kicking Vega 10 onto static voltages **~140 mV higher** at 1 GHz and burning huge power/heat for nothing.

[`vega10-avfs-keep/vega10_avfs_keep.c`](vega10-avfs-keep/vega10_avfs_keep.c) is a 56-line GPL-2.0 `kprobe` module that strips `AVFS_FEATURE` (`bit 10`) out of `DisableSmuFeatures` calls in `vega10_enable_smc_features`.

### Install via DKMS

```bash
sudo cp -r vega10-avfs-keep /usr/src/vega10-avfs-keep-1.1
sudo dkms add -m vega10-avfs-keep -v 1.1
sudo dkms build -m vega10-avfs-keep -v 1.1
sudo dkms install -m vega10-avfs-keep -v 1.1
```

### Apply 250 W Soft PowerPlay Table

```bash
pip install upp
sudo ./mi25-pptable-250w.sh 250
```

Verify AVFS stayed enabled (bit 10 set in SMC feature mask, and `flips > 0`):

```bash
cat /sys/module/vega10_avfs_keep/parameters/flips
```

> **SMU safety rule:** Never write duplicate frequencies into `SocclkDependencyTable` or `MclkDependencyTable`, and always keep `SOCCLK >= MCLK`. Violating this wedges the Vega 10 SMU until a cold AC power cycle.

## 4. Run `ruby-gfx900` in Docker

```bash
MODELS_DIR=/path/to/models \
RUBY_DIR=/path/to/ruby-gfx900 \
./run-ruby-docker.sh \
  --ctx 196608 \
  --mtp auto \
  --mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf \
  /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

* Set `G9_RSPLIT=0,1` so your cooler GPU is HIP device `0` (home card for asymmetric KV/MTP work).
* Set `G9_KV_HOST=1` to spill KV cache into pinned system RAM (~5.6 GiB GTT at 192K ctx), leaving both cards at ~14.5 GiB VRAM.
* Note on `amdgpu` + host KV: `ulimit -l unlimited` (`--ulimit memlock=-1`) is required for pinned host KV buffers.
