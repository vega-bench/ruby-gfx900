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

[`vega10-avfs-keep/vega10_avfs_keep.c`](vega10-avfs-keep/vega10_avfs_keep.c) (originally from [`superslor/slor-gfx900`](https://github.com/superslor/slor-gfx900), GPL-2.0) is a 56-line `kprobe` module that strips `AVFS_FEATURE` (`bit 10`) out of `DisableSmuFeatures` calls in `vega10_enable_smc_features`.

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

### Check the HBM2 clock table

The script above changes only `SocketPowerLimit`; it leaves the memory clock alone. It runs on every MI25 / WX 9100
(`0x6860` / `0x6861`) in the machine. Other power table scripts passed around with the flashing kits may also raise the
HBM2 clock. Check that the top memory state is the stock **945 MHz at 1000 mV** on every card:

```bash
for d in /sys/class/drm/card*/device; do [ -f $d/pp_dpm_mclk ] && { echo $d; cat $d/pp_dpm_mclk; grep -A4 OD_MCLK $d/pp_od_clk_voltage; }; done
```

Our reference cards read:

```
0: 167Mhz
1: 500Mhz
2: 800Mhz
3: 945Mhz *
OD_MCLK:
0:        167Mhz        800mV
1:        500Mhz        800mV
2:        800Mhz        950mV
3:        945Mhz       1000mV
```

945 MHz is what the cards' 484 GB/s rating works out to. A card with a higher top state (1100 MHz has been reported)
can corrupt generation: the output turns into repeated punctuation, then the run dies with
`HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION`. Masking states with `pp_dpm_mclk` does not hold under load. Redefine the top
state instead, as root, for each card:

```bash
echo "m 3 945 1000" > /sys/class/drm/cardN/device/pp_od_clk_voltage   # state, MHz, mV: the last number is voltage
echo c > /sys/class/drm/cardN/device/pp_od_clk_voltage                # commit
grep -A4 OD_MCLK /sys/class/drm/cardN/device/pp_od_clk_voltage        # check it took
```

This is runtime state: reapply it after every reboot, after the power table script. A commit can reset a
`pp_dpm_mclk` mask, so set any mask after it. Do not give state 3 a clock that another state already has (800, for
example): duplicate clocks wedge the SMU until a cold power-off (see the rule above).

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

## 5. Thermal Guardrails and Power Caps

[`mi25-thermal.sh`](mi25-thermal.sh) reads the cards' hwmon files and, for the length of one command, watches the
temperatures and can set a power cap. It never writes the VBIOS, a `pp_table` or a clock.

```bash
./mi25-thermal.sh status                 # edge / junction / HBM2, watts and cap of each card (no root)
./mi25-thermal.sh cool 50                # wait until every card's edge is below 50 C (no root)

# watch a run: it is stopped (exit code 99) at junction 85 C, HBM2 80 C or edge 75 C
./mi25-thermal.sh run --on-stop "docker kill ruby" -- docker run --rm --init --name ruby ... g9-server ...

# the same at 220 W; the old cap is back when the command ends, on Ctrl-C and on kill
sudo ./mi25-thermal.sh run --cap 220 --log run.csv -- ./my-benchmark.sh

# long loads: from junction 80 C on, step that card's cap down 10 W at a time, to 180 W at the lowest; back up below 74 C
sudo ./mi25-thermal.sh run --floor 180 --soft 80 -- ./long-prefill.sh
```

* Stopping the `docker run` client does not always stop the container, so give `--on-stop "docker kill NAME"`.
* `kill -9` skips the restore. `sudo ./mi25-thermal.sh cap 250` sets the caps again (`power1_cap_default` is the card's
  own default).
* If a fan or power daemon changes a cap during the run, the script leaves the daemon's value alone and says so. Such a
  run is not a result for the cap you asked for.
* `rocm-smi --setpoweroverdrive W` writes the same `power1_cap` file; use either.
* The script's own tests need no GPU: `./test-mi25-thermal.sh`.

### What a lower cap costs

Qwen4-35B-A3B UD-Q4_K_XL on two MI25s (row split, host KV), mean of two passes, 2026-12-23:

| Cap per card | Prefill, 8192 tokens | Decode, MTP drafts | Decode, no drafts | Peak power in prefill, both cards | Peak junction / HBM2 |
|---|---|---|---|---|---|
| 250 W | 1686 tok/s | 203 tok/s | 108 tok/s | 472 W | 79 / 70 °C |
| 220 W | 1674 tok/s (-0.8 %) | 204 tok/s | 109 tok/s | 446 W | 77 / 70 °C |
| 200 W | 1659 tok/s (-1.6 %) | 207 tok/s | 108 tok/s | 416 W | 76 / 68 °C |

Decode never drew more than 185 W a card, so these caps do not touch it; its differences are run-to-run spread. The runs
were short (5 s a prefill), so the temperatures of a long load, and what a cap saves there, are not measured.

[`cap-sweep.sh`](cap-sweep.sh) made the table. It stops at the first run that fails or leaves a GPU or IOMMU error in the
kernel log:

```bash
MODEL=/models/model.gguf MTP=/models/mtp.gguf PROMPT=/path/prompt.txt ./cap-sweep.sh /tmp/sweep
```
