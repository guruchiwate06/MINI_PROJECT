# TDMS Centralized Storage Audit (`<TDMS_DATA>` Outside Git)

## 1. Drive & Storage Topology Verification

- **No `E:\` volume exists on this machine.** The 2 TB external USB HDD (`Seagate BUP Slim`, `1,862.96 GiB` total, **`exFAT`** filesystem) previously mounted on `E:` is currently mounted on **`D:`**.
- **`C:` (`NTFS`) was strictly avoided for all datasets.** Every newly acquired file, cache, manifest, and download log resides on **`D:`** under `<EXT_DATA_ROOT>/TDMS_DATA`.
- Because `D:` is formatted **`exFAT`**, NTFS junctions (`mklink /J`) are unsupported. Large immutable existing archives remain deduplicated in place under `<EXT_DATA_ROOT>/data/` and are logically referenced rather than copied.

## 2. Verified Storage Accounting

| Storage Tier / Corpus | Files | Size (Bytes) | Size (GiB) | Placement & Integrity |
|---|---:|---:|---:|---|
| **Reused: `Rail-VIVID` (20 runs + imagery + scripts)** | `106,485` | `114,507,367,213` | `106.643` | Immutable in `<EXT_DATA_ROOT>/data/Rail-VIVID` |
| **Reused: `DR_Train_Canonical` (`LRV4306` + `LRV4313`)** | `274` | `139,110,430,583` | `129.557` | Immutable (`MD5 4162d8050b97c3b0a9618676d87e2e6e` verified) |
| **Reused: `DR_Train` support, maintenance & audit logs** | `105` | `249,555,102` | `0.232` | Immutable in `<EXT_DATA_ROOT>/data/DR_Train` |
| **Reused: `CITEF_16569018` (`4` `.mat` + `README.pdf`)** | `5` | `607,168,409` | `0.565` | All 5 MD5s verified (`+1` Mathematics 2025 PDF in `TDMS_DATA`) |
| **Reused: `OnboardEU` Exposed (`10` `.h5`) + metadata** | `14` | `3,212,397,038` | `2.992` | Reused + metadata staged cleanly |
| **Newly Organized `<TDMS_DATA>` Total Verified** | `14,144` | `15,694,620,971` | `14.617` | SHA-256 + HTML-guard verified |
| **Remaining Free Space on Target External Drive (`D:`)** | — | `249,433,554,944` | `232.30` | Ample headroom (`~232 GiB` vs `~14 GiB` needed) |

## 3. Transport Benchmark (Wi-Fi vs USB Tethering)

- **Wi-Fi sweep (`UAiwifi`, `Uaiwifi 12`, `Uaiwifi0`, `UBSAI`):** `Uaiwifi0` and `UBSAI` were not visible in RF scan; `Uaiwifi 12` (2.4 GHz Ch 1) failed to associate; `UAiwifi` (5 GHz Ch 140, `80%` signal) delivered `3.75 MiB/s` (`31.49 Mbps`) to Cloudflare and `0.26 MiB/s` (`2.20 Mbps`) single-stream to Mendeley S3.
- **USB Tethering (`Ethernet 2` RNDIS, Metric `25`):** Delivered **`10.05 MiB/s` (`84.31 Mbps`)** to Cloudflare, **`2.66 MiB/s` (`22.30 Mbps`)** single-stream to Mendeley S3 (~10x faster), and **`0.15 MiB/s` (`1.26 Mbps`)** per Zenodo stream (`8` parallel workers scaled cleanly across `HTTP/TCP`).
- Switching active resumable `curl -C -` transfers + `requests.Session()` HTTP keep-alive pooling onto USB tethering cut Mendeley acquisition from ~3+ hours to ~30 minutes without losing partial progress.
