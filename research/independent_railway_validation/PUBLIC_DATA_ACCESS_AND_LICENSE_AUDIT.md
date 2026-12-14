# Public Data Access and License Audit (Phase G)

Every dataset acquired or evaluated during this campaign is verified below for public availability, anonymous non-interactive downloadability, licensing compatibility with academic IEEE publication and open reproducibility, and non-violation of access constraints.

| Corpus | Identifier / URL | Access Mechanism Used | License | Attribution / Redistribution Constraints | Cost / Approval Required? | Local Acquisition Status |
|---|---|---|---|---|---|---|
| **OnboardEU Condition Monitoring Catalogue** | Zenodo `16980643` (`https://zenodo.org/records/16980643`) | Direct public REST API / HTTPS HDF5 downloads (`curl.exe`) | **CC-BY-4.0** (`license.txt` SHA verified) | Requires attribution to AIT / DLR OnboardEU (`01F2192A`). Public academic evaluation and derivative aggregate metrics permitted. | None (`0` EUR, no login) | `Y617_3285050.h5` + metadata + 57p report verified; 9-site balanced Tier-B subset (`3.20 GB`) actively downloading |
| **OnboardEU Track-Selective Georeferencing Sample** | Zenodo `16368240` (`https://zenodo.org/records/16368240`) | Direct public HTTPS | **CC-BY-4.0** (`licencse.txt`) | Attribution required to DLR OnboardEU. | None | 100% downloaded (`8/8` files, MD5 verified) |
| **CITEF Dynamic Response** | Zenodo `16569018` (`https://zenodo.org/records/16569018`) | Pre-verified canonical local archive | **CC-BY-4.0** | Attribution to CITEF-UPM authors. | None | `4/4` `.mat` passes (`607 MB`) locally verified |
| **DR-Train Light Rail** | Zenodo `5816232` (`https://zenodo.org/records/5816232`) | Local canonical MD5-rebuilt ZIP | **CC-BY-4.0** | No private operator outreach; raw archive excluded from repo commits per size & study scope; aggregate JSONs only in git. | None | Verified `138.79 GB` `data_files.rebuilt.zip` + Phase II–IV aggregates |
| **Madrid–Barcelona Train Node** | Zenodo `17607068` | Direct HTTPS | **CC-BY-4.0** | Public academic use permitted (`aerOS` EU grant). | None | Downloaded (`65.56 MB`, MD5 verified) |
| **Bonded IRJ Wayside Passages** | Zenodo `23436451` | Direct HTTPS | **CC-BY-4.0** | Attribution required. | None | Downloaded (`39.58 MB`, MD5 verified) |
| **S&C Outdoor Event Features** | Zenodo `20715841` | Direct HTTPS (version resolved from `20715840`) | **CC-BY-4.0** (code MIT) | Raw vibration withheld by authors; no contact attempted per rules. | Raw gated on author request (unrequested) | Features & code downloaded (`1.56 MB`, MD5 verified) |
| **Trackside Accelerometer** | Zenodo `17091186` | Direct HTTPS | **CC-BY-4.0** | Attribution required. | None | Downloaded (`72.08 MB`, MD5 verified) |
| **Reetz Switch Rig** | Zenodo `10209428` | Direct HTTPS (docs only; skipped 113 GB wayside HDF5) | **GPL-3.0+** | Copyleft for code/derivatives. | None | `README.md`, `plot_data.py` cached |
| **Multibody Simulation** | Zenodo `13161516` | Direct HTTPS | **CC-BY-4.0** | Attribution required. | None | All `5` files (`2.5 MB`, MD5 verified) |

### Compliance Check
- **Zero author emails, access applications, credential bypasses, or commercial purchases** were initiated.
- **No raw third-party datasets or unapproved checkpoints** are staged for GitHub push; only scripts, manifests, hashes, and aggregate evidence tables are committed to `research/independent-railway-validation`.
