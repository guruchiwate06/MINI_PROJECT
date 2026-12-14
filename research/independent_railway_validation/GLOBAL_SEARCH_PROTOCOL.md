# Global Dataset Discovery Protocol (`Phases B & C`)

Search Window: `2026-12-13` (UTC / Asia/Kolkata)  
Scope: Exhaustive multilingual open-repository, institutional-archive, and citation-snowball search for real-world onboard railway track vibration / acceleration datasets with potential ground-truth defect, irregularity, track-geometry, turnout, or maintenance linkage.

---

## 1. Repository APIs & Portals Systematically Queried

1. **General Open Science Repositories (via live HTTP REST APIs + Web Search):**
   - Zenodo (`https://zenodo.org/api/records`)
   - Figshare & institutional Figshare instances (including **4TU.ResearchData / TU Delft**, KTH, DTU, Loughborough via `https://api.figshare.com/v2/articles/search` and `https://data.4tu.nl`)
   - Harvard Dataverse (`https://dataverse.harvard.edu/api/search`)
   - Dryad (`https://datadryad.org/api/v2/search`)
   - DataCite Metadata Commons (`https://api.datacite.org/dois`) — cross-indexes **Mendeley Data, IEEE DataPort, B2SHARE, Pangaea, university repositories, DLR, ETH, institutional DOIs**
   - OpenAIRE Research Graph (`https://api.openaire.eu/search/datasets`) — indexes **EOSC, European national transport archives, Horizon/mFUND/Shift2Rail deliverables**
   - Hugging Face Hub (`https://huggingface.co/api/datasets`)
   - GitHub Repositories (`https://api.github.com/search/repositories`)
   - Kaggle / GitLab / National Government Open-Data Portals (via structured web search)

---

## 2. Multilingual & Domain Query Matrix (`Phase C`)

Queries span both English physical-measurement terminology and local railway engineering languages:

- **English Core:** `"axle box acceleration"`, `"axle-box acceleration"`, `"bogie acceleration"`, `"carbody acceleration"`, `"onboard railway"`, `"track irregularity"`, `"insulated rail joint"`, `"rail joint impact"`, `"rail corrugation"`, `"turnout" "acceleration"`, `"crossing nose" "acceleration"`, `"rail squat"`, `"track recording car"`, `"vehicle-track interaction"`, `"tram" "vibration" "track"`, `"in-service train" "acceleration"`, `"GNSS" "acceleration" "railway"`.
- **German (`Germany / Austria / Switzerland / BMDV mFUND / DLR / TU Berlin / RWTH`):** `"Achslagerbeschleunigung"`, `"Schienenfehler"`, `"Gleislage"` `"Beschleunigung"`, `"Herzstück"` `"Beschleunigung"`, `"Schienenriffel"`, `"Straßenbahn"` `"Beschleunigung"` `"Gleis"`.
- **Spanish (`Spain / CITEF / UPM / ADIF / CEDEX`):** `"aceleración caja de grasa"`, `"ondulación carril"`, `"auscultación vía férrea" "aceleración"`.
- **French (`France / SNCF / IFSTTAR / Gustave Eiffel`):** `"accélération boîte d'essieu"`, `"défaut de rail"`, `"auscultation voie ferrée"`.
- **Swedish (`Sweden / KTH / Luleå / Trafikverket / Malmbanan`):** `"axelboxacceleration"`, `"spåravvikelse"`, `"rälsfel"`.
- **Dutch (`Netherlands / TU Delft / ProRail`):** `"aslagertilling" OR "aspotversnelling" OR "spoorstaaf" "versnelling"`.
- **Italian / Portuguese / Japanese / Chinese / Korean (`RTRI`, `CRRC/SWJTU/BJTU`, `KRRI`):** romanized & translated terms (`"車軸箱加速度"`, `"軌道変位"`, `"轨距"` / `"轴箱加速度"`, `"轨道不平顺"`).

---

## 3. Citation Snowballing & National Archive Checks (`Phase D` Leads)

Explicit backward & forward checks performed around:
- `Rail-VIVID` (Ma, Flanigan, Bergés, Brooks 2026)
- `DR-Train` (CMU / Pittsburgh PRT light rail, Zenodo `5816232`)
- `OnboardEU` (DLR / AIT / BMDV mFUND `01F2192A`, Zenodo `16980643`, closing report `elib.dlr.de/216370`)
- `CITEF` Railway Track Corrugation (Zenodo `16569018` + `MDPI Mathematics 13(17):2815`)
- TU Delft / Iron Ore Line (`Phusakulkajorn`, `Molodova`, `Z. Li`, `4TU.ResearchData` / `repository.tudelft.nl`)
- Transport Canada (FRA/TC joint bar / axle-box / autonomous track geometry inspection reports & datasets)
- DLR `HavenZuG`, Swedish `KTH/Luleå/Trafikverket`, Swiss `ETH-PBL / SBB`, US `FRA ATIP / TTCI MxV Rail`, Japanese `RTRI`, UK `RSSB / Network Rail / Victoria Line / UoB / Huddersfield / Southampton`, Australian `CQU / QUT / UQ / Brisbane MEMS`, Indian `RDSO`.

All raw hits are deduplicated by DOI/record URL, screened for real downloadable data vs code-only / wayside-only / synthetic-only, and logged into `GLOBAL_DATASET_DISCOVERY_REGISTER.csv`.
