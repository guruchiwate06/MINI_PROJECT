# Experiment dependency graph

```mermaid
flowchart TD
    R[Frozen Rail-VIVID scores and features] --> V[Verify digests and matched support]
    V --> H[Site-weighted objective and resource replay]
    S[Frozen synthetic worlds] --> I[Expected and worst-shift coverage]
    C[CITEF size and publisher MD5] --> G[Interval contrasts]
    R --> A[Original artifact and environment recovery]
    A --> E[Camera intervention]
    P[Blinded human mask review] --> E
    F[Independent reference landmarks] --> L[Spatial error calibration]
    D[Canonical DR-Train size, MD5 and waveform QC] --> B[Clean maintenance benchmark]
    X[Historically mapped qualifying work orders] --> B
    L --> J[Prospective comparison]
    U[Independently surveyed corridor, access and blind registration] --> J
```

The original independent transfer checks run in parallel with the bounded analysis. CITEF and DR-Train address different targets from the prospective Rail-VIVID comparison.
