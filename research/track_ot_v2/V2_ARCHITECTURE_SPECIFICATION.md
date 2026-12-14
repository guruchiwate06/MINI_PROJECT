# Vibration-first referral scorer

```mermaid
flowchart LR
    V[Six accelerometer channels] --> R[66 physics statistics]
    V --> T[Compact temporal convolutions]
    R --> RF[Physics random forest]
    T --> TCN[Window score]
    RF --> F[Fixed blend or OOF stack]
    TCN --> F
    F --> C[Observed chainage cells]
    RF --> C
    TCN --> C
    C --> P[Raw, local or smoothed score]
    P --> S[Greedy and exact referral lists]
    S --> M[Independent site matching]
    L[Outer training sites] -. training pairs .-> TCN
```

The TCN uses a 16-channel, stride-four stem followed by three depthwise temporal branches with dilation 1, 3 and 7. Their receptive fields span 21, 53 and 117 original samples, or about 10.5, 26.5 and 58.5 ms under the configured 2 kHz sample cadence. Global average and peak pooling summarize the full observed window. A same-width control gives all three branches dilation one. No sensor position, speed, site ID or label enters the temporal or forest scoring function.

Score-level treatments cover single branches, historical validation-AP weighting, equal blending, OOF logistic stacking and a bounded confidence gate. The archived blend also receives independent contrast, multiscale smoothing, prominence and parallel or ordered two-stage spatial treatments. All spatial neighborhoods operate inside observed support components.

There is no optimal-transport step in V2. Keep the TRACK-OT++ V2 branch name for traceability and refer to the experimental model by the title above. Camera-only, fixed camera fusion, camera residual and marker-controlled reliability are gated on independent annotations and compatible camera artifacts.
