# Draft data-access requests

## 1. Original DR-Train team

**Subject** — DR-Train timing metadata and Region 5 maintenance linkage

Dear DR-Train team,

We are reproducing the released Pittsburgh measurements and checking whether the 2014–2015 Denise–Glenbury corridor can support an independent evaluation. Could you share any existing Region 5 pass-to-work crosswalk, dated survey/asset reference and a note on whether any weekly notices were linked to confirmed completed work?

Could you also confirm the per-vehicle/channel acquisition and exported sample rates, resampling steps, recorded acceleration units, calibration, common trigger, GPS timestamp convention and any clock-offset or drift correction? If possible, please identify the exact validated files and releases. Aggregate or redacted material is sufficient for an initial feasibility check.

Thank you,

Rail-VIVID research team

## 2. Ghiasi and Malekjafarian

**Subject** — Reproduction identifiers for the Denise–Glenbury study

Dear Dr. Ghiasi and Dr. Malekjafarian,

We would like to audit the cohort in your 2025 Railway Engineering Science study (DOI 10.1007/s40534-025-00380-w). Could you share the keys for the 91 main cases and 30 additional cases, train/validation fold assignments, exclusions, the association between each pass and its maintenance source row, and the Section 2.1 segment bounds referenced to the survey?

Were the work dates taken from the weekly schedules or checked against executed work orders? If you obtained an independent completion source, we would value its reference and any description of record completeness during the no-maintenance windows. A de-identified linkage example is enough to begin.

Thank you,

Rail-VIVID research team

## 3. Pittsburgh Regional Transit

**Subject** — 2014–2015 Denise and Glenbury crossovers track-work records

Dear Open Records Officer,

We request an electronic copy or export of existing track maintenance records for the approximately 500 m Denise–Glenbury crossover section in Region 5, together with the dated track reference that locates the work. Please route this to the Way or track engineering records unit. The initial scope is tamping and surfacing, including executed, cancelled and deferred records, from April 1 through November 30, 2014 and July 1, 2015 through January 30, 2016. Those periods include the published comparison windows and up to 30 days of follow-up.

Where present, please include the order/episode ID, work type, scheduled and actual dates, status/signoff, track ID, direction and rail side, stationing bounds and the applicable engineering map revision. Existing records describing completeness or gaps in recording would also help us delimit no-work follow-up. A redacted sample and field definitions would be useful if a larger export is unavailable.

Thank you,

Rail-VIVID research team

## Example schema

The values below are illustrative schema placeholders.

```csv
order_id,episode_id,planned_date,actual_completed_at,status,work_type,track_id,direction,rail_side,chainage_start_m,chainage_end_m,survey_revision,source_reference,coverage_start,coverage_end,coverage_scope,linked_pass_id
example-01,example-episode,YYYY-MM-DD,ISO-8601,completed,tamping,example-track,inbound,both,100.0,125.0,example-revision,example-dossier,YYYY-MM-DD,YYYY-MM-DD,corrective-tamping,example-pass
```
