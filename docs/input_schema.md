# Input schema

The model code expects user-supplied tables with a stable person-day identifier and household identifier. The identifiers remain local to the data owner and are never included in this repository.

Required conceptual fields include:

- person-day and household keys
- age, gender, employment, education, household income category
- number of children, household vehicle count, household size, driving ability
- day of week
- six out-of-home participation indicators
- eight daily duration components: home, work and education, maintenance, dining, leisure and social activities, escort, other activities, and travel

The eight duration components must be non-negative and sum to 1,440 minutes for every person-day. The six out-of-home participation indicators must be binary. A duration of zero is required for a non-participating activity, except where the study design explicitly permits a zero-duration participation event.

The reference and evaluation samples must be separated at the household level. The exact donor and evaluation records are not part of this repository.
