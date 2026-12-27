# Collection and Access Notes

The unit of observation is a public video post from one of seven verified Douyin news accounts. The project collected public profile records, removed duplicate video IDs, and excluded posts with missing, apparently truncated, or hashtag-only captions. All seven accounts appear in each month from January 2019 through November 2026.

The [video table](../processed/douyin_central_media_186284.csv) preserves the cleaned caption, the platform's video identifier, the public link, the source of the month assignment, and the recorded like display. The month comes from the profile's month grouping, a page date, or an estimate derived from the video ID. The [dictionary](../processed/README.md) gives counts and flags for each source.

The public release starts at the cleaned video table and two validation files. The [collection source](../../scripts/crawler/) documents the original process. Browser state, credentials, local configuration, raw databases, model checkpoints, and intermediate annotation batches stay outside the release. No video or audio files, comments, or viewer profiles are distributed.

Douyin pages can change or become unavailable. Recollecting posts now would capture different like counts and might yield a different sample. Use the supplied snapshot to reproduce the published statistics.
