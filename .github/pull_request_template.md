## What this changes

<!-- One or two lines, for example "Adds 10 hard negatives" or "Paraphrase replies for batches 1-20". -->

## Checks

<!-- Each box guards against one way the dataset can go wrong. The Dataset check below the pull request covers the first. -->

- [ ] `python3 scripts/rebuild.py` ends with "Rebuild finished with no errors"
- [ ] The change has been reviewed, including a spot check of the messages it affects
- [ ] No API keys, passwords or personal information in any file
- [ ] The test sets are unchanged, unless this fixes a confirmed labeling error
