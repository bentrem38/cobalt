# COBALT Dataset

## Existing Datasets

The following datasets were considered for training the COBALT preference reader:

- PersonaMem: https://github.com/bowen-upenn/PersonaMem
- PrefEval: https://github.com/amazon-science/PrefEval

Although both datasets are relevant to LLM personalization and preference memory, neither directly provides the concept, task, scope, duration, and action labels required by COBALT.

## Dataset Approach

COBALT will use a custom synthetic dataset designed around the supported tasks:

- Tutoring
- Email
- Paper editing

The dataset will contain annotations for the following preference concepts:

- Length
- Structure
- Formality
- Depth

Additional annotations will identify the scope, duration, and action associated with each preference.

The classification labels are defined in `configs/labels.yaml`.

## Directory Structure

- `raw/`: Original external datasets.
- `synthetic/`: Generated preference examples.
- `processed/`: Data Used for model testing and evaluation.

PersonaMem and PrefEval may be used as references for designing realistic preference scenarios and evaluation methods.
