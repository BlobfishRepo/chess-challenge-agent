# Sampling analysis

Configured mixtures: adaptation 80%/20%; control 599/1629 (36.77%)/1030/1629 (63.23%).

## Adaptation

- Total wording exposures: 1200
- Realized dataset exposures: {'DS000009': 953, 'DS000010': 247}
- Unique canonical dataset-target pairs: 466
- Unique examples: 636
- Provenance exposures: {'DS000009|agent_annotation': 305, 'DS000009|deterministic_synthetic': 541, 'DS000010|deterministic_synthetic': 247, 'DS000009|external_unverified_paraphrase': 51, 'DS000009|human_annotation': 53, 'DS000009|developer_seed': 3}

## Control

- Total wording exposures: 1200
- Realized dataset exposures: {'DS000009': 457, 'DS000010': 743}
- Unique canonical dataset-target pairs: 570
- Unique examples: 795
- Provenance exposures: {'DS000010|deterministic_synthetic': 743, 'DS000009|deterministic_synthetic': 251, 'DS000009|agent_annotation': 151, 'DS000009|human_annotation': 24, 'DS000009|external_unverified_paraphrase': 30, 'DS000009|developer_seed': 1}

Counts include repetitions. The provenance record demonstrates that Generic Core includes deterministic synthetic, agent-annotation, human-annotation, external unverified paraphrase, and developer-seed sources; it is not an all-human natural-language population.
