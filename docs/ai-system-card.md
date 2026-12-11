# AI System Card for SARA Rain Drop Detector

| Version | Date       | Author                   | Changes            |
|:--------|:-----------|:-------------------------|:-------------------|
| 1.0     | 2026-12-11 | Markus Månum Moen        | Initial version    |


## About
This document is an AI system card. It provides information about intended use and risk which may be useful
to those using or assessing the AI system. The structure of this card is loosely aligned with the requirements of the [EU AI Act Annex IV](https://artificialintelligenceact.eu/annex/4/)
and [Article 11](https://artificialintelligenceact.eu/article/11/).

## Intended Use

The SARA Rain Drop Detector determines whether the camera lens of an inspection robot is covered in rain drops. Images captured by inspection robots are analysed by downstream AI systems in [SARA](https://github.com/equinor/sara) (Storage and Analysis of Robot Acquired data). We have observed that these analyses give poor results when the image is taken through a lens covered in rain drops.

The detector receives a single anonymized image and returns `{"rain": true}` or `{"rain": false}`. It is used by SARA as a quality gate: in the analysis chains where it is enabled, it runs after anonymization and before the downstream analysis. If rain is detected, SARA skips the rest of the chain and marks the analysis run as skipped, so no downstream result is produced for that image.

The underlying assessment is that no result is better than a wrong result. Wrong readings can trigger false alerts, which lead to operator fatigue and reduce trust in the system. Inspection missions are repeated frequently, so losing a single measurement is not critical for the current use cases.

The detector does not interact with end users directly and takes no action on its own. Its only effect is whether a downstream analysis is run.

## Supporting documentation

  - [Architecture Contract AC-3180](https://org8b9f0d0d.crm19.dynamics.com/main.aspx?appid=9284c773-f710-ee11-9cbd-002248dcc582&pagetype=entityrecord&etn=ak_architecturecontract&id=5f3bafbd-ece3-f111-84e8-7ced8def017a)
  - [SARA repository](https://github.com/equinor/sara), which runs the detector as part of its analysis chains
  - [Colab: SARA](https://colab.equinor.com/technologies/737617EB-16A5-4E27-8DD5-77AD89C85103/summary). The rain drop detector is a partial delivery under SARA.
  - TODO: add link to the rain drop detector Colab entry once it has been added.
  - Model provider documentation: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
  - Current TRL classification, see [TRL Guidance for AI products](https://developer.equinor.com/guidelines/trl/ai-guidance/): TODO

## Risk
[//]: # "[EU AI Act Annex IV [5]](https://artificialintelligenceact.eu/annex/4/)"

The detector is a small, single-purpose model whose output only decides whether a downstream analysis runs. The main risks are therefore wrong gate decisions: a false positive loses a measurement, and a false negative lets a degraded image through to the downstream analysis.

In the following tables, the *risk factor category* (*RC*) is taken from [RM100 R-105908](https://aris.equinor.com/#default/item/c.requirement.Production.hholoN3kEeRmCQBQVrsUrw.-1) with the following abbreviations

| RC (Risk factor category)                       | abbreviation |
|:------------------------------------------------|:-------------|
| Human and Organisational                        | H            |
| Technical and Operational                       | T            |
| Communities and local environment               | C            |
| Politics, regulatory and security               | P            |
| Market, supply chain and business relationships | M            |


### Opportunity (upside risk)

| RC | description    | consequence                         | stakeholders           |
|:-- |:-------------- |:----------------------------------- |:-----------------------|
| T | Images degraded by rain drops are filtered out before downstream analysis | Fewer wrong readings from downstream analyses | Operations, SARA team |
| H | Fewer false alerts caused by poor image quality | Reduced operator fatigue and higher trust in automated inspections | Operations |
| T | Downstream models do not run on images that cannot be analysed reliably | Lower compute usage in the analysis pipeline | SARA team |
| T | Generic gate that can be added to any image analysis chain through configuration | New image analyses can reuse the same quality check without code changes | SARA team |

### Mitigated risk
Risk identified and mitigated.

| RC | description                          | consequence     | mitigating action                  | stakeholders |
|:---|:-------------------------------------|:----------------|:-----------------------------------|:-------------|
| T | False positive: rain detected on an image without rain | The downstream analysis is skipped and a measurement is lost | Missions are repeated frequently and a single lost measurement is not critical. Skipped runs are recorded in SARA with a skip reason, and operators can view the anonymized image. A confidence threshold of 0.25 gave no false positives on the benchmark dataset | Operations, SARA team |
| P | Images may contain people | Personal data processed by the model | Only anonymized images are used, both for training and in production. The detector runs after the SARA anonymizer | SARA team |
| T | A new model performs worse than the current one | More wrong gate decisions | New models are evaluated with the SARA benchmark protocol on a versioned dataset before release, and are released through development, staging and production | SARA team |
| T | Model cannot be reproduced | Difficult to investigate or improve the model | Training is scripted and seeded, the dataset split keeps images close in time in the same split, and the dataset is versioned in blob storage | SARA team |
| T | The training and evaluation dataset is small and comes from a limited number of camera positions | The measured performance may not represent new sites, cameras or equipment | The detector has worked well in production. If a need is observed, for example at new sites, the dataset can be extended and the benchmark re-run | SARA team |
| T | Model behaviour changes in production, for example skipping most images | Measurements are lost or degraded images are passed on without anyone noticing | The SARA dashboard shows the number of skipped analysis runs per workflow type, and operators can view the image of each skipped run | SARA team, Operations |

### Unmitigated risk

Risk identified but not mitigated: the development team must accept or mitigate these.

| RC | description                                    | consequence     | suggested mitigating action        | stakeholders |
|:---|:-----------------------------------------------|:----------------|:-----------------------------------|:-------------|
| T | False negative: rain drops are not detected | The downstream analysis runs on a degraded image and may return a wrong reading or alert | Extend the dataset with more rain examples; consider image quality checks in the downstream analyses | SARA team, Operations |
| T | Other lens conditions (snow, fog, condensation, dirt) are not part of the training data | Behaviour on these conditions is unknown; they may be missed or detected as rain | Collect and label examples of other lens conditions and decide how they should be handled | SARA team |


## Human Oversight
[//]: # "[EU AI Act Annex IV [2e], [3]](https://artificialintelligenceact.eu/annex/4/)"

### Tools and Methods for Human Oversight

- The detector takes no action beyond deciding whether a downstream analysis runs. All operational decisions based on inspection results are made by humans.
- When the detector skips an analysis, SARA marks the analysis run as `Skipped` with a skip reason. Operators can look at the anonymized image for skipped runs and make their own assessment.
- The SARA team evaluates new models with the SARA benchmark before release.

### Limitations and Capabilities

- The detector answers a single question: are there rain drops on the lens? It does not estimate how much the image is degraded, and it does not detect other lens conditions such as dirt or condensation.
- The output is a boolean. An image is classified as rain if the model finds at least one rain drop with confidence at or above the configured threshold (default 0.25).
- The detector is stateless and processes one image at a time.
- The model is trained on images from a limited number of camera positions. Performance on new sites, robots or cameras has not been evaluated.

### Anticipated Issues and Risks

The main anticipated issues are missed rain drops, wrongly skipped measurements and unknown performance on new sites and lens conditions. These are described in the [Risk](#risk) section.


## AI System Architecture
[//]: # "[EU AI Act Annex IV [1a]-[1h]](https://artificialintelligenceact.eu/annex/4/)"

### General Description

The detector is a Python command line application that runs a fine-tuned [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) object detection model with a single class, rain drop. It is developed and maintained by the SARA team. Releases are versioned with semantic version tags and GitHub releases.

```mermaid
graph LR
    A[Robot image] --> B[SARA anonymizer]
    B --> C[Rain drop detector]
    C -- rain = false --> D[Downstream analysis]
    C -- rain = true --> E[Analysis run skipped]
```

### Interaction with Other Hardware and Software

- **SARA** decides which analyses run for an inspection and starts the detector as a step in an Argo Workflows chain. SARA reads the result and skips the rest of the chain if rain is detected.
- **SARA anonymizer** produces the anonymized image that the detector reads.
- **Azure Blob Storage** holds the input images, the model file and the training and benchmark datasets.
- **Downstream analyses** in the same chain only run if no rain is detected.

### Hardware Requirements and Compatibility

Inference runs on CPU in a Kubernetes cluster in Azure; no GPU is required. Training can run on CPU, Apple MPS or CUDA.

### Forms of AI System Delivery

The detector is delivered as a container image that is run as an Argo Workflows step. It has no API or user interface of its own.

### User Interface and Instructions for Use

There is no user interface. Results are visible in SARA as the status of the analysis run. Instructions for running, training and deploying the detector are in the [README](../README.md).


## Data Acquisition and Preparation
[//]: # "[EU AI Act Annex IV [2a], [2b], [2d]](https://artificialintelligenceact.eu/annex/4/)"

- Development process and use of third-party tools, including pre-trained models.
  - The model is fine-tuned from the pre-trained Ultralytics `yolo11m.pt` model with the Ultralytics training framework. Labelling is done in Label Studio. Ultralytics is licensed under AGPL-3.0, so this project is licensed under AGPL-3.0-or-later.

- System design decisions and trade-offs.
  - **Object detection instead of image classification:** the model localises individual rain drops, which makes it possible to inspect what the model reacts to and to evaluate it at box level as well as image level.
  - **Gate instead of correction:** rainy images are skipped rather than corrected or analysed with lower confidence, because no result is preferred over a wrong result.
  - **Low confidence threshold (0.25):** a single detection above the threshold is enough to classify the image as rain. Rainy images typically contain many drops, so the image-level decision is robust even when individual boxes are uncertain.
  - **Small CPU model:** the model runs on CPU to keep cost and complexity low.

- Data sources, selection, labeling, and preprocessing methodologies.
  - The dataset consists of real images captured by inspection robots during regular missions. All images are anonymized before they are used.
  - Rain drops are labelled with bounding boxes in Label Studio and exported in YOLO format.
  - The dataset is split into training, validation and test sets. Images captured within 300 seconds of each other are kept in the same split to avoid leakage between splits.
  - Images are resized to 640 pixels by the Ultralytics framework; no other preprocessing is applied.
- [WR0158](https://docmap.equinor.com/Docmap/page/doc/dmDocIndex.html?DOCKEYID=427318)

The system processes anonymized images of industrial facilities. Training and benchmark datasets are stored in Azure Blob Storage with container-scoped access in Entra ID. No external model provider or third-party service receives the images.

## Verification and Validation
[//]: # "[EU AI Act Annex IV [2g], [4]](https://artificialintelligenceact.eu/annex/4/)"

- Testing methodologies and data used for validation.
  - The model is evaluated with the SARA benchmark protocol `rain-drop-detection@v001`, implemented in this repository and run as an Argo workflow. The benchmark runs the production container image on a versioned dataset split and stores per-image results in SARA.
  - The application code is covered by unit tests, linting and type checking in CI.

- Metrics for performance evaluation and justification.
  - Image level: accuracy, precision, recall, specificity, F1, false positive rate and miss rate. These measure the gate decision, which is what affects the downstream analysis.
  - Box level: box precision, box recall and mean IoU (match at IoU ≥ 0.50). These show how well the model localises individual drops.
  - Latest benchmark (dataset `rain-drop-detection/v001`, 145 images, 28 with rain and 117 without, confidence threshold 0.25):

    | Metric | Value |
    |:-------|:------|
    | Image accuracy | 100% (145/145) |
    | Image precision | 100% (28/28) |
    | Image recall | 100% (28/28) |
    | False positive rate | 0% (0/117) |
    | Box precision | 78.2% (165/211) |
    | Box recall | 82.1% (165/201) |
    | Box mean IoU | 0.763 |
    | Throughput (CPU) | 18.7 images/s |

- System evaluation KPIs / business metrics
  - The primary KPIs are the image-level false positive rate (lost measurements) and miss rate (degraded images passed on). No production KPIs have been defined yet.


## Deployment
[//]: # "[EU AI Act Annex IV [1b], [1d]](https://artificialintelligenceact.eu/annex/4/)"

- Interaction with external hardware/software.
  - See [AI System Architecture](#ai-system-architecture).

- Deployment methods and frameworks.
  - The container image is built and pushed by GitHub Actions. It is deployed to development on merge to `main`, to staging when a GitHub release is published, and to production through a manual promotion.
  - The Argo WorkflowTemplate and configuration are managed with Kustomize and ArgoCD in the robotics infrastructure repository. The model file is mounted read-only into the container from Azure Blob Storage.


## Operations and Monitoring
[//]: # "[EU AI Act Annex IV [2f]](https://artificialintelligenceact.eu/annex/4/)"

- Description of adaptive behaviors or updates.
  - The model does not learn or adapt in production. A new model is trained manually by the SARA team when the dataset is extended or performance issues are found.
  - Logs and traces are exported with OpenTelemetry. SARA records the status and skip reason of every analysis run.

- Compliance assurance post-adaptation.
  - A new model is benchmarked with the same protocol and dataset as the current model before it is released, and goes through development and staging before production.


## Post-market Phase Evaluation
[//]: # "[EU AI Act Annex IV [9]](https://artificialintelligenceact.eu/annex/4/)"

- System for evaluating performance post-market, i.e. during Production.
  - The number of skipped analysis runs is available in the SARA dashboard. Operators can review the image for skipped runs. There is no automated evaluation of production performance.

- Post-market monitoring plan.
  - There is no formal post-market monitoring plan. Issues reported by operators are investigated by the SARA team, and images with wrong gate decisions can be labelled and added to the dataset.


## Changes and Conformity
[//]: # "[EU AI Act Annex IV [6], [7], [8]](https://artificialintelligenceact.eu/annex/4/)"

- Description of changes made throughout the lifecycle.
  - Changes are tracked in Git, and release notes are generated for each GitHub release. Datasets and benchmark results are versioned in SARA.

- Standards and technical specifications applied.
  - The system is assessed as low risk under the EU AI Act. No harmonised standards under the AI Act have been applied.

- EU declaration of conformity.
  - Not required, as the system is assessed as low risk under the EU AI Act.

## Notes

The detector is one of several analyses in SARA. Downstream analyses that use it as a gate are documented separately.
