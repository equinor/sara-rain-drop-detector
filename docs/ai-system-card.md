# AI System Card for {{your-system-name}}

| Version | Date       | Author                   | Changes            |
|:--------|:-----------|:-------------------------|:-------------------|
| 1.0     | {{date}}   | {{author}}               | Initial version    |


## About
This document is an AI system card. It provides information about intended use and risk which may be useful
to those using or assessing the AI system. The structure of this card is loosely aligned with the requirements of the [EU AI Act Annex IV](https://artificialintelligenceact.eu/annex/4/). 
and [Article 11](https://artificialintelligenceact.eu/article/11/).

## Intended Use

{{summary of what the system is trying to accomplish, e.g. value proposition, add links to relevant recommendation from source system in case it is available}}

## Supporting documentation

  - {{ link to any published system or model cards from provider of system / model }}
  - {{ link to architecture contract }}
  - {{ link to Colab }}
  - Current TRL classification, see [TRL Guidance for AI products](https://developer.equinor.com/guidelines/trl/ai-guidance/).

## Risk
[//]: # "[EU AI Act Annex IV [5]](https://artificialintelligenceact.eu/annex/4/)"

- Detailed risk management system description.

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
|    |                |                                     |                        |

### Mitigated risk
Risk identified and mitigated.

| RC | description                          | consequence     | mitigating action                  | stakeholders |
|:---|:-------------------------------------|:----------------|:-----------------------------------|:-------------|
|    |                                      |                 |                                    |              |

### Unmitigated risk

Risk identified but not mitigated: the development team must accept or mitigate these.

| RC | description                                    | consequence     | suggested mitigating action        | stakeholders |
|:---|:-----------------------------------------------|:----------------|:-----------------------------------|:-------------|
|    |                                                |                 |                                    |              |

## Human Oversight
[//]: # "[EU AI Act Annex IV [2e], [3]](https://artificialintelligenceact.eu/annex/4/)"

- Tools and methods for human oversight.
- Description of the AI system's limitations and capabilities.
- Anticipated issues and risks.

## AI System Architecture 
[//]: # "[EU AI Act Annex IV [1a]-[1h]](https://artificialintelligenceact.eu/annex/4/)"

General description of the AI system, including versions and updates.

- Interaction with other hardware or software.
- Hardware requirements and compatibility.
- Forms of AI system delivery (e.g., API, embedded).
- User interface for deployers.
- Instructions for use and deployment.

## Data Acquisition and Preparation
[//]: # "[EU AI Act Annex IV [2a], [2b], [2d]](https://artificialintelligenceact.eu/annex/4/)"

- Development process and use of third-party tools, including pre-trained models.
- System design decisions and trade-offs.
- Data sources, selection, labeling, and preprocessing methodologies.
- [WR0158](https://docmap.equinor.com/Docmap/page/doc/dmDocIndex.html?DOCKEYID=427318)

{{ describe which information classes can be used in the system (e.g. open, internal, restricted, confidential), what guardrails are in place by provider if relevant }}

## Verification and Validation
[//]: # "[EU AI Act Annex IV [2g], [4]](https://artificialintelligenceact.eu/annex/4/)"

- Testing methodologies and data used for validation.
- Metrics for performance evaluation and justification.
- System evaluation KPIs / business metrics

## Deployment
[//]: # "[EU AI Act Annex IV [1b], [1d]](https://artificialintelligenceact.eu/annex/4/)"

- Interaction with external hardware/software.
- Deployment methods and frameworks.

## Operations and Monitoring
[//]: # "[EU AI Act Annex IV [2f]](https://artificialintelligenceact.eu/annex/4/)"

- Description of adaptive behaviors or updates.
- Compliance assurance post-adaptation.

## Post-market Phase Evaluation 
[//]: # "[EU AI Act Annex IV [9]](https://artificialintelligenceact.eu/annex/4/)"

- System for evaluating performance post-market, i.e. during Production.
- Post-market monitoring plan.

## Changes and Conformity
[//]: # "[EU AI Act Annex IV [6], [7], [8]](https://artificialintelligenceact.eu/annex/4/)"

- Description of changes made throughout the lifecycle.
- Standards and technical specifications applied.
- EU declaration of conformity.

## Notes

{{ add any notes in this section that did not fit in any of the sections above }}
