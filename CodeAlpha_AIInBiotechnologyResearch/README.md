# CodeAlpha_AIInBiotechnologyResearch

A local-first Machine Learning pipeline for predicting compound toxicity in biotechnology research. Completed as part of the CodeAlpha Biotechnology Internship (Task 4).

## Official Task Completed

**Biotechnology Task 4: Mini-Project - AI/ML applications in biotechnology research**

- Objective: demonstrate how AI/ML is applied to biotechnology research.
- Implementation: instead of a theoretical PDF report, this repository delivers the functional Python source code of the mini-project.
- Application: predicting the toxicity of chemical compounds from physico-chemical properties such as molecular weight, LogP, hydrogen bond counts, and TPSA.
- Algorithm: supervised learning with a Random Forest classifier using Scikit-Learn.
- Architecture: 100% local execution, zero cloud APIs, and zero external network requests.

## Installation And Execution

### Prerequisites

- Python 3.10+

```bash
pip install -r requirements.txt
```

### Run The ML Pipeline

```bash
python -m src.pipeline
```

## CodeAlpha Task Checklist

- [x] Mini-project on AI/ML applications in biotechnology research completed
- [x] ML algorithm used: supervised classification with Random Forest
- [x] 100% local execution with embedded CSV data
- [x] Clean, modular Python code

## License And Dependencies

- Source code: Apache-2.0
- `scikit-learn`: BSD-3-Clause
- `pandas`: BSD-3-Clause
- `numpy`: BSD-3-Clause
