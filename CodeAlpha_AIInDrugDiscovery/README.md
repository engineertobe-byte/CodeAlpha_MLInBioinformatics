# CodeAlpha_AIInDrugDiscovery

A local-first Machine Learning pipeline for predicting biological activity in drug discovery. Completed as part of the CodeAlpha Pharmaceutical Research Internship (Task 4).

## Official Task Completed

**Pharmaceutical Research Task 4: Mini Project - AI in drug discovery and repurposing**

- Objective: demonstrate the role of AI in pharmaceutical research.
- Implementation: instead of a theoretical PDF report, this repository delivers the functional Python source code of the mini-project.
- Application: predicting the biological activity of drug candidates from local molecular fingerprints.
- Algorithm: deep learning with a Multi-Layer Perceptron using Scikit-Learn.
- Architecture: 100% local execution, custom hash-based fingerprinting, zero cloud APIs, and no RDKit dependency.

## Installation And Execution

### Prerequisites

- Python 3.10+

```bash
pip install -r requirements.txt
```

### Run The ML Pipeline

```bash
python -m src.main
```

## CodeAlpha Task Checklist

- [x] Mini-project on AI in drug discovery and repurposing completed
- [x] ML algorithm used: Multi-Layer Perceptron
- [x] 100% local execution with embedded dataset and pure Python fingerprinting
- [x] Clean, modular Python code

## License And Dependencies

- Source code: Apache-2.0
- `scikit-learn`: BSD-3-Clause
- `pandas`: BSD-3-Clause
- `numpy`: BSD-3-Clause
