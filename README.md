# CodeAlpha_MLInBioinformatics

A local-first, unsupervised Machine Learning pipeline demonstrating a key application of ML in bioinformatics: Drug Repurposing via structural clustering. Completed as part of the CodeAlpha Bioinformatics Internship (Task 4).

## 🎯 Official Task Completed
**Bioinformatics Task 4: Mini Project – Applications of machine learning in bioinformatics**
- **Objective:** Demonstrate how ML is applied to biological/chemical data.
- **Application:** Drug Repurposing (finding new uses for existing drugs by grouping them via structural similarity).
- **Algorithm:** Unsupervised Learning (DBSCAN clustering) using Scikit-learn.
- **Feature Extraction:** Custom hash-based molecular fingerprinting (simulating ECFP/MACCS keys).
- **Architecture Note:** While bioinformatics often relies on heavy cloud APIs (like PubChem), this implementation uses an embedded local dataset (`data/local_drugs.csv`) and lightweight Python standard libraries to perform the analysis 100% offline. This ensures the tool is accessible anywhere, without compute costs or network dependencies.

## ⚙️ Installation & Execution

### Prerequisites
- Python 3.10+

```bash
pip install -r requirements.txt
