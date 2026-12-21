# ML Algorithms from Scratch

A hands-on implementation of fundamental machine learning algorithms using Python and NumPy.

The purpose of this project is to understand the mathematical foundations and mechanics behind common ML methods by implementing their core logic, documenting the underlying ideas, and validating the implementations with tests. Scikit-learn is used as a reference in selected experiments, not as the implementation of the algorithms themselves.

## Implemented algorithms

| Area | Algorithm | Main concepts |
|---|---|---|
| Preprocessing | Normalization | Standardization, mean, standard deviation |
| Supervised learning | Linear Regression | Ordinary least squares, least-squares solution |
| Supervised learning | Logistic Regression | Sigmoid, binary cross-entropy, gradient descent |
| Supervised learning | K-Nearest Neighbors | Distance metrics, neighbor voting, distance weighting |
| Supervised learning | Decision Tree Classifier | Gini impurity, entropy, information gain, recursive splitting |
| Ensemble learning | Random Forest Classifier | Bootstrap sampling, feature subsampling, out-of-bag evaluation |
| Unsupervised learning | K-Means | Centroid-based clustering, initialization, inertia |
| Dimensionality reduction | Principal Component Analysis (PCA) | Covariance matrix, eigendecomposition, explained variance |

## Repository structure

```text
ml-algorithms-from-scratch/
├── src/                       # Algorithm implementations
├── tests/                     # Unit and behavior tests
├── notebooks/
│   ├── development_log.ipynb  # Development and implementation notebook
│   └── visualizations.ipynb   # Visual explanations and experiments
├── docs/
│   └── algorithm_notes.md     # Mathematical notes for all algorithms
├── README.md
├── requirements.txt
└── .gitignore
```

## Documentation

The mathematical background, key equations, algorithm workflows, and implementation-specific decisions are described in [Algorithm Notes](docs/algorithm_notes.md).

The notebooks have separate purposes:

- **Development log** — a record of the implementation process, experiments, and practical decisions made while building the algorithms.
- **Visualizations** — visual demonstrations of algorithm behavior, such as regression fits, classification boundaries, tree splits, centroid updates, and PCA projections. Selected comparisons with established library implementations may also be included.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/shevablash/ml-algorithms-from-scratch.git
cd ml-algorithms-from-scratch
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the tests

Run from the repository root. Since the implementation modules are located in `src/`, add that directory to Python's module search path:

**Linux / macOS:**

```bash
PYTHONPATH=src python -m pytest
```

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH = "src"
python -m pytest
```

### 5. Open the notebooks

```bash
jupyter notebook
```

Then open a notebook from the `notebooks/` directory.

## Reproducibility

- Tests are intended to run from the repository root with a single command.
- Randomized algorithms and experiments use configurable random seeds where applicable.
- Demonstrations should fix their seeds when reproducible plots or numerical comparisons matter.
- Comparisons with reference implementations should use the same datasets and data splits.

## Scope

This is an educational and portfolio project focused on algorithmic understanding and implementation. It is not intended to replace mature, optimized production libraries. The implementations prioritize clarity of the core methods, explicit input validation, and testability over performance on large datasets.

## Tech stack

- Python
- NumPy
- scikit-learn (reference utilities and selected comparisons)
- pytest
- Jupyter
- Matplotlib and Pandas for exploratory analysis and visualizations

## License

No license has been selected yet. Until a license is added, all rights are reserved by the repository owner.
