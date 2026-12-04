# Project Structure - HACKS 2026

## 📁 Complete Directory Structure

```
HACJ2026/
│
├── 📄 .gitattributes              # Git attributes configuration
├── 📄 .gitignore                  # Git ignore rules (excludes CSV files, env files, etc.)
├── 📄 README.md                   # Main project documentation
├── 📄 requirements.txt            # Python dependencies
│
├── 📂 Docs/                       # Documentation folder
│   ├── Architecture.md            # System architecture diagrams
│   ├── notes.md                   # Project notes and requirements
│   ├── project-development.md     # Project development guidelines
│   └── PROJECT_STRUCTURE.md       # This file - project structure documentation
│
├── 📂 input/                      # Input data files
│   ├── corrosions_training.csv    # Corrosion observation dates (758 aircraft)
│   ├── environment_training.csv   # Monthly environmental data (training)
│   ├── environment_test.csv       # Monthly environmental data (test, 142 aircraft)
│   ├── sample_submission.csv      # Submission template (164 rows)
│   └── corrosion_environment_training_clean_processed.csv  # Processed training data (1270 rows)
│
├── 📂 src/                        # Source code
│   ├── features.py                # Loading, labels, preprocessing, feature engineering
│   ├── models.py                  # HistoryFeatureBuilder, baselines, boosting, PGNN, calibration
│   └── train.py                   # Cross-validation, model comparison, final submission
│
├── 📂 scripts/                    # Utility scripts
│   ├── clean_submission.ps1       # PowerShell script to clean submission format
│   └── run_tests.cmd              # Command script to run tests
│
├── 📂 tests/                      # Test files
│   └── test_data_contract.py      # Data validation and contract tests
│
└── 📂 outputs/                    # Best results kept in the repository
    ├── 📂 notebook/               # Model comparison (grouped 5-fold CV)
    │   ├── model_results.json     # Brier / AUC / log-loss per model
    │   ├── paired_metrics.json    # Pair accuracy per model
    │   ├── run_summary.json       # Best model summary
    │   └── calibration_oof.png    # Calibration plot
    └── 📂 final/
        └── full_submission_validation.json  # Final model report
```

## 📋 File Categories

### Documentation Files
- **README.md**: Main project documentation with overview, architecture, and usage
- **Docs/Architecture.md**: Detailed system architecture with Mermaid diagrams
- **Docs/notes.md**: Project context, requirements, and business case
- **project-development.md**: Development rules and conventions

### Data Files (in `input/`)
All CSV files containing training and test data:
- Training observations: 758 aircraft with corrosion dates
- Training environment: Monthly environmental data
- Test environment: 142 aircraft for prediction
- Processed dataset: 1270 labeled samples (654 class 0, 616 class 1)

### Source Code (in `src/`)
Python modules for analysis and model training:
- **features.py**: constants and stateless functions
  - Data loading, label reconstruction, delivery dates
  - Imputation / clipping helpers
  - Physics features (wetness, salt, acid, dose), cumulative and rolling sums
  - Submission helpers (pair overrides, ids)
- **models.py**: classes
  - `HistoryFeatureBuilder` (fitted on training aircraft only)
  - `ConstantPrevalenceModel`, `LogisticRegressionModel`, `GradientBoostingModel`
  - `PhysicsGuidedNet` + `PGNNModel` (needs PyTorch)
  - `ProbabilityShrinker` (calibration towards 0.5)
- **train.py**: entry point
  - `--stage analysis`: grouped 5-fold CV of every model -> `outputs/notebook/`
  - `--stage submission`: final gradient boosting -> `outputs/final/`

### Scripts (in `scripts/`)
Utility scripts for automation:
- **clean_submission.ps1**: PowerShell script to format submission files
- **run_tests.cmd**: Batch script to execute test suite

### Tests (in `tests/`)
Validation and testing:
- **test_data_contract.py**: Validates data schemas, label reconstruction, and submission format

### Outputs (in `outputs/`)
Generated results and artifacts:
- Model predictions
- Evaluation metrics
- Visualizations
- Submission files

## 🎯 Key Design Principles

### 1. Separation of Concerns
- **Docs/**: All documentation separate from code
- **input/**: Raw data files (read-only)
- **src/**: Source code and logic
- **scripts/**: Automation and utilities
- **tests/**: Validation and testing
- **outputs/**: Generated results (timestamped)

### 2. Convention Compliance
Following [`project-development.md`](../project-development.md:1) guidelines:
- ✅ Documentation in `Docs/` folder (except README.md)
- ✅ Architecture diagrams in `Docs/Architecture.md`
- ✅ Scripts in `scripts/` folder
- ✅ Input data in `input/` folder
- ✅ Timestamped outputs in `outputs/` folder
- ✅ `.gitignore` file with proper exclusions
- ✅ README.md with architecture and workflow diagrams

### 3. Data Flow
```
input/ → src/ → outputs/
  ↓       ↓        ↓
 Raw   Process  Results
```

### 4. Version Control
- `.gitignore` excludes:
  - Large CSV files (except sample_submission.csv)
  - Environment files (.env)
  - Folders starting with underscore (_*)
  - Python cache and build artifacts
  - IDE configurations

## 🔄 Workflow

1. **Data Loading**: Read CSV files from `input/`
2. **Processing**: Execute scripts in `src/`
3. **Validation**: Run tests from `tests/`
4. **Output**: Save results to `outputs/` with timestamps
5. **Documentation**: Update `Docs/` as needed

## 📊 Data Contract

### Input Files
- **corrosions_training.csv**: 790 rows, 4 columns
- **environment_training.csv**: ~50K rows, 35 columns
- **environment_test.csv**: ~15K rows, 35 columns
- **sample_submission.csv**: 164 rows, 2 columns

### Output Files
- **Submission format**: CSV with `id,corrosion_risk`
- **Metrics**: JSON files with evaluation results
- **Visualizations**: PNG files for plots

## 🛠️ Development Workflow

1. **Setup**: Create virtual environment
2. **Install**: Install dependencies
3. **Test**: Run `scripts/run_tests.cmd`
4. **Develop**: Modify files in `src/`
5. **Execute**: Run analysis scripts
6. **Validate**: Check outputs in `outputs/`
7. **Submit**: Use cleaned submission files

## 📝 Notes

- All Python code uses English for variables and functions
- Documentation is in French (as per project requirements)
- Timestamps are used for output files to track versions
- The project follows Airbus official labeling convention:
  - `corrosion_risk = 1` at observation month
  - `corrosion_risk = 0` exactly 24 months before
  - No labels for intermediate months

## 🔐 Security

- `.env` files are excluded from version control
- Large data files are not committed to Git
- Sensitive information should be stored in environment variables

## 📈 Future Enhancements

Potential additions to the structure:
- `models/`: Saved model artifacts
- `notebooks/`: Jupyter notebooks for exploration
- `config/`: Configuration files
- `logs/`: Execution logs
- `requirements.txt`: Python dependencies