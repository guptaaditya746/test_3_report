
# Unified Counterfactual Explainer Framework for Anomaly Detection

This project is a modular, robust framework designed to test, run, and compare different counterfactual explanation (CF) methods for anomaly detection.

Its primary goal is to provide a "test bench" that can integrate external explanation methods from different GitHub repositories, even if they have conflicting software dependencies (e.g., `tensorflow 1.x` vs. `pytorch 2.x`).

The output is not a set of plots, but a single, unified `results.csv` file, allowing for rigorous, apples-to-apples comparison of method performance based on key metrics.

## 🎯 Project Goals

1.  **Modularity:** To create a "plug-and-play" architecture where any counterfactual method (EACE, COMTE, LEFTIST, etc.) can be added as a self-contained module without altering the core framework.
2.  **Robust Integration:** To solve the "Dependency Hell" problem by isolating each external method in its own virtual environment (Silo), managed by a central `subprocess` adapter.
3.  **Reproducibility:** To create a single `config.yaml` file that defines an entire experiment, from the data used to the parameters for each method.
4.  **Metrics-Driven Comparison:** To generate a single `results.csv` that logs key performance metrics (e.g., **validity**, **proximity**, **sparsity**, **runtime**) for every run, enabling objective analysis.

## 🏗️ Core Architecture: The "Conductor and Silos"

This framework operates on a "Conductor and Silos" model.

  * **The Conductor (`conductor/`):** This is your main framework. It runs in its own lightweight `conda` environment. It manages the experiment, loads data, and calls the appropriate method, but it *never* runs the method's code itself.
  * **The Silos (`external_methods/`):** These are the cloned GitHub repositories for each counterfactual method (EACE, COMTE, etc.). Each one lives in its **own, completely isolated `conda` environment**, which contains its specific, often conflicting, dependencies.
  * **The Communication:** The Conductor and Silos communicate *only* through `subprocess` calls and files on disk (in a `tmp/` directory). This is the key to managing conflicting libraries.

\<details\>
\<summary\>Click to view Architecture Diagram (Mermaid)\</summary\>

```mermaid
---
config:
  layout: elk
  theme: mc
---
flowchart TD
 subgraph CONDUCTOR["Conductor Logic (venv_main)"]
    direction TB
        Runner[["Experiment Runner<br>(main.py)"]]
        DataManager(["Data Manager<br>data_loader.py"])
        Metrics(["Metrics Engine<br>metrics.py"])
        ResultsCsv[/"results.csv"/]
  end
 subgraph ADAPTERS["Method Adapters (venv_main)"]
    direction TB
        MethodInterface[["Method Interface<br>base_method.py"]]
        EaceAdapter[["EaceAdapter<br>eace.py<br>Tmp file prep<br>Subprocess run"]]
        ComteAdapter[["ComteAdapter<br>comte.py<br>Tmp file prep<br>Subprocess run"]]
  end
 subgraph EACE_REPO["EACE Repo (venv_eace, silo)"]
    direction TB
        EaceHarness[["harness_eace.py<br>CLI parse<br>Tmp R/W"]]
        EaceLib{{"EACE Library<br>GitHub"}}
  end
 subgraph COMTE_REPO["COMTE Repo (venv_comte, silo)"]
    direction TB
        ComteHarness[["harness_comte.py<br>CLI parse<br>Tmp R/W"]]
        ComteLib{{"COMTE Library<br>GitHub"}}
  end
    DataManager -- model, scaler --> Runner
    Runner -- generate(query) --> EaceAdapter & ComteAdapter
    EaceAdapter -.-> MethodInterface
    ComteAdapter -.-> MethodInterface
    EaceAdapter -- write tmp --> TmpData[/"Temp Data<br>tmp/query.npy<br>tmp/model.joblib<br>tmp/cfs_out.npy"/]
    ComteAdapter -- write tmp --> TmpData
    EaceAdapter -- call harness --> EaceHarness
    ComteAdapter -- call harness --> ComteHarness
    EaceHarness -- read tmp --> TmpData
    ComteHarness -- read tmp --> TmpData
    EaceHarness -- write result --> TmpData
    ComteHarness -- write result --> TmpData
    EaceHarness -- uses --> EaceLib
    ComteHarness -- uses --> ComteLib
    EaceAdapter -- reads cfs_out --> TmpData
    ComteAdapter -- reads cfs_out --> TmpData
    EaceAdapter -- raw_cfs --> Runner
    ComteAdapter -- raw_cfs --> Runner
    Runner -- to Metrics --> Metrics
    Metrics -- returns metrics --> Runner
    Runner -- append row --> ResultsCsv
     Runner:::conductor
     DataManager:::conductor
     Metrics:::conductor
     ResultsCsv:::results
     MethodInterface:::adapters
     EaceAdapter:::adapters
     ComteAdapter:::adapters
     EaceHarness:::extrepo
     EaceHarness:::harness
     EaceLib:::extrepo
     ComteHarness:::extrepo
     ComteHarness:::harness
     ComteLib:::extrepo
     TmpData:::tmp
    classDef conductor fill:#e6f9ff,stroke:#007,stroke-width:2px
    classDef results fill:#cfc,stroke:#131
    classDef adapters fill:#f5f5f5,stroke:#333
    classDef tmp fill:#ffd,stroke:#333,stroke-dasharray: 4 2
    classDef extrepo fill:#fff0e6,stroke:#d66,stroke-width:2px
    classDef harness fill:#fef,stroke:#609
    linkStyle 0 stroke:#11998e,stroke-width:3px         %% DataManager _ Runner,fill:none
    linkStyle 1 stroke:#11998e,stroke-width:3px         %% Runner _ EaceAdapter and ComteAdapter,fill:none
    linkStyle 2 stroke-dasharray: 4 2,stroke:#be00be    %% EaceAdapter _ MethodInterface,fill:none
    linkStyle 3 stroke-dasharray: 4 2,stroke:#be00be    %% ComteAdapter _ MethodInterface,fill:none
    linkStyle 4 stroke:#f47c3c,stroke-width:3px         %% EaceAdapter _ write tmp,fill:none
    linkStyle 5 stroke:#f47c3c,stroke-width:3px         %% ComteAdapter _ write tmp,fill:none
    linkStyle 6 stroke:#fcb900,stroke-width:3px         %% EaceAdapter _ call-harness,fill:none
    linkStyle 7 stroke:#fcb900,stroke-width:3px         %% ComteAdapter _ call-harness,fill:none
    linkStyle 8 stroke:#fcb900,stroke-width:2px         %% EaceHarness _ read tmp,fill:none
    linkStyle 9 stroke:#fcb900,stroke-width:2px         %% ComteHarness _ read tmp,fill:none
    linkStyle 10 stroke:#7a4dfc,stroke-width:2px        %% EaceHarness _ write result,fill:none
    linkStyle 11 stroke:#7a4dfc,stroke-width:2px        %% ComteHarness _ write result,fill:none
    linkStyle 12 stroke:#005f99,stroke-width:2px        %% EaceHarness _ uses EaceLib,fill:none
    linkStyle 13 stroke:#005f99,stroke-width:2px        %% ComteHarness _ uses ComteLib,fill:none
    linkStyle 14 stroke:#e8c712,stroke-width:2px        %% EaceAdapter _ reads cfs_out,fill:none
    linkStyle 15 stroke:#e8c712,stroke-width:2px        %% ComteAdapter _ reads cfs_out,fill:none
    linkStyle 16 stroke:#99c21d,stroke-width:2px        %% EaceAdapter _ raw_cfs,fill:none
    linkStyle 17 stroke:#99c21d,stroke-width:2px        %% ComteAdapter _ raw_cfs,fill:none
    linkStyle 18 stroke:#e86309,stroke-width:2px        %% Runner _ to Metrics,fill:none
    linkStyle 19 stroke:#37a688,stroke-width:2px        %% Metrics _ returns metrics to Runner,fill:none
    linkStyle 20 stroke:#737373,stroke-width:2px        %% Runner _ append row to ResultsCsv,fill:none

```

\</details\>

## 📂 Project Structure

```
explainable-anomaly-framework/
├── conductor/                   # The main framework (runs in `conductor_env`)
│   ├── main.py                  # 1. Experiment Runner: Orchestrates the experiment.
│   ├── data_loader.py           # 2. Data Manager: Loads model, scaler, and data.
│   ├── metrics.py               # 3. Metrics Engine: Calculates validity, proximity, etc.
│   ├── base_method.py           # 4. Method Interface: The "Rulebook" all adapters must follow.
│   ├── adapters/                # 5. Method Adapters: The subprocess-calling wrappers.
│   │   ├── eace_adapter.py
│   │   └── comte_adapter.py
│   ├── config.yaml              # Master config file to define all experiments.
│   └── requirements.txt         # Pip requirements for the Conductor.
│
├── external_methods/            # The "Silos" - Cloned external repos
│   ├── eace_repo/               # (Cloned, runs in `eace_env`)
│   │   ├── harness_eace.py      # <-- Your simple CLI wrapper script.
│   │   ├── requirements.txt     # <-- The repo's original requirements.
│   │   └── ... (all other EACE project files)
│   │
│   └── comte_repo/              # (Cloned, runs in `comte_env`)
│       ├── harness_comte.py     # <-- Your simple CLI wrapper script.
│       ├── requirements.txt     # <-- The repo's original requirements.
│       └── ... (all other COMTE project files)
│
├── data/                        # All input data
│   ├── model.joblib
│   ├── scaler.joblib
│   ├── x_train.npy, y_train.npy
│   └── x_test.npy, y_test.npy
│
├── results/                     # All output
│   ├── results.csv              # The final metrics data.
│   └── analysis.ipynb           # (Optional) Jupyter notebook for plotting `results.csv`.
│
└── README.md                    # This file.
```

## 4. 🚀 Getting Started: Installation & Usage

You must set up the **Conductor** environment *and* an environment for **each Silo**.

### 1\. Set Up the Conductor

This is your main environment for running experiments.

```bash
# 1. Clone this repository
git clone <your_repo_url>
cd explainable-anomaly-framework

# 2. Create the main conda environment
conda create -n conductor_env python=3.10
conda activate conductor_env

# 3. Install the Conductor's requirements
pip install -r conductor/requirements.txt
```

### 2\. Set Up an External Method "Silo" (Example: EACE)

You must repeat this process for *every* external method you want to test.

```bash
# 1. Clone the external repo into the 'external_methods' directory
git clone https://github.com/example/eace.git external_methods/eace_repo

# 2. Create a *separate* conda environment for it
# (Use the Python version specified by that repo, e.g., 3.7)
conda create -n eace_env python=3.7
conda activate eace_env

# 3. Install its specific, conflicting dependencies
# (Use the repo's original requirements file)
pip install -r external_methods/eace_repo/requirements.txt
```

## 🔬 How to Run an Experiment

1.  **Configure:** Open `conductor/config.yaml`. Define the methods you want to run, the anomaly indices from `x_test.npy` you want to explain, and any specific hyperparameters for each method.
2.  **Run:** Activate the **conductor** environment and run `main.py`.
    ```bash
    conda activate conductor_env
    python conductor/main.py
    ```
3.  **Analyze:** The framework will run the full experiment, calling each Silo as needed. Your `results/results.csv` file will be populated with the metrics.
4.  Open `results/analysis.ipynb` (using Jupyter) to load the CSV with Pandas and generate comparison plots.

## 5. 🔌 Extending the Framework: How to Add a New Method

This is the key workflow for this project.

1.  **Silo Setup:**

      * `git clone <leftist_repo_url> external_methods/leftist_repo`
      * `conda create -n leftist_env python=3.8` (or whatever it requires).
      * `conda activate leftist_env` and `pip install -r external_methods/leftist_repo/requirements.txt`.

2.  **Create Harness:**

      * Create a new file: `external_methods/leftist_repo/harness_leftist.py`.
      * This script *must* use `argparse` to accept command-line arguments (e.g., `--query`, `--model`, `--output`).
      * It will load the files, `import` the LEFTIST library's functions, generate the counterfactuals, and save the result to the `--output` file path.

3.  **Create Adapter:**

      * Create a new file: `conductor/adapters/leftist_adapter.py`.
      * This class will inherit from `BaseMethod`.
      * Its `generate()` function will:
        1.  Save the query, model, and scaler to `tmp/` files.
        2.  Build the `subprocess.run()` command (e.g., `["conda/envs/leftist_env/bin/python", "external_methods/leftist_repo/harness_leftist.py", ...]`).
        3.  Execute the command and wait for it to finish.
        4.  Load the resulting `cfs_out.npy` file and return it.

4.  **Configure:**

      * Add `"leftist"` to the `methods_to_run` list in `config.yaml`.
      * Add a `leftist:` block under `method_params` in `config.yaml` with any parameters its harness needs.

## 6. ✅ Testing and Quality Assurance

To ensure the framework is robust and reliable, the following quality assurance measures are planned:

*   **Unit Testing:** Use `pytest` to write unit tests for core components, including the `DataManager`, `Metrics Engine`, and adapter base classes.
*   **Linting:** Enforce code style and quality using `flake8` on every commit.
*   **CI/CD:** Automate linting and testing using GitHub Actions to ensure that all changes meet quality standards before being merged.

## 7. 🗺️ Roadmap

  * Integrate `MLflow` for more robust experiment tracking (replacing `results.csv`).
  * Add unit tests (`pytest`) for the `Metrics Engine` and `DataManager`.
  * Add adapters for all target methods (EACE, COMTE, LEFTIST, NUN-CF).
  * Add more metrics (e.g., "Plausibility," "Data-Maniold Proximity") to `metrics.py`.

See the project's **GitHub Project Board** for a detailed list of tasks.