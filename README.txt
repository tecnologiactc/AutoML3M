AutoML3M
========

Repository: https://github.com/tecnologiactc/AutoML3M
Article DOI: pending assignment. Publication details: pending. Software archival DOI and release tag: pending.

Research implementation of dataset understanding (M1), AutoGluon-oriented configuration (M2), and reporting from AutoGluon and surrogate evidence (M3).

Python 3.12 (tested local generation and evaluation)
-------------------
python -m venv .venv
Activate the environment using your operating system, then:
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python examples/offline_smoke.py
python evaluation/analyze_anonymized_ratings.py

requirements.lock.txt records the configuration-evaluation environment. The optional requirements cover Hugging Face dataset loading, MLflow tracking and the original Cloud client. Predictive and surrogate fitting use the pinned AutoGluon 1.3.0 Python 3.11 training container, rather than installing AutoGluon locally.

Cloud workflow
--------------
Configure AWS authentication through the standard AWS credential provider chain or an AWS profile outside this repository. No credential file is provided or loaded by the examples. Copy examples/cloud_settings.example.json to a location outside the repository and supply your own role and output bucket.
python examples/run_workflow.py --data PATH_TO_CSV --query "Predict Outcome, optimize recall, use at most 30 seconds" --settings PATH_TO_SETTINGS --output runs/example
The default generates M1/M2 outputs only. Add --execute-cloud to fit AutoGluon and the depth-three surrogate on SageMaker and generate the M3 report. One bounded training job is used; no endpoint or notebook instance is created. --exclude-column can apply an explicit boundary exclusion before M2.

The example applies generated column selection. AutoGluon fits its own imputation/encoding on the training partition; the full M1 cleaning plan is a recipe, not a separately executed preprocessor. Retrieval is disabled in this example. The application parameter allow list and supported AutoGluon parameters are distinct checks; configuration validity must not be equated with fitting success. Outputs retain those outcomes.

Data
----
Benchmark materials are distributed at:
https://huggingface.co/datasets/tecnologiactc/automl_llm_agent_m1
https://huggingface.co/datasets/tecnologiactc/automl_llm_agent_m2
https://huggingface.co/datasets/tecnologiactc/automl_llm_agent_m3
The Cloud example takes an explicit CSV input. The small offline smoke example uses synthetic data only. SOURCE_MANIFEST.json identifies the exact distributed implementation.

Evaluation
----------
evaluation/difficult_requests.json specifies nine requests and scoring criteria. examples/run_difficult_requests.py --data PATH_TO_DIABETES_CSV --settings PATH_TO_SETTINGS --output runs/requests runs the two configuration variants without training. Results are single-execution diagnostics, not generalization estimates.
evaluation/human_ratings_anonymized.csv supplies 42 structured ratings without names, keys, timestamps or free-text notes; the adjacent standalone script reproduces means, ordinal agreement and case-bootstrap intervals. Low agreement and sample restrictions remain part of the interpretation.

Third-party software is installed as dependencies and retains its own licensing. No third-party model weights, raw clinical data, credentials, personal evaluator details or private logs are included. No new license grant is selected by this source distribution.

Pinned benchmark snapshots
-------------------------
benchmark_revisions.json records immutable public snapshot identifiers. With the optional Hugging Face dependencies installed, run python examples/fetch_benchmarks.py --output data. These are distribution snapshots; recorded input hashes remain authoritative for numerical replication.

Publication metadata
--------------------
PUBLICATION_METADATA.json and CITATION.txt retain pending article DOI, software DOI, release tag, volume, issue and final publication date.

Judge specification
-------------------
judge_specification.txt contains the complete scoring prompts, associated generation prompts, score keys, payload construction and parsing rules. The same content is reproduced in the Supplementary Information appendix. Source paths and SHA-256 values identify the distributed implementation.
