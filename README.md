# Fair Human–AI Review of Bank Fraud Alerts

**Samsung Innovation Campus AI Capstone · Group 9 · Umut Türkmen**

Banks use a model to screen online account applications. Risky ones are flagged, and analysts decide whether to accept or reject them. Analysts have limited time and make different mistakes, and genuine customers aged 50 and over are wrongly rejected more often than younger ones.

This project decides **who should handle each flagged application: the model or a specific analyst**. It looks for the lowest cost of mistakes while respecting two limits: the workload of each analyst and the age gap in wrongful rejections.

## Main result

Final test on month 8, which was not used for any earlier choice:

| Method | Cost per 100 flagged cases | Age gap (points) | Fraud caught |
|---|---:|---:|---:|
| Model decides alone | 4.60 | 5.82 | 95.8% |
| Assignment without an age limit | 2.98 | 3.42 | 94.7% |
| **Assignment with the age limit (our method)** | **2.99** | **1.82** | **94.6%** |
| Our method + safety margin | 3.03 | 1.47 | 94.5% |

Compared with the model alone, our method **costs 35% less**. Compared with an assignment that looks only at cost, it **almost halves the age gap at practically the same cost**.

- **Cost:** a missed fraud counts as 1 and a wrongful rejection as 0.057, the weighting used with the source data.
- **Age gap:** the share of genuine applicants aged 50 and over who are wrongly rejected, minus the same share for those under 50. It covers *all* genuine applicants, not only the flagged ones.
- **Fraud caught:** share of the fraud among flagged cases.

## How it works

```mermaid
flowchart LR
    A[Flagged application] --> B["1. Fraud score<br/>How likely is fraud?"]
    B --> C["2. Analyst models<br/>How likely is each analyst<br/>to be wrong on this case?"]
    C --> D["3. Fair assignment<br/>Lowest cost within the limits"]
    D --> E[Model decides]
    D --> F[A specific analyst decides]
```

1. **Fraud score.** LightGBM (machine learning) is compared with a neural network (deep learning).
2. **Analyst models.** For each case and analyst, the models ask: would this analyst reject the case if it were genuine, and if it were fraud? LightGBM is compared with a neural network that learns a short profile (embedding) of each analyst.
3. **Fair assignment.** A linear program gives every case to one decision-maker. No analyst exceeds the workload limit, and the expected age gap stays below a chosen limit.

## Data

Both sources are public and **simulated**: no real customer or analyst appears in them.

| Source | Content |
|---|---|
| [Bank Account Fraud (BAF)](https://arxiv.org/abs/2211.13358), base file | 1,000,000 applications, 30 features, 8 months, 1.10% fraud |
| [FiFAR](https://doi.org/10.6084/m9.figshare.28351172) | Decisions of 50 simulated analysts on 30,622 flagged applications (months 4–8) |

The data is not stored in this repository. The notebooks download it (about 210 MB) and check the file.

## The project step by step

### 1. Idea Proposal
[Read the report](docs/Idea%20Proposal%20-%20Fair%20Fraud%20Review.pdf)

Defines the problem, the goal and the two datasets. The project supports SDG 10 (equal opportunity, target 10.3) and SDG 8 (access to banking, target 8.10).

### 2. Literature, Data and Technology Review
[Read the report](docs/Literature%20Data%20Technology%20Review.pdf) · [Data exploration notebook](notebooks/Fair_Fraud_data_exploration.ipynb)

- Among the studies reviewed, none combines a workload limit for each analyst with a direct limit on the age gap for a team of fraud analysts.
- Genuine applicants aged 50 and over are flagged 3.4 times as often as younger ones. Most of the gap therefore appears *before* an analyst sees the case.
- The fraud rate rises over time, so models must be tested on later months.

This led to three questions:
1. Can the age gap be limited from start to finish, and at what cost?
2. Does the limit still hold in a later month?
3. How many past decisions are needed per analyst?

### 3. Concept Note and Implementation Plan
[Read the report](docs/Concept%20Note%20and%20Implementation%20Plan.pdf)

Describes the three-step method, the system design, the tools, the schedule, the risks and the ethical questions.

### 4. Data Preparation and Model Exploration
[Read the report](docs/Data%20Preparation%20and%20Model%20Exploration.pdf) · [Modeling notebook](notebooks/Fair_Fraud_modeling.ipynb)

- Hidden missing values were marked, one constant column was removed, and nine new features were tested.
- LightGBM gave the best fraud score (AUC 0.696 on flagged cases). The neural network reached 0.649.
- Both analyst models clearly beat each analyst's past average.
- A first check gave a cost of only 0.40, which was too good to be true: the simulated analysts were far easier to predict than real ones. This was corrected in the next step.

### 5. Model Refinement and Final Test
[Read the report](docs/Model%20Refinement%20and%20Final%20Test.pdf) · [Refinement and test notebook](notebooks/Fair_Fraud_refinement_and_test.ipynb)

- **Realistic analysts:** 45% of each analyst's decisions were exchanged between similar cases, until they were about as hard to predict as real analysts (AUC 0.93 → 0.75).
- **Better models:** tuning, feature selection and combining two scores raised the fraud score slightly. It reached an AUC of 0.723 on flagged cases in month 8.
- **Limits added:** teams of 10 analysts review at most 70% of the cases, and the expected age gap may be at most half of what it would be without a limit.
- **Final test:** all choices were fixed before month 8 was opened. Results are averages over 12 random teams.

## Answers to the three questions

| Question | Answer |
|---|---|
| Can the age gap be limited from start to finish? | Yes. It fell from 3.42 to 1.82 points at practically no extra cost. A limit on flagged cases alone hardly helps (3.11). |
| Does the limit hold in a later month? | Better with a safety margin: 11 of 12 teams stayed within the limit in month 8, against 5 without it. An earlier margin failed in month 7, so more months are needed to confirm this. |
| How many decisions per analyst are needed? | About 100 for LightGBM and 250 for the neural network. With more data, the neural network is slightly better. |

## Demo app

The demo lets you try the assignment on the 4,457 flagged applications of month 8. It uses saved predictions, so it needs neither the full dataset nor a GPU.

**What it does**
- You choose one of 12 teams, the share of cases analysts review, and how much of the age gap is allowed.
- It assigns all cases again and shows the cost, the fraud caught and the age gap, compared with the model deciding alone.
- It shows wrongful rejections by age group and the number of cases per analyst.
- For any single case, it shows who decides and the expected mistakes of every option.

**How to run it** (Python 3.10 or newer)

```bash
git clone https://github.com/edasaruhan/SIC_AI_20_Capstone_Group_9.git
cd SIC_AI_20_Capstone_Group_9/demo
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The page opens in the browser. If it does not, go to `http://localhost:8501`. Press `Ctrl + C` in the terminal to stop it.

**Try this:** with Team 1 and 70% review, move the allowed age gap from 100% to 50%. The gap falls from 3.60 to 1.83 points, while the cost only moves from 2.93 to 2.94.

## Running the notebooks

The notebooks were written for Google Colab. Each one downloads the data itself and can run on its own.

| Notebook | Content | Open |
|---|---|---|
| `Fair_Fraud_data_exploration` (01 in the reports) | Data quality, fraud over time, age gap, analysts | [Colab](https://colab.research.google.com/github/edasaruhan/SIC_AI_20_Capstone_Group_9/blob/main/notebooks/Fair_Fraud_data_exploration.ipynb) |
| `Fair_Fraud_modeling` (02 in the reports) | Cleaning, features, first models. About 15 minutes | [Colab](https://colab.research.google.com/github/edasaruhan/SIC_AI_20_Capstone_Group_9/blob/main/notebooks/Fair_Fraud_modeling.ipynb) |
| `Fair_Fraud_refinement_and_test` (03 in the reports) | Refinement, assignment, final test. About 40 minutes | [Colab](https://colab.research.google.com/github/edasaruhan/SIC_AI_20_Capstone_Group_9/blob/main/notebooks/Fair_Fraud_refinement_and_test.ipynb) |

Use a T4 GPU for the last two (*Runtime → Change runtime type*), then choose *Runtime → Run all*.

## Repository structure

```
├── docs/         Five reports, one per assignment
├── notebooks/    Data exploration, modeling, refinement and final test
├── demo/         Streamlit app, assignment code and saved predictions
└── README.md
```

**Tools:** Python, pandas, LightGBM, PyTorch, scikit-learn, SciPy (HiGHS), Matplotlib, Streamlit

## Limitations

- **Simulated data.** The results show that the method works in principle, not how much a real bank would save.
- **A side effect.** Among flagged cases only, the gap turns around: genuine older applicants are rejected less often than younger ones (36% against 49%). This makes up for the extra alerts they receive. Whether that is acceptable is a decision for people, not for the model.
- **Fraud probabilities drift.** In month 8 the model expected 12.3% fraud among flagged cases, and the actual rate was 16.0%.
- **Two age groups only.** Other groups were not studied.

## Main references

- Jesus, S., et al. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation.* [arXiv:2211.13358](https://arxiv.org/abs/2211.13358)
- Alves, J. V., et al. (2025). *A benchmarking framework and dataset for learning to defer in human-AI decision-making.* Scientific Data, 12, 506. [Data](https://doi.org/10.6084/m9.figshare.28351172)
- Alves, J. V., et al. (2024). *Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints.* [arXiv:2403.06906](https://arxiv.org/abs/2403.06906)
- Keswani, V., et al. (2021). *Towards Unbiased and Accurate Deferral to Multiple Experts.* [arXiv:2102.13004](https://arxiv.org/abs/2102.13004)

The full reference lists are in the reports.
