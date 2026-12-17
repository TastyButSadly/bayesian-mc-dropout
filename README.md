# Predictive uncertainty with MC dropout

Experiments on active learning and selective prediction using MC dropout, BALD, entropy, and confidence scores.

On imbalanced MNIST, BALD improved early recognition of the underrepresented digit. In the matched Fashion-MNIST experiment at 80% coverage, mean error was 14.27% with MC confidence and 15.68% with BALD.

## Project analysis

Open `Bayesian_Project_Analysis.ipynb` from the repository root. The notebook uses the saved data in `results/` and the scripts in `analysis/` to reproduce the tables and figures. Section 11 contains the code for rerunning the follow-up experiments; this is disabled by default because it can take a long time. Reruns download public datasets.

The earlier notebooks are in `notebooks/` and `experiments/`.
