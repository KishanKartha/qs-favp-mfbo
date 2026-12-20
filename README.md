# qs-favp-mfbo

 
Code accompanying the paper:
 
> Kartha, K.; James, A. Queue-Scheduled Multi-Fidelity Bayesian Optimisation with 
> Cross-Fidelity Anomaly Resolution for Laboratory Deployment. 
> Mach. Learn. Knowl. Extr. 2026, 8, 268. https://doi.org/10.3390/make8090268
 
Two ideas are implemented here. The first is a queue-scheduling layer for
multi-fidelity Bayesian optimisation, which batches expensive measurements
so the fixed overhead of a shared facility is paid once per batch instead of
once per sample. The second is FAVP, a verification protocol that flags
anomalous cheap observations, repeats them, and — if the replicate
disagrees — promotes the point to the next fidelity for arbitration rather
than discarding it. Both mechanisms are evaluated on three synthetic
functions and on the P3HT-CNT dataset of Bash et al. (2021). The live
laboratory deployment described in the paper used the same decision logic
inside a Gradio interface; that part of the code is specific to our lab and
is not included here.

<img width="1524" height="846" alt="GA_final" src="https://github.com/user-attachments/assets/a2ea7266-5141-4d4d-96ee-46baa509f0e1" />


## Install

Python 3.9 or newer. From a fresh virtual environment:

```bash
#git clone <this repo url> 
cd qs-favp-mfbo
pip install -e .
```

## Quickstart

The fastest way to check everything is working end-to-end is by running the catastrophic-noise benchmark on the two-dimensional Styblinski-Tang
function with three seeds (a few minutes on GPU, longer on CPU):

```bash
cd benchmarks/synthetic
python run_catastrophic.py --function st2d --n_seeds 3
```

Output lands in the `benchmarks/synthetic/results/`: a pickle with per-seed logs, a three-panel PNG, and a text summary. Numbers will not match the
paper exactly at three seeds, but the method ordering (FAVP < no-FAVP < naive) should already be observable.

## What reproduces what

All paper numbers come from the scripts in `benchmarks/`. Defaults are set to the values used in the paper, so no arguments are needed for a faithful
reproduction.


See `benchmarks/synthetic/README.md` and `benchmarks/p3ht_cnt/README.md`. TheP3HT-CNT benchmark needs the Bash et al. dataset, which is not redistributed
here; that README has the link.

## Layout

```
qsmfbo/
core.py         queue-scheduling framework and the MF-MES baseline
favp.py         FAVP protocol and the catastrophic-noise benchmark
benchmarks/
synthetic/      runners for the synthetic experiments
p3ht_cnt/       three-fidelity benchmark and its runner
```

The package `qsmfbo` contains the general two-fidelity framework. The
three-fidelity P3HT benchmark is intentionally kept as a separate standalone
module under `benchmarks/p3ht_cnt/`  it is the same code that produced the
numbers in the paper, preserved so the results reproduceexactly.

