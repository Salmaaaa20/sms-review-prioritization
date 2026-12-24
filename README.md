# Can Confidence Guide Error Prioritization in SMS Spam Detection?

Code for the paper by Youssef Wael, Salma Maher, Shahd Mahmoud and Nermin Negied (Faculty of Computer Science, MSA University, Giza, Egypt).

The study simulates a review queue that takes the 4.52% least confident predictions of an SMS spam classifier. It measures how many classification errors that queue would capture and how many remain among the automated decisions. No human reviewers are involved: errors are counted against existing dataset labels.

This repository rebuilds every partition from the public source files, refits the classifiers, and regenerates the paper's tables and figures. It contains no SMS text, contact fields or per-message predictions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12 (also tested on 3.13)
pip install -r requirements.txt

python lexical.py        # NB, Word, Char on UCI, Super SMS and ExAIS      (~1 min)
python size_check.py     # training-size study, Fig. 1                    (~1 min)
python analysis.py       # Tables II-IV, Figs. 2-3 data, intervals, checks (~3 min)
python figures.py        # redraws Figs. 1-3 into results/figures/
python check_paper.py    # compares results/ with the numbers in the paper
```

The three data sources download automatically on first use and are verified by SHA-256 before anything runs.

### Adding the DistilBERT models (Frozen, Tuned, Blend)

```bash
pip install -r requirements-neural.txt
python neural.py         # feature extraction + last-block fine-tuning      (~15-30 min on CPU)
python analysis.py       # rerun: Frozen, Tuned and Blend now appear everywhere
python figures.py
python check_paper.py
```

`neural.py` downloads `distilbert/distilbert-base-uncased` at revision `12040accade4e8a0f71eabdb258fecc2e7e948be` from Hugging Face. To use a local copy, set `DISTIL_DIR` to its folder.

## What each script reproduces

| Paper | Script | Output in `results/` |
| --- | --- | --- |
| Table I, Section III-A (partitions) | `corpora.py`, `exais.py` | `audit.json`, `exais_audit.json` |
| Fig. 1 (training size) | `size_check.py` | `size.csv`, `figures/training.pdf` |
| Tables II and III (fixed review budget) | `lexical.py`, `neural.py`, `analysis.py` | `tables_2_3.csv` |
| Table IV (fixed confidence cutoff) | `analysis.py` | `table_4_cutoff.csv` |
| Fig. 2, Section V-C (gain over random selection) | `analysis.py` | `fig2_gains.json`, `figures/gain.pdf` |
| Section V-D, Fig. 3 (oracle bound, review fraction) | `analysis.py` | `oracle.csv`, `fig3_curve.csv`, `figures/workload.pdf` |
| Section V-F (calibration, expected errors) | `analysis.py` | `calibration.csv` |
| Bootstrap intervals | `analysis.py` | `intervals.json`, `fig2_gains.json` |
| Seven-fold rotations, near duplicates, repeated deliveries, surface cues | `analysis.py` | `summary.json`, `rotations.csv` |

The `results/` folder in this repository holds the aggregate outputs of the lexical run (NB, Word and Char). Rerun `analysis.py` after `neural.py` to add the DistilBERT models.

## Data

| Corpus | Source | Version | SHA-256 of downloaded file |
| --- | --- | --- | --- |
| UCI SMS Spam Collection | UCI Machine Learning Repository, doi:10.24432/C5CC84 | archive `sms+spam+collection.zip` | `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3` |
| Super SMS | github.com/smspamresearch/spstudy, `Data/super_sms_dataset.csv` | commit `a0889f36fb59e23a7f853a6932485d93d18b8afc` | `ba825b468b59fb229cc56c15a6c2d14d593a88051d54ea2f402166bf2ab894d3` |
| ExAIS | github.com/AbayomiAlli/SMS-Spam-Dataset, `ExAIS_SMS Spam Dataset.zip` | commit `228408132fe5ab4edd884e8111c693bc1eabe385` | `5911f5bb8ec6a6bf29068de1a44f27cad660d2334a446f2e3cf11220d8bdf222` |

Files are saved to `data/`, which is excluded from version control. Each corpus remains subject to the terms of its original host.

Preparation follows Section III-A of the paper:

- **Normalization.** Text is lowercased and whitespace is collapsed. All copies of a text with conflicting labels are dropped, and one copy of every other text is kept.
- **Templates for grouping.** For grouping only, a template is built with NFKC normalization and case folding, a common token for web and email addresses, a common token for digit runs, and the ordered alphanumeric tokens. The classifiers see the normalized message text.
- **Cross-corpus overlap.** Super SMS texts that match a UCI text or template are removed before partitioning.
- **Partitions.**
  - UCI: the pilot's two stratified splits, seed 42.
  - Super SMS: seven stratified, shuffled group folds by template, seed 42. Fold 0 is the test set, fold 1 validation, and the rest training.
- **ExAIS.**
  - Only incoming messages are kept. A body that contains unquoted commas is rejoined, and trailing separators are removed.
  - Contributor files are read in lexicographic name order (`1.csv`, `10.csv`, `11.csv`, ...). This order decides which contributor keeps a text that appears in several files, and it fixes the row order used by the bootstrap.
  - Texts sharing a template with UCI or Super SMS are removed.
  - ExAIS is used for testing only.

## Settings

| Setting | Value |
| --- | --- |
| Review budget | q = round(N x 35/774), about 4.52% of each batch |
| Queue order | smallest absolute score first; ties broken by a fixed permutation, seed 314159 |
| Fixed cutoff | (q_v + 1)st smallest absolute validation score; messages strictly below it are referred |
| Word | TF-IDF word 1-2 grams, min_df 2, sublinear TF; balanced logistic regression, C = 1, liblinear |
| NB | same features; multinomial naive Bayes, alpha = 1 |
| Char | TF-IDF character 3-5 grams within word boundaries, min_df 3, at most 120,000 features; balanced logistic regression, C = 1 |
| Frozen | mean of final DistilBERT states, standardized; balanced logistic regression, C = 0.1 |
| Tuned | sixth Transformer block + linear head, dropout 0.1, 2 epochs, batch 64, AdamW (5e-5 block, 5e-4 head), weight decay 0.01, clipping 1.0, seed 42 (UCI also 7 and 73) |
| Blend | equal-weight mean of temperature-scaled Word, Char and Tuned scores |
| Temperature | one per model, fitted on source validation scores, log T in [-3, 3] |
| Bootstrap | 2,000 paired resamples, seed 20261212; templates on Super SMS, contributor files (or templates) on ExAIS |
| Training-size study | seeds 11, 23, 42, 57, 89; nested samples of 1,000, 3,611, 10,000 and 20,000 messages |

## Checking the results against the paper

`check_paper.py` compares 178 lexical values and 31 DistilBERT values with the numbers printed in the paper. With the pinned versions in `requirements.txt`, the lexical run matches 175 of 178. These three differ:

| Paper value | This repository | Note |
| --- | --- | --- |
| Table IV, Char on ExAIS: 1,209 referred | 1,208 | One message lies 0.0007 above the cutoff; the remaining errors (547) agree |
| Table IV, Char on ExAIS: risk 29.55% | 29.54% | Follows from the line above |
| Section V-F: 233.1 expected errors (Char, ExAIS) | 233.0 | Sum of 1 - confidence; the observed 998 errors agree |

The DistilBERT numbers depend on hardware and numeric precision. Small differences from the paper are possible. For example, an earlier CPU run left 6 Frozen errors outside the Super SMS queue, where the paper reports 5.

## Repository layout

```
corpora.py        UCI and Super SMS download, cleaning, overlap removal and partitions
exais.py          ExAIS download and preparation
baseline.py       Word classifier and the fixed-budget queue
lexical.py        NB, Word and Char scores for every source and test corpus
phase2.py         DistilBERT building blocks (feature cache, last-block fine-tuning, inference)
neural.py         Frozen and Tuned scores for every source and test corpus
size_check.py     training-size study (Fig. 1)
analysis.py       tables, cutoff policy, gains, oracle bound, calibration, bootstrap, robustness
figures.py        redraws Figs. 1-3 from results/
check_paper.py    compares results/ with the paper
results/          aggregate outputs (no messages, no per-message predictions)
```

`results/scores/`, `data/` and `cache/` are created locally and ignored by git. `results/scores/` holds per-message scores, so do not publish it.

## Citation

If you use this code, please cite the paper (citation details to be added after publication).
