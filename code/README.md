# Recording-Device Confounds in Vocal Strain Classification of One-Octave Sustained Singing

Code for the article *"Recording-Device Confounds in Vocal Strain Classification of One-Octave
Sustained Singing"* by Refanthi Eunike Siregar and Hery Heryanto (Universitas Bunda Mulia), Jurnal Telematika.

The study classifies perceived vocal strain (Normal-Mild vs. Moderate-Severe) in 87 recordings from
87 choir singers, each singing sustained notes on /a/ across one octave, and checks how strongly the
recording device confounds the result. All models are evaluated with leave-one-singer-out
cross-validation (LOSO-CV), and every data-dependent step is fitted on the training singers only.

## Data

The extracted features and the anonymized metadata are archived on Zenodo:
**DATASET DOI: (fill in after publishing the dataset on Zenodo)**

| File | Content |
|---|---|
| `metadata.csv` | one row per singer: anonymized ID, label, recording source, file format, sample rate, voice type, sex, labels of the three raters |
| `handcrafted_frames.npz` | per-frame MFCC (20), cepstral peak prominence, and 10 eGeMAPSv02 low-level descriptors |
| `wavlm_embeddings.npz` | WavLM Base+ embeddings (mean of layers 6-12) per second and over the whole sung signal, plus the time-averaged output of all 13 layers |

Each recording is stored in six variants: without/with the Audacity-style compressor (`c0`/`c1`) and
original or two simulated-device copies (`a0`, `a1`, `a2`). Keys have the form
`<singer_id>__c<0|1>_a<0|1|2>__<array>`.

The raw recordings are not public, because the singers consented to research use of their voices but
not to public release. They are available from the corresponding author on reasonable request.

## Reproducing the results

```bash
pip install -r requirements.txt
# put metadata.csv and the two .npz files from Zenodo in ./data
python run_experiments.py --data data                       # main results
python run_experiments.py --data data --n-perm 1000 --seeds # + permutation test and 5-seed runs (slow)
```

The script prints and saves (in `results/`) the device-confound check (Fig. 3), Experiments A-C
(Tables III-IV), the final models and the MFCC baseline (Table V), the statistical tests, the
subgroup analysis (Table VI), and the inter-rater agreement (Fleiss' kappa).

Logistic regression, SVM, and kNN are deterministic and reproduce the article exactly (final SVM:
accuracy 73.6%, MCC 0.474, AUC 0.773). Random Forest and XGBoost depend on the row order and the
random seed, so single runs can differ by a few points from the article; the article therefore also
reports their mean and standard deviation over five seeds (`--seeds`).

## Feature extraction from audio

`src/features_from_audio.py` contains the full preprocessing and feature extraction (mono, 16 kHz,
DC removal, 60 Hz high-pass, singing onset/offset detection, optional compressor, simulated-device
augmentation, RMS normalization, MFCC/voice-quality frames with openSMILE, WavLM Base+). It needs the
raw audio and the optional packages listed in `requirements.txt`. Augmented copies are seeded per
recording, so re-extracting with different file identifiers gives different (but equivalent) copies.

## Repository structure

```
run_experiments.py           reproduces all tables and statistics from the public features
src/pipeline.py              feature tables, LOSO-CV, device normalization, models, metrics
src/features_from_audio.py   preprocessing and feature extraction from raw audio
requirements.txt
CITATION.cff
LICENSE                      MIT (code)
```

## Citation

Please cite the article and this software (see `CITATION.cff`). The DOI of this software is shown on
its Zenodo page.

## License

Code: MIT. Features and metadata on Zenodo: CC BY 4.0.
