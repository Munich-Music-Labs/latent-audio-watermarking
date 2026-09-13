# Latent Audio Watermarking for Robustness to Neural Codec Resynthesis

**Lovro Brulec** · **Sahil Karawade** · **Leonard Kinzinger**

[Munich Music Labs](https://munichmusiclabs.com/)

<a href='https://todo'><img src='https://img.shields.io/badge/Paper-arXiv-red'></a>


## Abstract

Existing waveform-domain audio watermarks are robust to many conventional distortions but can degrade substantially under neural codec resynthesis. We investigate whether continuous neural codec latents provide a suitable embedding space using a restricted formulation built around frozen pretrained EnCodec. To test this, a feedforward embedder maps a multi-bit payload to an additive latent perturbation decoded through the unchanged codec decoder.

Compared with AudioSeal and WavMark, the latent watermark degrades more gradually under repeated and low-bitrate EnCodec resynthesis, transfers to unseen DAC, and retains high detection under most waveform distortions, though message recovery degrades under filtering and smoothing. Substantial EnCodec robustness emerges even without codec-resynthesis supervision, indicating that this behavior is inherent to the latent formulation and is further strengthened by codec-aware training. Learned perturbations are also preserved more strongly through codec cycling than equal-norm random controls, with preservation depending more on channel-specific allocation than temporal structure. Although end-to-end quality is lower than for waveform-domain baselines, part of the degradation is attributable to the frozen EnCodec reconstruction. These results motivate continuous neural codec latents for studying robustness to learned audio reconstruction while leaving the robustness–quality trade-off unresolved.

## Robustness to EnCodec Resynthesis

| Setting  | Latent FMA | Latent T/F | Latent (WFA) FMA | Latent (WFA) T/F | AudioSeal FMA | AudioSeal T/F | WavMark T/F |
| -------- | ---------: | ---------: | ---------------: | ---------------: | ------------: | ------------: | ----------: |
| 1 pass   |   **84.0** | 99.9 / 2.2 |             63.1 |       99.9 / 0.4 |          65.0 |    100.0 / 0.5 |       0 / 0 |
| 2 passes |   **60.6** | 98.5 / 2.3 |             24.4 |       97.4 / 0.9 |          20.4 |     88.4 / 0.1 |       0 / 0 |
| 3 passes |   **40.4** | 94.9 / 2.7 |             11.0 |       92.0 / 1.5 |           4.0 |     39.3 / 0.1 |       0 / 0 |
| 4 passes |   **24.6** | 89.3 / 2.8 |              4.4 |       87.0 / 2.7 |           0.6 |       11.2 / 0 |       0 / 0 |
| 12 kbps  |   **75.8** | 99.4 / 1.2 |             47.0 |       99.1 / 0.4 |          19.8 |     97.9 / 0.5 |       0 / 0 |
| 6 kbps   |   **37.0** | 92.5 / 1.5 |             13.1 |       90.5 / 0.3 |           0.1 |     60.5 / 3.0 |       0 / 0 |
| 3 kbps   |    **4.1** | 54.6 / 1.3 |              1.1 |       51.2 / 0.4 |           0.0 |     41.5 / 5.3 |       0 / 0 |
| 1.5 kbps |        0.0 |  7.3 / 1.4 |          **0.1** |        5.6 / 0.3 |           0.0 |     26.9 / 7.6 |       0 / 0 |



Results are reported in %. **FMA** denotes full-message accuracy and **T/F** denotes TPR/FPR. The first four rows use repeated 24 kbps EnCodec resynthesis; the remaining rows use single-pass lower-bitrate resynthesis.


## Setup
```bash
git clone https://github.com/Munich-Music-Labs/latent-audio-watermarking.git
cd latent-audio-watermarking

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
````

Two external dependencies are required for reproducing all evaluations:

* [FFmpeg](https://ffmpeg.org/download.html) is used for AAC codec evaluation and must be installed separately. See the official FFmpeg download page for installation instructions.
* [Google ViSQOL repository](https://github.com/google/visqol) is used to compute the ViSQOL perceptual-quality metric. It is not included in `requirements.txt` and must be installed separately from the official ViSQOL repository. 

### Data

The experiments use the [LibriSpeech](https://www.openslr.org/12/) `train-clean-100` and `test-clean` subsets, available from the official LibriSpeech/OpenSLR distribution (SLR12).

After downloading and extracting both subsets, prepare the data with:

```bash
python scripts/prepare_librispeech.py \
    --train-root data/raw/train-clean-100/LibriSpeech/train-clean-100 \
    --test-root data/raw/test-clean/LibriSpeech/test-clean \
    --output-root data/packed
```

The script creates the training, validation, and test data used by this repository.


### Training

To train the codec-aware latent watermarking model described in the paper, run:

```bash
python train.py configs/train/latent/latent.yaml
````

Pretrained checkpoints for the models reported in the paper are included under:

```text
weights/latent/
weights/latent_wfa/
```

`latent` is the main codec-aware model, trained with both waveform distortions and EnCodec resynthesis, while `latent_wfa` is the waveform-only augmentation (WFA) variant used in the ablation study. The included checkpoints can be used directly for evaluation without retraining the watermarking models.

To train the WFA variant instead, use the corresponding configuration under `configs/train/latent_wfa/`.

### Detector

After training the watermarking model, train the corresponding detector with:

```bash
python train_detector.py configs/train/latent/detector.yaml
```

The detector operates on the frozen watermark extractor representation and is trained separately from the embedder/extractor optimization. This matches the detection procedure used to report TPR and FPR in the paper.

For the WFA model, use the corresponding detector configuration under `configs/train/latent_wfa/`.

Pretrained detector checkpoints used for the reported experiments are included alongside the watermarking checkpoints in the respective `weights/` directories.

### Evaluation

The main experiments from the paper can be reproduced with the evaluation scripts below:

```bash
# Neural-codec and waveform robustness: Latent
python scripts/eval/evaluate_robustness.py configs/eval/robustness.yaml

# Neural-codec and waveform robustness: Latent (WFA)
python scripts/eval/evaluate_robustness.py configs/eval/robustness_wfa.yaml

# SI-SNR, PESQ, and STOI
python scripts/eval/evaluate_audio_quality.py configs/eval/audio_quality.yaml

# ViSQOL perceptual quality
python scripts/eval/evaluate_visqol.py configs/eval/visqol.yaml

# Latent perturbation preservation analysis
python scripts/eval/evaluate_latent_analysis.py configs/eval/latent_analysis.yaml
```

### Citation

If you use this work or codebase, please cite our paper:

```bibtex
@article{brulec2026latent,
  title   = {Latent Audio Watermarking for Robustness to Neural Codec Resynthesis},
  author  = {Brulec, Lovro and Karawade, Sahil and Kinzinger, Leonard},
  journal = {TODO},
  year    = {2026},
  doi     = {TODO},
  url     = {TODO}
}