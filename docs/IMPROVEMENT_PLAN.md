# BirdCLEF 2026 improvement ladder

1. **Baseline**: 5-second center crop, log-mel, EfficientNet-B0, BCE, single-label primary species.
2. **Training cleanup**: remove obviously broken files, trim silence, optionally filter speech.
3. **Validation**: grouped folds by source/location if metadata supports it.
4. **Augmentation**: mixup, frequency masking, background noise, gain, pitch/time stretch.
5. **Pseudo-labeling**: infer on train soundscapes, keep high-confidence soft labels.
6. **Model diversity**: EfficientNetV2, ConvNeXt, AST or PaSST style backbones.
7. **Event framing**: switch from plain clip classification to SED heads for temporal localization.
8. **Ensembling**: average calibrated predictions from diverse backbones and spectrogram settings.
9. **Desktop-heavy path**: train larger models offline, upload only compact checkpoints to Kaggle for 8-hour inference.
