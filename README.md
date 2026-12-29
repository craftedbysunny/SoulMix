# SoulMix

SoulMix is the reusable Android-compatible port of the original AutoMix engine used for testing in SoulStream, with pinned CUE-DETR cue detection, HTDemucs four-stem separation, rhythm analysis, Rubber Band R3 tempo handling, vocal-aware transition timing, mixing and original quality gates. It is not an independent music player and does not obtain music from the internet.

## Status

- Original engine revision: `VertexSelection/automix-engine@b2d4df969e4d999905145cb17bc48b137b666b8b`.
- Original FP32 models, not quantized. `verification/reference-model-manifest.json` records the existing synthetic numerical parity checks and exact exported artifact sizes and hashes.
- Primary Android target: ARM64, Android API 23+, NDK r28c (28.2.13676358), ONNX Runtime Android 1.27.0. Real phone playback, memory, speed and streaming transitions require on-device testing; no claim of device validation is made.
- The Android native and Java sources currently retain the `com.soulstream.app.automix` package and JNI binding names; consumers must preserve or consistently adapt them. The Kotlin channel and Dart bridge are provided for integration into SoulStream.

## Model storage and exact reconstruction

The two ONNX exports are individually larger than GitHub's ordinary file limit. The `models/` directory stores each model as **two equal-size binary halves**, not as different models. Do not rename the halves to ONNX or load them directly. The join script verifies each part and the combined original SHA-256, and copies both preprocessing tables and the export manifest. No re-encoding or quantization happens when splitting or joining.

```bash
python3 tool/original_automix/model_chunks.py join models model-output
```

The resulting `model-output/` contains `cue-detr-fp32.onnx`, `htdemucs-tensor-fp32.onnx`, `cue-preprocess-tables.bin`, `rhythm-mel-44100.bin` and `manifest.json`.

If the initial model-storage workflow has not yet completed, `models/` is not populated. Check Actions before attempting to reconstruct. Use a pinned SoulMix commit that contains the model manifest and all four halves in production consumers.

## Reproduce the exports from pinned checkpoints

Python 3.11 with the pinned CPU PyTorch build and other dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2+cpu torchaudio==2.2.2+cpu torchvision==0.17.2+cpu
python -m pip install -r tool/original_automix/requirements-export.txt
python tool/original_automix/fetch_models.py --models .work/checkpoints
python tool/original_automix/export_models.py --models .work/checkpoints --out model-output --threads 2 --only cue
python tool/original_automix/export_models.py --models .work/checkpoints --out model-output --threads 2 --only demucs
python tool/original_automix/model_chunks.py split model-output models
python tool/original_automix/model_chunks.py join models .work/joined
```

The checkpoint SHA-256 digests, original HTDemucs stem order, graph tensor dimensions, synthetic inference parity and preprocessing table hashes are checked. Serialized ONNX graph digests are recorded for each verified export; a new serialization can differ in bytes without changing the pinned trained checkpoint. The stored halves always reassemble byte-for-byte to their corresponding manifest.

## Android integration

1. Pin a SoulMix revision. Join the model files and verify the generated manifest.
2. Install Android NDK r28c, Python, Meson, Ninja and CMake. Set `ANDROID_NDK_HOME` to that NDK directory and run `bash tool/original_automix/build_native.sh .work/android`.
3. Add the Java/Kotlin bridge and native library output to your Android source sets. Include ONNX Runtime Android 1.27.0. Keep the JNI namespace consistent with the Java adapter. The native compilation verifies ARM64 and 16 KiB ELF load alignment.
4. For an explicitly opted-in test APK, place the five joined files under the app's `assets/original-automix-models/`. The existing Kotlin channel installs the bundle into app-private storage on its worker, verifies all model hashes and fails safely on incompatible ABI or insufficient resources. The Flutter bridge is `lib/services/original_automix.dart`.
5. Exercise a transition using authorized local audio or synthetic signals and verify both models are active. Do not confuse fallback crossfade or a successful launch with full inference validation.

Bundling full FP32 models substantially increases APK size. A future consumer may opt for an on-demand, integrity-checked download instead; this repository does not enable that in SoulStream automatically.

## Provenance and licensing

The source files retain their existing upstream notices. The original-engine component's LGPL-2.1 text is included under `docs/original_automix/`. CUE-DETR, HTDemucs, Rubber Band, FFmpeg, soxr, ONNX Runtime and other third-party dependencies originate from their respective projects. This README does not grant or assert licensing rights over third-party model weights or dependencies. Review the applicable upstream terms before redistributing or using them beyond the authorized test.
