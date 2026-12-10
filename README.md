<h1 align="center">dog_detection</h1>

<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/dog_detection"><img src="https://img.shields.io/pub/v/dog_detection?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/dog_detection/score"><img src="https://img.shields.io/pub/points/dog_detection?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/dog_detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

![Demo](assets/screenshots/demo.png)

On-device dog detection using TFLite models. Detects dogs in images with breed identification, body pose estimation, face localization, and 46-point facial landmarks, all running locally with no remote API.

> **Non-commercial use only.** The dog face models of this package are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), as the DogFLW dataset authors asked, and the body detection and pose models it uses from [animal_detection](https://pub.dev/packages/animal_detection) are the SuperAnimal models, licensed for academic, non-commercial use only. The Dart code is Apache-2.0, but every detection mode runs at least one of these models, so this package cannot be used in a commercial product. For commercial use of the dog face models, contact the DogFLW authors at the Tech4Animals Lab, University of Haifa. See [Model sources and licences](#model-sources-and-licences).

## Features

- Dog body detection with bounding box (SSD-based)
- Breed identification with confidence score
- Body pose estimation via SuperAnimal keypoints
- Face localization and 46-point facial landmark extraction (DogFLW)
- Truly cross-platform: compatible with Android, iOS, macOS, Windows, and Linux
- Detection always runs in a background isolate that `DogDetector` owns, so the UI never blocks
- Configurable performance with XNNPACK, GPU, and CoreML acceleration

## Quick Start

Bundle the models your code uses (once, and again when that changes), from
your app's root folder:

```bash
dart run dog_detection:download_models
```

```dart
import 'package:dog_detection/dog_detection.dart';

final detector = DogDetector(mode: DogDetectionMode.full);
await detector.initialize(); // = models: DogModels.bundled()

final dogs = await detector.detect(imageBytes);
for (final dog in dogs) {
  print('${dog.species} at ${dog.boundingBox}');
  // breed is null when the classifier landed on a near-miss class
  if (dog.breed != null) print('Breed: ${dog.breed}');
  print('Pose keypoints: ${dog.pose?.landmarks.length}');
  print('Face landmarks: ${dog.face?.landmarks.length}');
}

await detector.dispose();
```

## Getting the models

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in. One class, `DogModels`, and
one command, `dart run dog_detection:download_models`, cover every file,
including the animal_detection files the body modes run.

| File | Size | Needed for | Weights licence |
|------|------|------------|-----------------|
| `dog_face_localizer.tflite` | 17.3 MB | face box (`full`, `faceOnly`) | CC BY-NC 4.0 (non-commercial) |
| `dog_face_landmarks_full.tflite` | 11.5 MB | 46 face landmarks (`full`, `faceOnly`) | CC BY-NC 4.0 (non-commercial) |
| `superanimal_ssdlite_float16.tflite` | 4.5 MB | body detector (`full`, `poseOnly`) | academic non-commercial (SuperAnimal) |
| `species_classifier_float16.tflite` | 6.3 MB | species and breed (`full`, `poseOnly`) | BSD-3-Clause via torchvision (ImageNet caveat) |
| `superanimal_rtmpose_s_float16.tflite` | 12.2 MB | body pose, `AnimalPoseModel.rtmpose` (the default) | academic non-commercial (SuperAnimal) |
| `superanimal_hrnet_w32_float16.tflite` | 57.3 MB | body pose, `AnimalPoseModel.hrnet` | academic non-commercial (SuperAnimal) |

`initialize()` loads only what the detector's configuration needs: the two
face models in `full` and `faceOnly` modes, plus the body detector, the
classifier and the one pose model you pick in `full` and `poseOnly` modes.
`DogDetector.modelFilesFor(mode: ..., poseModel: ...)` returns that list, and
`dart run dog_detection:download_models --list` prints the table with SHA-256
sums. See [Model sources and licences](#model-sources-and-licences) before
shipping any of them. The species mapping (`species_mapping.json`) is small
data and stays inside the package.

The dog face models come from this package's
[`models-v1` release](https://github.com/hugocornellier/dog_detection/releases/tag/models-v1),
with [Hugging Face](https://huggingface.co/hugocornellier/dog_detection-models)
as a backup host; the animal_detection files come from
[animal_detection's `models-v1` release](https://github.com/hugocornellier/animal_detection/releases/tag/models-v1)
(the classifier also from its Hugging Face mirror). Every file is checked
against its SHA-256, whichever host served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run dog_detection:download_models
```

The command scans your `lib/` for the dog_detection API you use
(`DogDetector`, `DogDetectionMode.faceOnly`, `AnimalPoseModel.hrnet`, ...),
prints what it found and why, downloads only those files and adds their
folders to your `pubspec.yaml` assets (`--no-pubspec` to skip): the dog face
models go to `assets/dog_detection/models/`, the animal_detection files to
`assets/animal_detection/models/` (see
[Using several detection packages together](#using-several-detection-packages-together)). When a choice is not a constant (for example
`mode: userChoice`), it bundles every model that choice could need. Then:

```dart
final detector = DogDetector();
await detector.initialize(); // = models: DogModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
# faceOnly mode needs only the two face models:
dart run dog_detection:download_models --models dog_face_localizer.tflite,dog_face_landmarks_full.tflite
# or every file:
dart run dog_detection:download_models --all
```

The runtime code is the same as A, and each file goes to the same folder as in
A. `--out <dir>` puts every file in that one folder instead; load them with
`DogModels.bundled(directory: '<dir>')`, which then reads every file from that
folder only. Asking for a model that was not bundled throws a
`DogModelException` with reason `notBundled`, whose message gives the exact
command and `pubspec.yaml` line that add it, with the file's own folder.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's support folder:

```dart
final models = DogModels.download();
final files = DogDetector.modelFilesFor(mode: DogDetectionMode.full);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = DogDetector(mode: DogDetectionMode.full);
await detector.initialize(models: models);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Each host gets 3 attempts (backoff 1 s, 2 s, 4 s) for network errors,
timeouts, HTTP 408, 429 and 5xx and wrong bytes; a 403 or 404 moves to the
next host at once. `hosts:` replaces the default hosts; spread
`DogModels.defaultHosts` to keep them as fallbacks:

```dart
DogModels.download(
  hosts: ['https://models.example.com/dog', ...DogModels.defaultHosts],
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
);
```

A host is a base URL; the file name is appended to it. Your own host can serve
any subset of the files: the SHA-256 check makes every host safe. A default
host stands for its kind (GitHub, Hugging Face), so the animal_detection files
still come from animal_detection's own release and mirror.

**D. Some bundled, some downloaded, the rest excluded**

Bundle the face models (the `--models` line of B), download the body models
only if the user turns on body detection, and never fetch HRNet:

```dart
final models = DogModels.bundledThenDownload(
  allowedModels: {
    'superanimal_ssdlite_float16.tflite',
    'species_classifier_float16.tflite',
    'superanimal_rtmpose_s_float16.tflite',
  },
);
final detector = DogDetector(mode: DogDetectionMode.full);
await detector.initialize(models: models);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = DogModels.custom((file) => myStorage.read(file));
await detector.initialize(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...).

### Using several detection packages together

dog_detection runs four files of
[animal_detection](https://pub.dev/packages/animal_detection), and
cat_detection runs the same four. They are kept once, in animal_detection's own
folder, so an app that uses dog_detection with cat_detection or
animal_detection bundles and downloads them only once:

| Files | Bundled in | Downloaded to |
|-------|------------|---------------|
| `dog_face_*.tflite` | `assets/dog_detection/models/` | the `dog_detection` cache |
| `superanimal_*.tflite`, `species_classifier_float16.tflite` | `assets/animal_detection/models/` | the `animal_detection` cache |

- `dart run dog_detection:download_models`, `dart run cat_detection:download_models`
  and `dart run animal_detection:download_models` all write the animal files
  to `assets/animal_detection/models/`. A file that is already there with the
  right SHA-256 is skipped, whichever command put it there, and the unused-file
  note never names another package's folder.
- `DogModels.bundled()` reads an animal file from
  `assets/animal_detection/models/` first, then from
  `assets/dog_detection/models/`, so an app that keeps every file in
  dog_detection's folder still works. `DogModels.bundled(directory: ...)` reads
  every file from that one folder.
- Runtime downloads (C and D) are cached per owner package: an animal file
  downloaded by `DogModels.download()` is the one `CatModels.download()` and
  `AnimalModels.download()` find, and `remove` or `clearCache` on one is seen
  by the others.

### Network notes for runtime downloads (C and D)

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** the detector uses OpenCV through FFI and does not run on the web.
  The model loading API does; there, hosts must send CORS headers, which the
  web default hosts (`raw.githubusercontent.com` and Hugging Face) do.

Without network access the download fails with a `DogModelException` whose
first line sums up every attempt (for example `GitHub 3x offline; Hugging Face
3x offline`) and then says what to fix. Bundle the models (A or B) for apps
that must work offline.

### Errors

Every model loading failure is a `DogModelException` with the file, a
`reason` (`notBundled`, `notAllowed`, `offline`, `timeout`, `notFound`,
`httpError`, `checksumMismatch`, `cacheWriteFailed`), the attempts made, and
a message that says what to do:

```dart
try {
  await detector.initialize(models: DogModels.download());
} on DogModelException catch (e) {
  print('${e.file}: ${e.reason}');
}
```

## Dog Face Landmarks (46-Point)

The `landmarks` property returns a list of 46 `DogLandmark` objects representing key points on the detected dog face.

### Landmark Groups

| Group | Count | Points |
|-------|-------|--------|
| Left ear | 7 | Ear outline and tip |
| Right ear | 7 | Ear outline and tip |
| Left eye | 4 | Eye corners and center |
| Right eye | 4 | Eye corners and center |
| Nose bridge | 2 | Bridge top and bottom |
| Nose ring | 8 | Nostril outline |
| Mouth/chin | 14 | Lips, jaw, and chin |

### Accessing Landmarks

```dart
final DogFace face = faces.first;

// Iterate through all landmarks
for (final landmark in face.landmarks) {
  print('${landmark.type.name}: (${landmark.x}, ${landmark.y})');
}
```

## Species Filtering

Only dogs are returned. In `full` and `poseOnly` modes the species classifier's
label is checked before a result is emitted, and any animal identified as
something else is dropped. A `Dog` that is not a dog would break the guarantee
its own type makes, so an image containing other animals yields only the dogs.

If you want every animal regardless of species, use
[animal_detection](https://pub.dev/packages/animal_detection) directly. It is
already a dependency of this package.

`minSpeciesConfidence` adds an optional second filter on classifier confidence:

```dart
final detector = DogDetector(minSpeciesConfidence: 0.35);
```

It defaults to `0.0`, meaning off, and is worth raising if you see confident
misidentifications. People are the common case, because the underlying
1000-class ImageNet classifier has no person category and must assign every crop
to some animal or object class. Note the value is not comparable with the
sibling package's: it is one class's softmax probability, and probability mass
splits across however many classes a species occupies.

`faceOnly` mode is unaffected. It runs no classifier, so there is no species to
check, and the caller has already asserted the subject.

## Breed Identification

In `full` and `poseOnly` modes, each detected dog may include a predicted breed
label and confidence score from the species classifier.

`breed` is null when no breed is known: in `faceOnly` mode, which runs no
classifier, or when the classifier's top class fell in the near-miss block
(wolf, coyote, dingo or dhole). Those are still returned as dogs, since the likeliest explanation is a
domestic dog placed on a neighbouring class, but the label is withheld rather
than naming an animal the subject probably is not. Always null-check it.

```dart
final dogs = await detector.detect(imageBytes);
for (final dog in dogs) {
  if (dog.breed != null) {
    print('Breed: ${dog.breed}');
    print('Confidence: ${(dog.speciesConfidence! * 100).toStringAsFixed(1)}%');
  }
}
```

## Bounding Boxes

The `boundingBox` property returns a `BoundingBox` object representing the dog face bounding box in absolute pixel coordinates.

```dart
final BoundingBox boundingBox = face.boundingBox;

// Access edges
final double left = boundingBox.left;
final double top = boundingBox.top;
final double right = boundingBox.right;
final double bottom = boundingBox.bottom;

// Calculate dimensions
final double width = boundingBox.right - boundingBox.left;
final double height = boundingBox.bottom - boundingBox.top;

print('Box: ($left, $top) to ($right, $bottom)');
print('Size: $width x $height');
```

## Model Details

| Model | File | Size | Input | Purpose |
|-------|------|------|-------|---------|
| Face localizer | `dog_face_localizer.tflite` | 17.3 MB | 224x224 | Dog face detection and bounding box |
| Landmark model (full) | `dog_face_landmarks_full.tflite` | 11.5 MB | 384x384 | 46-point facial landmark extraction |
| Body detector (animal_detection) | `superanimal_ssdlite_float16.tflite` | 4.5 MB | 320x320 | Dog body box |
| Species classifier (animal_detection) | `species_classifier_float16.tflite` | 6.3 MB | 224x224 | Species and breed |
| Body pose, RTMPose-S (animal_detection) | `superanimal_rtmpose_s_float16.tflite` | 12.2 MB | 256x256 | 24 body keypoints (default) |
| Body pose, HRNet-w32 (animal_detection) | `superanimal_hrnet_w32_float16.tflite` | 57.3 MB | 256x256 | 24 body keypoints (most accurate) |

See [Getting the models](#getting-the-models) for how the files reach your
app.

## Configuration Options

The `DogDetector` constructor accepts several configuration options:

```dart
final detector = DogDetector(
  mode: DogDetectionMode.full,               // Detection mode
  poseModel: AnimalPoseModel.rtmpose,        // Body pose model variant
  landmarkModel: DogLandmarkModel.full,      // Face landmark model variant
  cropMargin: 0.20,                          // Margin around detected body for crop
  detThreshold: 0.5,                         // SSD detection confidence threshold
  interpreterPoolSize: 1,                    // TFLite interpreter pool size
  performanceConfig: const PerformanceConfig(), // Auto acceleration
);
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `mode` | `DogDetectionMode` | `full` | Detection mode |
| `poseModel` | `AnimalPoseModel` | `rtmpose` | Body pose model variant |
| `landmarkModel` | `DogLandmarkModel` | `full` | Face landmark model variant |
| `cropMargin` | `double` | `0.20` | Margin around detected body crop (0.0-1.0) |
| `detThreshold` | `double` | `0.5` | SSD detection confidence threshold |
| `interpreterPoolSize` | `int` | `1` | TFLite interpreter pool size |
| `performanceConfig` | `PerformanceConfig` | `auto` | Interpreter hardware acceleration config |

## Detection Modes

| Mode | Features | Speed |
|------|----------|-------|
| **full** | Body detection + breed ID + body pose + face landmarks | Standard |
| **poseOnly** | Body detection + breed ID + body pose (no face) | Faster |
| **faceOnly** | Face localization + face landmarks on the whole image (no body, no SuperAnimal models) | Fastest |

## Background Isolate Detection

Detection always runs in a background isolate. `DogDetector` spawns and owns that
isolate during `initialize()`, so the whole pipeline (decode, SSD, species, pose,
localizer, landmarks) stays off the main thread and the UI is never blocked.
There is nothing extra to opt into:

```dart
import 'package:dog_detection/dog_detection.dart';

// initialize() loads the models and spawns the worker isolate
final detector = DogDetector(mode: DogDetectionMode.full);
await detector.initialize();

// Runs in the background isolate; the UI thread stays free
final dogs = await detector.detect(imageBytes);

for (final dog in dogs) {
  print('${dog.breed} at ${dog.boundingBox}');
  print('Face landmarks: ${dog.face?.landmarks.length}');
}

// Tears down the isolate and frees the native interpreters
await detector.dispose();
```

Model bytes are transferred into the isolate with `TransferableTypedData`, so the
~52 MB of weights in the default configuration move without being copied.

## Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.1` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0 or newer, add the block
  below to your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `dog_detection` cannot set it for you.

## Performance

### Hardware Acceleration

The package automatically selects the best acceleration strategy for each platform:

| Platform | Default Delegate | Speedup | Notes |
|----------|-----------------|---------|-------|
| **macOS** | XNNPACK | 2-5x | SIMD vectorization (NEON on ARM, AVX on x86) |
| **Linux** | XNNPACK | 2-5x | SIMD vectorization |
| **iOS** | Metal GPU | 2-4x | Hardware GPU acceleration |
| **Android** | XNNPACK | 2-5x | ARM NEON SIMD acceleration |
| **Windows** | XNNPACK | 2-5x | SIMD vectorization (AVX on x86) |

No configuration needed, just call `initialize()` and you get the optimal performance for your platform.

### Advanced Performance Configuration

```dart
// Auto mode (default), optimal for each platform
await detector.initialize();

// Force XNNPACK (all native platforms)
final detector = DogDetector(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);
await detector.initialize();

// Force the GPU delegate (Metal on iOS and macOS; XNNPACK on Android since flutter_litert 4.0.0)
final detector = DogDetector(
  performanceConfig: PerformanceConfig.gpu(),
);
await detector.initialize();

// CPU-only (maximum compatibility)
final detector = DogDetector(
  performanceConfig: PerformanceConfig.disabled,
);
await detector.initialize();
```

### LiteRT Next CompiledModel

CompiledModel is on by default and covers the active body, classification,
pose, face-localizer, and face-landmark stages:

```dart
// Try GPU first, with verified CPU/stage fallback. This is the default.
await detector.initialize(useCompiledModel: true);

// Pin CompiledModel to CPU.
await detector.initialize(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);
```

Every requested compiled graph is compared with a plain-CPU Interpreter before
use. A numerically unsafe GPU graph retries on CompiledModel CPU; if that also
fails, only that stage uses Interpreter. Pass `useCompiledModel: false` to use
the Interpreter for every stage. `Precision.fp32` is used unless explicitly
overridden.

## Live Camera Detection

For real-time detection, pass each `camera` package image directly to the
detector. Packing happens on the caller, while color conversion, rotation,
downscaling, and inference stay in the detector worker isolate.

```dart
final dogs = await detector.detectFromCameraImage(
  cameraImage,
  rotation: rotation,
  maxDim: 640,
);
```

On desktop, the frame's byte order (BGRA or RGBA) is read from
`CameraImage.format.raw`, so the same call works with camera_desktop 1.x and
2.x. Pass `isBgra` only to override it.

For lower-level integrations, use `prepareCameraFrame(...)` followed by
`detectFromCameraFrame(...)`.

## Credits

Models trained on the [DogFLW dataset](https://github.com/martvelge/DogFLW) by
Martvel et al., Tech4Animals Lab, University of Haifa.

DogFLW is licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Obtain the
dataset from
[Kaggle](https://www.kaggle.com/datasets/georgemartvel/dogflw) under its own
terms.

The five `sample_dog_*.png` files in `example/assets/samples/` are DogFLW
images with the dataset's ground-truth landmarks rendered on them. They remain
licensed CC BY-NC 4.0 and are **not** covered by this repository's Apache 2.0
license; see
[`example/assets/samples/README.md`](example/assets/samples/README.md). They
are excluded from the published pub.dev archive.

```bibtex
@article{martvel2025dog,
  title={Dog facial landmarks detection and its applications for facial analysis},
  author={Martvel, George and Zamansky, Anna and Pedretti, Giulia and Canori,
          Chiara and Shimshoni, Ilan and Bremhorst, Annika},
  journal={Scientific Reports},
  volume={15},
  number={1},
  pages={21886},
  year={2025},
  publisher={Nature Publishing Group UK London}
}
```

The body detector and pose models (`full` and `poseOnly` modes) are the
SuperAnimal-Quadruped models of the Mathis Laboratory, used through
[animal_detection](https://pub.dev/packages/animal_detection). Their licence
asks you to cite:

```bibtex
@article{ye2024superanimal,
  title={SuperAnimal pretrained pose estimation models for behavioral analysis},
  author={Ye, Shaokai and Filippova, Anastasiia and Lauer, Jessy and Schneider, Steffen and Vidal, Maxime and Qiu, Tian and Mathis, Alexander and Mathis, Mackenzie Weygandt},
  journal={Nature Communications},
  volume={15},
  pages={5165},
  year={2024},
  doi={10.1038/s41467-024-48792-2}
}
```

The species classifier is a conversion of torchvision's
`MobileNet_V3_Small_Weights.IMAGENET1K_V1` (BSD-3-Clause, Copyright (c)
Soumith Chintala 2016), trained on ImageNet.

## Model sources and licences

The Dart code in this package is Apache-2.0 (see [`LICENSE`](LICENSE)). The model files are separate works with their own licences, listed here file by file.

### This package's own files

| File | What it does | Original source (exact version) | Maker | Code licence | Weights licence | Training data and its terms | Commercial use | Our modifications | SHA-256 (first 16) |
|---|---|---|---|---|---|---|---|---|---|
| `dog_face_localizer.tflite` | Finds the dog face box (`full` and `faceOnly` modes) | Own model. Same bytes as `dog_face_localizer.tflite` in https://huggingface.co/hugocornellier/dog-face-landmarks (revision `ffe69649`); training code https://github.com/hugocornellier/dog-face-landmarks-training (commit `82097b5f`, Apache-2.0) | Hugo Cornellier | Apache-2.0 (training code) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); licensor Hugo Cornellier, at the DogFLW authors' request | [DogFLW](https://github.com/martvelge/DogFLW), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (3855 training and 480 validation images per the model's metadata). EfficientNetB0 backbone initialised from ImageNet-pretrained Keras weights (`pretrained_backbone: true` in the metadata) | **No** (non-commercial only) | n/a (own work, published unchanged) | `bf13f179335cec60` |
| `dog_face_landmarks_full.tflite` | 46 face landmarks (`full` and `faceOnly` modes) | Own model. Same bytes as `dog_face_landmarks_full.tflite` in https://huggingface.co/hugocornellier/dog-face-landmarks (revision `ffe69649`); training code as above | Hugo Cornellier | Apache-2.0 (training code) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); licensor Hugo Cornellier, at the DogFLW authors' request | [DogFLW](https://github.com/martvelge/DogFLW), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). MobileNetV3-Large backbone initialised from ImageNet-pretrained Keras weights (`no_pretrained: false` in the metadata) | **No** (non-commercial only) | n/a (own work, published unchanged) | `4036cd3d332f75be` |
| `species_mapping.json` | Maps classifier outputs to dog breed labels | This package | Hugo Cornellier | Apache-2.0 | n/a (data file) | n/a | Yes (Apache-2.0 conditions) | n/a | `513b5b45ee356a29` |

### Files used from animal_detection

`full` and `poseOnly` modes also run these animal_detection files; `faceOnly` mode does not. `dart run dog_detection:download_models` fetches them from [animal_detection's `models-v1` release](https://github.com/hugocornellier/animal_detection/releases/tag/models-v1). Full details are in animal_detection's own "Model sources and licences" section and `NOTICE`.

| File | What it does | Original source | Weights licence | Commercial use | SHA-256 (first 16) |
|---|---|---|---|---|---|
| `superanimal_ssdlite_float16.tflite` | Body detector (`full`, `poseOnly`) | float16 TFLite conversion of the SuperAnimal-Quadruped SSDLite checkpoint, [mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) | SuperAnimal "Modified MIT": academic, non-commercial use only, non-transferable | **No** | `f2461d8b2abce44d` |
| `superanimal_rtmpose_s_float16.tflite` | Body pose, `AnimalPoseModel.rtmpose` (default) | same, RTMPose-s checkpoint | same | **No** | `e677fe25b16ab6d1` |
| `superanimal_hrnet_w32_float16.tflite` | Body pose, `AnimalPoseModel.hrnet` | same, HRNet-w32 checkpoint | same | **No** | `e8ed9197e97a5969` |
| `species_classifier_float16.tflite` | Species and breed classifier (`full`, `poseOnly`) | Conversion of torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1` | BSD-3-Clause (torchvision); trained on ImageNet, whose terms may apply | Yes under BSD-3-Clause; check the ImageNet terms | `89be997693189429` |

Only one pose file is loaded, the one for the `AnimalPoseModel` you choose.

### What your app must do

- **Non-commercial use only.** Both the dog face models ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) and the SuperAnimal models (academic, non-commercial) forbid commercial use. Commercial permission is not this package author's to give: for the dog face models contact the DogFLW authors at the Tech4Animals Lab, University of Haifa; for the SuperAnimal models contact Prof. Mackenzie W. Mathis (mackenzie@post.harvard.edu) or the EPFL Technology Transfer Office (tto@epfl.ch).
- **Attribution ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)):** keep the credit to Hugo Cornellier and the DogFLW authors, link the licence, say if you changed the models, and cite the DogFLW paper(s) in [Credits](#credits).
- **SuperAnimal:** keep its copyright and licence notice, cite Ye et al., Nature Communications 15, 5165 (2024), and do not use the models to harm any animal deliberately (a condition of that licence).
- **species classifier (BSD-3-Clause):** reproduce the torchvision copyright notice, conditions and disclaimer.
- Reproducing this package's [`NOTICE`](NOTICE) and animal_detection's `NOTICE` in your app's licences screen covers the notices. Flutter's built-in licence page collects each package's `LICENSE` file but not a file named `NOTICE`, so this package adds its `NOTICE` to that page itself (`LicenseRegistry.addLicense`, under "dog_detection models") when it first loads a model. Add animal_detection's `NOTICE` the same way if your app shows a different licences screen or uses a body mode.

### Where the files are hosted

This package ships no model files on pub.dev (only `species_mapping.json`). The two dog face models are published unchanged as assets of the [`models-v1` GitHub release](https://github.com/hugocornellier/dog_detection/releases/tag/models-v1) and mirrored on Hugging Face at [hugocornellier/dog_detection-models](https://huggingface.co/hugocornellier/dog_detection-models), pinned to commit `91bfaa09342e1d24cd6a671ec454afb26623611c`. The same bytes are also in the weights repository [dog-face-landmarks](https://huggingface.co/hugocornellier/dog-face-landmarks) with the Keras sources and training metadata, and the training code is at [dog-face-landmarks-training](https://github.com/hugocornellier/dog-face-landmarks-training). The animal_detection files come from animal_detection's `models-v1` release. Whichever host a file comes from, the downloader and `dart run dog_detection:download_models` check it against the SHA-256 in the built-in table.

### Only the models you use

An app gets only the models its code uses. `dart run dog_detection:download_models` with no flags (`--auto`) scans your app's `lib/` code and bundles only those files, including the animal_detection files when a body mode is used; `--models a,b` and `--all` choose explicitly. At runtime, `faceOnly` mode loads only the two dog face models; `full` and `poseOnly` add the body detector, the species classifier and the one pose model you chose.

## Example

The [sample code](https://pub.dev/packages/dog_detection/example) includes
matching live-camera, still-image, and video-file demos. All three paint body
pose and 46-point face landmarks; video output uses temporal smoothing and can
be replayed in the app.
