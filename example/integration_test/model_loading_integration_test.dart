// Model loading on a device: every DogModels mode, every error reason an
// app can meet, host fallback (also for the animal_detection files DogModels
// routes to animal_detection's hosts), and detection equivalence across modes.
//
// The example app must first bundle its models with
// `dart run dog_detection:download_models` (no flags: --auto, which scans
// lib/ and finds every file the app uses). It writes the dog files to
// `assets/dog_detection/models/` and the animal_detection files to
// `assets/animal_detection/models/`, the folder animal_detection itself
// uses (so an app with both packages bundles them once), and lists both
// folders under `flutter: assets:`. CI does both.
//
//   flutter test integration_test/model_loading_integration_test.dart -d macos
//
// The web side of the same checks (the example app is FFI-only) lives in
// test_harness/model_loading_web.

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';
import 'package:dog_detection/dog_detection.dart';
import 'package:animal_detection/animal_detection.dart'
    as animal
    show AnimalModels;

/// A model file the standard detection loads. On GitHub and Hugging Face.
const String testFile = 'dog_face_localizer.tflite';

/// A second model file the standard detection loads, also on Hugging Face.
const String otherFile = 'dog_face_landmarks_full.tflite';

/// An animal_detection file the standard detection loads, on animal's
/// GitHub release and Hugging Face repository.
const String animalFile = 'species_classifier_float16.tflite';

/// An animal_detection file the standard detection loads. GitHub only.
const String animalGithubOnlyFile = 'superanimal_ssdlite_float16.tflite';

/// The pose model the standard detection loads (animal_detection's).
const String poseFile = 'superanimal_rtmpose_s_float16.tflite';

/// A file the standard detection does not load.
const String unusedFile = 'superanimal_hrnet_w32_float16.tflite';

/// The asset folder of this package's own files.
const String dogFolder = 'assets/dog_detection/models';

/// The asset folder of the animal_detection files: animal_detection's own.
const String animalFolder = 'assets/animal_detection/models';

/// The folder download_models puts [name] in, and DogModels.bundled() reads
/// it from first.
String folderOf(String name) =>
    DogModels.files.firstWhere((f) => f.name == name).package == 'dog_detection'
    ? dogFolder
    : animalFolder;

/// The models the standard detection loads; mode B bundles exactly these.
final Set<String> detectionModels = DogDetector.modelFilesFor(
  mode: DogDetectionMode.full,
  poseModel: AnimalPoseModel.rtmpose,
).toSet();

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/dog_detection/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of this package.
final String huggingFaceHost = DogModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

const String _sampleImage = 'assets/samples/sample_dog_1.png';
const Duration _noHang = Duration(minutes: 3);

/// Runs the standard detection (full mode: face localizer, face landmarks,
/// body detector, species classifier and RTMPose on `sample_dog_1.png`, on
/// the CPU Interpreter) with [models] (null: the default,
/// [DogModels.bundled]).
Future<List<Dog>> runDetection(DogModels? models) async {
  final detector = DogDetector(
    mode: DogDetectionMode.full,
    poseModel: AnimalPoseModel.rtmpose,
    performanceConfig: PerformanceConfig.disabled,
    landmarkPerformanceConfig: PerformanceConfig.disabled,
  );
  await detector.initialize(models: models, useCompiledModel: false);
  try {
    final data = await rootBundle.load(_sampleImage);
    return await detector.detect(data.buffer.asUint8List());
  } finally {
    await detector.dispose();
  }
}

/// Fails unless [actual] and [expected] are the same detection result.
///
/// The same model bytes on the same backend give the same result, so the
/// tolerances only absorb float rounding: 0.5 px for boxes and keypoints,
/// 1e-3 for scores.
void expectEquivalent(List<Dog> actual, List<Dog>? expected, String mode) {
  expect(expected, isNotNull, reason: '$mode: no mode A result');
  final e = expected!;
  expect(actual.length, e.length, reason: '$mode: detection count');
  for (var i = 0; i < actual.length; i++) {
    final why = '$mode: dog $i';
    final a = actual[i];
    expect(a.species, e[i].species, reason: '$why species');
    expect(a.breed, e[i].breed, reason: '$why breed');
    expect(a.score, closeTo(e[i].score, 1e-3), reason: '$why score');
    _expectBox(a.boundingBox, e[i].boundingBox, '$why body');
    final ap = a.pose?.landmarks ?? const [];
    final ep = e[i].pose?.landmarks ?? const [];
    expect(ap.length, ep.length, reason: '$why keypoint count');
    for (var k = 0; k < ap.length; k++) {
      expect(ap[k].x, closeTo(ep[k].x, 0.5), reason: '$why keypoint $k x');
      expect(ap[k].y, closeTo(ep[k].y, 0.5), reason: '$why keypoint $k y');
    }
    expect(a.face == null, e[i].face == null, reason: '$why face');
    if (a.face != null) {
      _expectBox(a.face!.boundingBox, e[i].face!.boundingBox, '$why face');
      final af = a.face!.landmarks;
      final ef = e[i].face!.landmarks;
      expect(af.length, ef.length, reason: '$why face landmark count');
      for (var k = 0; k < af.length; k++) {
        expect(af[k].x, closeTo(ef[k].x, 0.5), reason: '$why landmark $k x');
        expect(af[k].y, closeTo(ef[k].y, 0.5), reason: '$why landmark $k y');
      }
    }
  }
}

void _expectBox(BoundingBox a, BoundingBox e, String why) {
  expect(a.left, closeTo(e.left, 0.5), reason: '$why left');
  expect(a.top, closeTo(e.top, 0.5), reason: '$why top');
  expect(a.right, closeTo(e.right, 0.5), reason: '$why right');
  expect(a.bottom, closeTo(e.bottom, 0.5), reason: '$why bottom');
}

/// The expectations dog_detector_integration_test.dart holds for
/// `sample_dog_1.png` in full mode: at least one dog, with the 24 SuperAnimal
/// body keypoints and the 46 face landmarks.
void expectBaseline(List<Dog> dogs) {
  expect(dogs, isNotEmpty, reason: 'sample_dog_1.png: at least one dog');
  final dog = dogs.first;
  expect(dog.score, greaterThanOrEqualTo(0.5));
  final box = dog.boundingBox;
  expect(box.right, greaterThan(box.left));
  expect(box.bottom, greaterThan(box.top));
  expect(dog.pose, isNotNull);
  expect(dog.pose!.landmarks, hasLength(24));
  expect(dog.face, isNotNull);
  expect(dog.face!.landmarks, hasLength(46));
}

/// Fails unless [bytes] are exactly the published [name].
void expectVerified(String name, Uint8List bytes) {
  final entry = DogModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  List<Dog>? bundledResult;

  Future<void> clearDownloads() => DogModels.download().clearCache();

  group('A: models bundled by download_models --auto', () {
    test('every file the app uses is bundled and verified', () async {
      final models = DogModels.bundled();
      final names = DogModels.files.map((f) => f.name).toList();
      // The example uses every mode and both pose models, so --auto bundles
      // all six files, the four animal_detection ones included.
      expect(await models.missing(names), isEmpty);
      for (final name in names) {
        expectVerified(name, await models.load(name).timeout(_noHang));
      }
    });

    test(
      'the animal files are bundled once, in animal_detection\'s folder',
      () async {
        final assets = (await AssetManifest.loadFromAssetBundle(
          rootBundle,
        )).listAssets();
        final animalFiles = DogModels.files
            .where((f) => f.package == 'animal_detection')
            .map((f) => f.name)
            .toList();
        expect(animalFiles, hasLength(4));
        for (final file in DogModels.files) {
          final name = file.name;
          final shared = animalFiles.contains(name);
          expect(file.bundledDirectory, shared ? animalFolder : null);
          expect(assets, contains('${folderOf(name)}/$name'), reason: name);
          expect(
            assets.where((a) => a.endsWith('/$name')),
            hasLength(1),
            reason: '$name is bundled once',
          );
          final data = await rootBundle.load('${folderOf(name)}/$name');
          expectVerified(
            name,
            data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
          );
        }
        // animal_detection's own provider reads the same copies.
        final owner = animal.AnimalModels.bundled();
        for (final name in animalFiles) {
          expectVerified(name, await owner.load(name).timeout(_noHang));
        }
      },
    );

    test('detection works with the bundled models', () async {
      bundledResult = await runDetection(DogModels.bundled()).timeout(_noHang);
      expectBaseline(bundledResult!);
    });

    test('the default (no models argument) is the bundled mode', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });
  });

  group('B: only the chosen models bundled (--models)', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        DogModels.bundled(bundle: bundle),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served.toSet(), detectionModels);
    });

    test('an unbundled model fails with notBundled and the fix', () async {
      final models = DogModels.bundled(bundle: _SubsetBundle(detectionModels));
      expect(await models.missing([unusedFile, testFile]), [unusedFile]);
      final error = await _failure(models.load(unusedFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, unusedFile);
      expect(
        error.message,
        contains('dart run dog_detection:download_models --models '),
      );
      // An animal_detection file: bundled in animal_detection's folder.
      expect(error.message, contains('- $animalFolder/\n'));
      expect(error.message, contains('shared with that package'));
      expect(error.attempts.map((a) => a.detail), [
        '$animalFolder/$unusedFile is not in the app bundle.',
        '$dogFolder/$unusedFile is not in the app bundle.',
      ]);
      final own = await _failure(
        DogModels.bundled(bundle: _SubsetBundle({})).load(testFile),
      );
      expect(own.reason, ModelErrorReason.notBundled);
      expect(own.message, contains('- $dogFolder/\n'));
      expect(own.message, isNot(contains(animalFolder)));
    });

    test('an animal file in the dog folder is the fallback', () async {
      // As an app bundled before the animal files moved to their owner's
      // folder: they are only in assets/dog_detection/models/.
      final bundle = _OldLayoutBundle();
      final models = DogModels.bundled(bundle: bundle);
      expectVerified(
        animalGithubOnlyFile,
        await models.load(animalGithubOnlyFile).timeout(_noHang),
      );
      expect(bundle.served, ['$dogFolder/$animalGithubOnlyFile']);
      final result = await runDetection(models).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'fallback');
    });

    test('an explicit directory is the only folder', () async {
      final models = DogModels.bundled(directory: animalFolder);
      expectVerified(
        animalGithubOnlyFile,
        await models.load(animalGithubOnlyFile).timeout(_noHang),
      );
      expect(await models.isAvailable(testFile), isFalse);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.message, contains('--out $animalFolder'));
    });

    test('the real asset bundle reports a missing folder clearly', () async {
      final models = DogModels.bundled(
        directory: 'assets/dog_detection/not_bundled',
      );
      expect(await models.isAvailable(testFile), isFalse);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.message, contains('--out assets/dog_detection/not_bundled'));
    });
  });

  group('C: models downloaded at runtime', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(httpClient: client);
      final names = [testFile, otherFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
          reason: 'progress never goes back',
        );
      }
      expect(events.map((e) => e.file).toSet(), names.toSet());
      expect(await models.missing(names), isEmpty);
      final requests = client.requests;
      expect(requests, 2);

      // Served from the cache: a client that throws is never used.
      final offline = DogModels.download(httpClient: _ThrowingClient());
      expectVerified(testFile, await offline.load(testFile));
      expectVerified(otherFile, await offline.load(otherFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(client.requests, requests);

      await models.remove(testFile);
      expect(await models.isAvailable(testFile), isFalse);
      expect(await models.isAvailable(otherFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(otherFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(httpClient: client);
      final results = await Future.wait([
        models.load(testFile),
        models.load(testFile),
        models.load(testFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(testFile, bytes);
      }
    });

    test('the download cache is shared with animal_detection', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(httpClient: client);
      expectVerified(
        animalFile,
        await models.load(animalFile).timeout(_noHang),
      );
      expect(client.requests, 1);
      // animal_detection's own provider finds the copy DogModels cached.
      final owner = animal.AnimalModels.download(httpClient: _ThrowingClient());
      expect(await owner.isAvailable(animalFile), isTrue);
      expectVerified(animalFile, await owner.load(animalFile));
      await owner.remove(animalFile);
      expect(await models.isAvailable(animalFile), isFalse);
    });

    test('detection works with downloads into a fresh cache', () async {
      final result = await runDetection(DogModels.download()).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.bundledThenDownload(
        bundle: _SubsetBundle({testFile}),
        allowedModels: {otherFile},
        httpClient: client,
      );

      expectVerified(testFile, await models.load(testFile));
      expect(client.requests, 0, reason: 'bundled: no download');

      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.requests, 1, reason: 'downloaded');

      final error = await _failure(models.load(poseFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, poseFile);
      expect(error.message, contains('excluded'));
      expect(client.requests, 1, reason: 'excluded: no network');

      // The detector needs the excluded pose model, so it fails the same way.
      final detection = await _failure(runDetection(models));
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(client.requests, 1, reason: 'excluded: still no network');
    });
  });

  group('custom loader', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final bundled = DogModels.bundled();
      final models = DogModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final result = await runDetection(models).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), detectionModels);
    });

    test('a failing custom loader surfaces its own error', () async {
      final models = DogModels.custom(
        (name) => Future.error(StateError('custom loader failed for $name')),
      );
      await expectLater(
        runDetection(models).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final wrong = MockClient(
        (request) async => http.Response.bytes(List.filled(1000, 7), 200),
      );
      final models = DogModels.download(
        hosts: const ['https://models.example.com/dog'],
        attemptsPerHost: 2,
        httpClient: wrong,
      );
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.file, testFile);
      expect(error.attempts, hasLength(2));
      expect(
        error.attempts.map((a) => a.reason),
        everyElement(ModelErrorReason.checksumMismatch),
      );
      expect(error.message, contains('models.example.com'));
      expect(await models.isAvailable(testFile), isFalse, reason: 'not cached');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, '127.0.0.1');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      // A 404 is not retried: one request per host.
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, 'raw.githubusercontent.com');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a file no configured host carries fails with notFound', () async {
      // The SuperAnimal files are on GitHub only. The Hugging Face default
      // host stands for animal_detection's Hugging Face repository there.
      final models = DogModels.download(hosts: [huggingFaceHost]);
      final error = await _failure(models.load(animalGithubOnlyFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, animalGithubOnlyFile);
    });

    test(
      'animal_detection files come from animal_detection\'s hosts',
      () async {
        final client = _CountingClient();
        addTearDown(client.close);
        final models = DogModels.download(httpClient: client);
        expectVerified(
          animalFile,
          await models.load(animalFile).timeout(_noHang),
        );
        expect(client.urls, hasLength(1));
        expect(client.urls.single.host, 'github.com');
        expect(
          client.urls.single.path,
          startsWith('/hugocornellier/animal_detection/releases/download/'),
        );
      },
    );

    test('an animal_detection file falls back to its Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(
        animalFile,
        await models.load(animalFile).timeout(_noHang),
      );
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, '127.0.0.1');
      expect(client.urls.last.host, 'huggingface.co');
      expect(
        client.urls.last.path,
        startsWith('/hugocornellier/animal_detection-models/'),
      );
    });
  });
}

/// The [DogModelException] [future] fails with, without hanging.
Future<DogModelException> _failure(Future<Object?> future) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<DogModelException>());
  return error! as DogModelException;
}

/// The app's real asset bundle, limited to [models], each in its default
/// asset folder: other model files behave as if they were not bundled. It
/// has no asset manifest, so the provider checks each file by loading it.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    final name = key.split('/').last;
    if (models.contains(name) && key == '${folderOf(name)}/$name') {
      served.add(name);
      return rootBundle.load(key);
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

/// The app's real asset bundle with every model file in
/// assets/dog_detection/models/ (the layout before the animal files moved
/// to their owner's folder) and nothing in assets/animal_detection/models/.
class _OldLayoutBundle extends CachingAssetBundle {
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    if (key.startsWith('$dogFolder/')) {
      final name = key.substring(dogFolder.length + 1);
      served.add(key);
      return rootBundle.load('${folderOf(name)}/$name');
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

/// A real HTTP client that records the URLs it requests.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  final List<Uri> urls = [];

  int get requests => urls.length;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    urls.add(request.url);
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

/// A client that fails every request, to prove a load used no network.
class _ThrowingClient extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      throw StateError('network used for ${request.url}');
}
