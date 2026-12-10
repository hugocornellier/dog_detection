// Model loading in a real browser: the web side of
// example/integration_test/model_loading_integration_test.dart (the example
// app is FFI-only, so detection itself cannot run here). Every mode, every
// error reason an app can meet, host fallback, and CORS on the default web
// hosts (raw.githubusercontent.com and Hugging Face).
//
// First bundle two files (mode B, `--models`):
//   dart run dog_detection:download_models --models dog_face_localizer.tflite,superanimal_ssdlite_float16.tflite
// (the second is an animal_detection file, so it goes to
// assets/animal_detection/models/, the folder animal_detection itself uses),
// then run it with chromedriver on port 4444:
//   flutter drive --profile --driver=test_driver/integration_test.dart \
//     --target=integration_test/model_loading_web_test.dart \
//     -d web-server --browser-name=chrome

// The harness tests the package's model-loading library on its own; the
// public dog_detection.dart library needs FFI.
// ignore_for_file: implementation_imports

import 'package:animal_detection/src/model_loading/animal_detection_model_loading.dart'
    as animal
    show AnimalModels;
import 'package:dog_detection/src/model_loading/dog_detection_model_loading.dart';
import 'package:flutter/services.dart';
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';

/// A file the harness bundles (dog_detection's own, on GitHub and
/// Hugging Face).
const String bundledFile = 'dog_face_localizer.tflite';

/// The other file it bundles: an animal_detection file, in
/// animal_detection's own folder.
const String bundledAnimalFile = 'superanimal_ssdlite_float16.tflite';

/// A file it downloads: an animal_detection file DogModels routes to
/// animal_detection's hosts (on GitHub and Hugging Face).
const String downloadFile = 'species_classifier_float16.tflite';

/// A file it never allows.
const String excludedFile = 'dog_face_landmarks_full.tflite';

/// An animal_detection file on GitHub only (no Hugging Face copy).
const String githubOnlyFile = 'superanimal_ssdlite_float16.tflite';

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 (with CORS) for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/dog_detection/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of the package.
final String huggingFaceHost = DogModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

const Duration _noHang = Duration(minutes: 3);

/// The asset folder of this package's own files.
const String dogFolder = 'assets/dog_detection/models';

/// The asset folder of the animal_detection files: animal_detection's own.
const String animalFolder = 'assets/animal_detection/models';

void expectVerified(String name, Uint8List bytes) {
  final entry = DogModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Future<void> clearDownloads() => DogModels.download().clearCache();

  test('runs in a browser', () {
    expect(kIsWeb, isTrue);
    // GitHub release downloads send no CORS headers, so the web hosts are
    // raw.githubusercontent.com and Hugging Face.
    expect(
      DogModels.defaultHosts.where((h) => h.contains('/releases/download/')),
      isEmpty,
    );
  });

  group('B: two files bundled with download_models --models', () {
    test('the bundled files load and are verified', () async {
      final models = DogModels.bundled();
      expect(
        await models.missing([bundledFile, bundledAnimalFile, downloadFile]),
        [downloadFile],
      );
      expectVerified(bundledFile, await models.load(bundledFile));
      expectVerified(bundledAnimalFile, await models.load(bundledAnimalFile));
    });

    test('the animal file is bundled once, in its owner\'s folder', () async {
      final assets = (await AssetManifest.loadFromAssetBundle(
        rootBundle,
      )).listAssets();
      expect(assets.where((a) => a.endsWith('.tflite')).toSet(), {
        '$dogFolder/$bundledFile',
        '$animalFolder/$bundledAnimalFile',
      });
      expect(
        DogModels.files.firstWhere((f) => f.name == bundledAnimalFile).package,
        'animal_detection',
      );
      // animal_detection's own provider reads the same copy.
      expectVerified(
        bundledAnimalFile,
        await animal.AnimalModels.bundled().load(bundledAnimalFile),
      );
      // An explicit directory is the only folder.
      final explicit = DogModels.bundled(directory: animalFolder);
      expectVerified(bundledAnimalFile, await explicit.load(bundledAnimalFile));
      expect(await explicit.isAvailable(bundledFile), isFalse);
    });

    test('an animal file in the dog folder is the fallback', () async {
      final bundle = _OldLayoutBundle();
      final models = DogModels.bundled(bundle: bundle);
      expectVerified(bundledAnimalFile, await models.load(bundledAnimalFile));
      expect(bundle.served, ['$dogFolder/$bundledAnimalFile']);
    });

    test('an unbundled file fails with notBundled and the fix', () async {
      final error = await _failure(DogModels.bundled().load(downloadFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, downloadFile);
      expect(
        error.message,
        contains(
          'dart run dog_detection:download_models --models $downloadFile',
        ),
      );
      // An animal_detection file: its owner's folder first.
      expect(error.message, contains('- $animalFolder/\n'));
      expect(error.message, contains('shared with that package'));
      expect(error.attempts.map((a) => a.detail), [
        '$animalFolder/$downloadFile is not in the app bundle.',
        '$dogFolder/$downloadFile is not in the app bundle.',
      ]);
      final own = await _failure(DogModels.bundled().load(excludedFile));
      expect(own.message, contains('- $dogFolder/\n'));
      expect(own.message, isNot(contains(animalFolder)));
    });

    test('a missing asset folder fails with notBundled', () async {
      final models = DogModels.bundled(
        directory: 'assets/dog_detection/not_bundled',
      );
      expect(await models.isAvailable(bundledFile), isFalse);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.message, contains('--out assets/dog_detection/not_bundled'));
    });
  });

  group('C: downloaded at runtime from the default web hosts', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(httpClient: client);
      final names = [bundledFile, downloadFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
        );
      }
      // The first default web host: raw.githubusercontent.com, with CORS.
      expect(client.urls.map((u) => u.host).toSet(), {
        'raw.githubusercontent.com',
      });
      expect(await models.missing(names), isEmpty);

      // Served from the browser cache: a client that throws is never used.
      final offline = DogModels.download(httpClient: _ThrowingClient());
      expectVerified(bundledFile, await offline.load(bundledFile));
      expectVerified(downloadFile, await offline.load(downloadFile));

      await models.remove(bundledFile);
      expect(await models.isAvailable(bundledFile), isFalse);
      expect(await models.isAvailable(downloadFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(downloadFile), isFalse);
    });

    test('the browser cache is shared with animal_detection', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(httpClient: client);
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.requests, 1);
      final owner = animal.AnimalModels.download(httpClient: _ThrowingClient());
      expect(await owner.isAvailable(downloadFile), isTrue);
      expectVerified(downloadFile, await owner.load(downloadFile));
      await owner.remove(downloadFile);
      expect(await models.isAvailable(downloadFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(httpClient: client);
      final results = await Future.wait([
        models.load(bundledFile),
        models.load(bundledFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(bundledFile, bytes);
      }
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.bundledThenDownload(
        allowedModels: {downloadFile},
        httpClient: client,
      );
      expectVerified(bundledFile, await models.load(bundledFile));
      expect(client.requests, 0, reason: 'bundled: no download');
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.requests, 1, reason: 'downloaded');
      final error = await _failure(models.load(excludedFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, excludedFile);
      expect(client.requests, 1, reason: 'excluded: no network');
    });
  });

  test('custom loader: the bytes the app supplies', () async {
    final bundled = DogModels.bundled();
    final requested = <String>[];
    final models = DogModels.custom((name) {
      requested.add(name);
      return bundled.load(name);
    });
    expectVerified(bundledFile, await models.load(bundledFile));
    expect(requested, [bundledFile]);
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
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.attempts, hasLength(2));
      expect(error.message, contains('models.example.com'));
    });

    test('Hugging Face alone serves its file (CORS)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.single.host, 'huggingface.co');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.map((u) => u.host), ['127.0.0.1', 'huggingface.co']);
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.map((u) => u.host), [
        'raw.githubusercontent.com',
        'huggingface.co',
      ]);
    });

    test('a file no configured host carries fails with notFound', () async {
      final models = DogModels.download(hosts: [huggingFaceHost]);
      final error = await _failure(models.load(githubOnlyFile));
      expect(error.reason, ModelErrorReason.notFound);
    });

    test('Hugging Face alone serves an own file (CORS)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = DogModels.download(
        hosts: [huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        bundledFile,
        await models.load(bundledFile).timeout(_noHang),
      );
      expect(client.urls.single.host, 'huggingface.co');
      expect(
        client.urls.single.path,
        startsWith('/hugocornellier/dog_detection-models/'),
      );
    });

    test('an unreachable host alone fails with offline and the fix', () async {
      final models = DogModels.download(
        hosts: const [unreachableHost],
        attemptsPerHost: 1,
      );
      final error = await _failure(models.load(downloadFile));
      expect(error.reason, ModelErrorReason.offline);
      expect(error.message, contains('CORS'));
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

/// A real HTTP client that records the URLs it requests.
/// The app's real asset bundle with the model files in
/// assets/dog_detection/models/ (the layout before the animal files moved
/// to their owner's folder) and nothing in assets/animal_detection/models/.
class _OldLayoutBundle extends CachingAssetBundle {
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    if (key.startsWith('$dogFolder/')) {
      final name = key.substring(dogFolder.length + 1);
      served.add(key);
      final owner = DogModels.files.firstWhere((f) => f.name == name).package;
      return rootBundle.load(
        '${owner == 'dog_detection' ? dogFolder : animalFolder}/$name',
      );
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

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
