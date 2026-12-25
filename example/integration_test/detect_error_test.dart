// A model error during detect() must reach the caller. It used to come back as
// an empty list, which looks the same as "nothing in this picture".

import 'package:dog_detection/dog_detection.dart';
// ignore: implementation_imports
import 'package:dog_detection/src/isolate/dog_detector_core.dart';
// ignore: implementation_imports
import 'package:dog_detection/src/dog_model_files.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

class _FailingCore extends DogDetectorCore {
  _FailingCore() : super(mode: DogDetectionMode.faceOnly);

  @override
  Future<List<Dog>> detectFromMat(
    cv.Mat image, {
    required int imageWidth,
    required int imageHeight,
  }) async => throw StateError('the model failed');
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('detect() reports a model error, not "no dogs"', (_) async {
    final photo = await rootBundle.load(
      'integration_test/test_images/man_cat_dog.png',
    );
    final core = _FailingCore();
    final models = DogModels.bundled();
    await core.initializeFromBuffers(
      localizerBytes: await models.load(dogFaceLocalizerModelFile),
      landmarkBytes: await models.load(
        dogLandmarkModelFile(DogLandmarkModel.full),
      ),
      useIsolateInterpreter: false,
      useCompiledModel: false,
    );
    addTearDown(core.dispose);

    await expectLater(
      core.detect(photo.buffer.asUint8List()),
      throwsA(
        isA<StateError>().having(
          (e) => e.message,
          'message',
          'the model failed',
        ),
      ),
    );
    // Bytes that are no image still mean "no dogs".
    expect(await core.detect(Uint8List.fromList([0, 1, 2, 3])), isEmpty);
  });
}
