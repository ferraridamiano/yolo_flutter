# yolo_flutter

An example project using the official [`flutter_litert`](https://pub.dev/packages/flutter_litert)
package from Google to run [LibreYOLO](https://www.libreyolo.com/)9t (a fast
object detection model) with LiteRT (formerly TensorFlow Lite). This example
is complete: it embeds the non-max suppression algorithm I wrote in Dart.

<div align="center">
    <img src='images/image_1.jpg' width='200'>
    <img src='images/image_2.jpg' width='200'>
</div>

## Supported platforms
This project currently contains Android and Linux runners, which are the
platforms I have tested. `flutter_litert` bundles the required native LiteRT
libraries automatically, so no manual native library installation is needed.
Support for other platforms depends on adding the corresponding Flutter
runners and the app's native dependencies (such as OpenCV).

## How to compile it
- [Install flutter](https://docs.flutter.dev/get-started/install)
- Install LibreYOLO with TFLite export support: `pip install "libreyolo[tflite]"`
  (TFLite export requires Python 3.12 or 3.13)
- Export the model to TFLite: `libreyolo export --model yolo9-t --format tflite`
- Place `weights/LibreYOLO9t.tflite` in the `assets/models` folder as
  `LibreYOLO9t.tflite`
- Run `flutter pub get` to fetch dependencies, including the bundled LiteRT runtime
- Compile the app with `flutter build apk --release`

## FAQ

### Can I test the app without compiling it?
You can find the latest version of the app for Android and Linux on the Github
[release page](https://github.com/ferraridamiano/yolo_flutter/releases).

### Can I run my custom object detection model?
Yes, place your model in the assets/models folder and change the labels inside
the `lib/labels.dart` file. The model must use the LibreYOLO9t/YOLOv9 output
format: `[1, 4 + num_classes, 8400]` with boxes as `x1, y1, x2, y2` in input
pixels, and input images preprocessed with letterbox padding.

### Does it work with all the versions of YOLO?
I tested it only with LibreYOLO9t. Other models can work if their output format
and preprocessing match the ones expected by `lib/yolo.dart`.

