import 'dart:math';
import 'package:dartcv4/dartcv.dart' as cv;
import 'package:flutter/foundation.dart';
import 'package:flutter_litert/flutter_litert.dart' hide nms;
import 'package:yolo_flutter/nms.dart';

class YoloModel {
  final String modelPath;
  final int inWidth;
  final int inHeight;
  final int numClasses;
  Interpreter? _interpreter;

  YoloModel(this.modelPath, this.inWidth, this.inHeight, this.numClasses);

  Future<void> init() async {
    _interpreter = await Interpreter.fromAsset(modelPath);
  }

  List<List<double>> infer(cv.Mat image) {
    assert(_interpreter != null, 'The model must be initialized');

    // Letterbox the image like LibreYOLO does: resize preserving the aspect
    // ratio and pad the right/bottom sides with gray (114).
    final ratio = min(inWidth / image.cols, inHeight / image.rows);
    final resizedWidth = max((image.cols * ratio).toInt(), 1);
    final resizedHeight = max((image.rows * ratio).toInt(), 1);

    final imgResized = cv.resize(image, (resizedWidth, resizedHeight));
    final imgRGB = cv.cvtColor(imgResized, cv.COLOR_BGR2RGB);
    final imgPadded = cv.copyMakeBorder(
      imgRGB,
      0,
      inHeight - resizedHeight,
      0,
      inWidth - resizedWidth,
      cv.BORDER_CONSTANT,
      value: cv.Scalar(114, 114, 114),
    );

    // Normalize to 0-1 and convert to Float32
    final imgFloat = imgPadded.convertTo(
      cv.MatType.CV_32FC3,
      alpha: 1.0 / 255.0,
    );

    // Get data
    final dataBytes = imgFloat.data;
    final Float32List floatData = Float32List.view(dataBytes.buffer);
    final Uint8List imgUint8 = Uint8List.view(floatData.buffer);

    // output shape:
    // 1 : batch size
    // 4 + 80: x1, y1, x2, y2 (in input pixels) and probabilities for each class
    // 8400: num predictions
    final output = [
      List<List<double>>.filled(4 + numClasses, List<double>.filled(8400, 0)),
    ];
    int predictionTimeStart = DateTime.now().millisecondsSinceEpoch;
    _interpreter!.run(imgUint8, output);
    debugPrint(
      'Prediction time: ${DateTime.now().millisecondsSinceEpoch - predictionTimeStart} ms',
    );

    // Dispose
    imgResized.dispose();
    imgRGB.dispose();
    imgPadded.dispose();
    imgFloat.dispose();

    return output[0];
  }

  (List<int>, List<List<double>>, List<double>) postprocess(
    List<List<double>> unfilteredBboxes,
    int imageWidth,
    int imageHeight, {
    double confidenceThreshold = 0.7,
    double iouThreshold = 0.1,
    bool agnostic = false,
  }) {
    if (unfilteredBboxes.length <= 4 || unfilteredBboxes[0].isEmpty) {
      return (<int>[], <List<double>>[], <double>[]);
    }

    // LibreYOLO outputs boxes as xyxy in model input pixels, which is also the
    // format accepted by nms.
    List<int> classes;
    List<List<double>> bboxes;
    List<double> scores;
    int nmsTimeStart = DateTime.now().millisecondsSinceEpoch;
    (classes, bboxes, scores) = nms(
      unfilteredBboxes,
      confidenceThreshold: confidenceThreshold,
      iouThreshold: iouThreshold,
      agnostic: agnostic,
    );
    debugPrint(
      'NMS time: ${DateTime.now().millisecondsSinceEpoch - nmsTimeStart} ms',
    );

    // Undo the letterbox transform (top-left padding, so no offset), clamp
    // boxes to the original image bounds, and convert to centered xywh as
    // expected by the Bbox widget.
    final ratio = min(inWidth / imageWidth, inHeight / imageHeight);
    final maxWidth = imageWidth.toDouble();
    final maxHeight = imageHeight.toDouble();
    for (var bbox in bboxes) {
      final double x1 = max(0.0, min(bbox[0] / ratio, maxWidth));
      final double y1 = max(0.0, min(bbox[1] / ratio, maxHeight));
      final double x2 = max(0.0, min(bbox[2] / ratio, maxWidth));
      final double y2 = max(0.0, min(bbox[3] / ratio, maxHeight));
      bbox[0] = (x1 + x2) / 2;
      bbox[1] = (y1 + y2) / 2;
      bbox[2] = x2 - x1;
      bbox[3] = y2 - y1;
    }
    return (classes, bboxes, scores);
  }

  (List<int>, List<List<double>>, List<double>) inferAndPostprocess(
    cv.Mat image, {
    double confidenceThreshold = 0.7,
    double iouThreshold = 0.1,
    bool agnostic = false,
  }) => postprocess(
    infer(image),
    image.cols,
    image.rows,
    confidenceThreshold: confidenceThreshold,
    iouThreshold: iouThreshold,
    agnostic: agnostic,
  );
}
