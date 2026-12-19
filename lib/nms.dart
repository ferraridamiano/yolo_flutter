import 'dart:math';
import 'dart:typed_data';

(List<int>, List<List<double>>, List<double>) nms(
  List<List<double>> rawOutput, {
  double confidenceThreshold = 0.7,
  double iouThreshold = 0.4,
  bool agnostic = false,
}) {
  if (rawOutput.length <= 4 || rawOutput[0].isEmpty) {
    return (<int>[], <List<double>>[], <double>[]);
  }

  final int numPredictions = rawOutput[0].length;
  final int numClasses = rawOutput.length - 4;
  final List<double> rowX = rawOutput[0];
  final List<double> rowY = rawOutput[1];
  final List<double> rowW = rawOutput[2];
  final List<double> rowH = rawOutput[3];

  // Scan one class row at a time (contiguous memory) instead of walking all
  // class rows for each anchor. This produces the same argmax per anchor.
  final Float64List bestScores = Float64List(numPredictions);
  final Int32List bestClasses = Int32List(numPredictions);
  for (int c = 0; c < numClasses; c++) {
    final List<double> classScores = rawOutput[c + 4];
    for (int i = 0; i < numPredictions; i++) {
      final double score = classScores[i];
      if (score > bestScores[i]) {
        bestScores[i] = score;
        bestClasses[i] = c;
      }
    }
  }

  final List<int> candidateClasses = [];
  final List<double> candidateScores = [];
  final List<List<double>> candidateBoxes = [];
  for (int i = 0; i < numPredictions; i++) {
    final double bestScore = bestScores[i];
    if (bestScore > confidenceThreshold) {
      candidateClasses.add(bestClasses[i]);
      candidateScores.add(bestScore);
      candidateBoxes.add([rowX[i], rowY[i], rowW[i], rowH[i]]);
    }
  }

  final int numCandidates = candidateScores.length;
  if (numCandidates == 0) {
    return (<int>[], <List<double>>[], <double>[]);
  }

  // Sort candidate indices by descending score, preserving index order on ties.
  final List<int> order = List<int>.generate(
    numCandidates,
    (i) => i,
    growable: false,
  );
  order.sort((a, b) {
    final cmp = candidateScores[b].compareTo(candidateScores[a]);
    return cmp != 0 ? cmp : a.compareTo(b);
  });

  // Convert boxes to XYXY and compute areas once before suppression.
  final List<List<double>> xyxyBoxes = List<List<double>>.generate(
    numCandidates,
    (i) => xywh2xyxy(candidateBoxes[i]),
    growable: false,
  );
  final List<double> areas = List<double>.generate(numCandidates, (i) {
    final box = xyxyBoxes[i];
    return (box[2] - box[0]) * (box[3] - box[1]);
  }, growable: false);
  final List<bool> suppressed = List<bool>.filled(
    numCandidates,
    false,
    growable: false,
  );

  final List<int> finalClasses = [];
  final List<List<double>> finalBboxes = [];
  final List<double> finalScores = [];

  for (int m = 0; m < numCandidates; m++) {
    if (suppressed[m]) continue;
    final int i = order[m];
    final List<double> boxI = xyxyBoxes[i];
    final double x1i = boxI[0];
    final double y1i = boxI[1];
    final double x2i = boxI[2];
    final double y2i = boxI[3];
    final double areaI = areas[i];
    final int classI = candidateClasses[i];

    finalClasses.add(classI);
    finalBboxes.add(candidateBoxes[i]);
    finalScores.add(candidateScores[i]);

    for (int n = m + 1; n < numCandidates; n++) {
      if (suppressed[n]) continue;
      final int j = order[n];
      if (!agnostic && classI != candidateClasses[j]) continue;

      final List<double> boxJ = xyxyBoxes[j];
      final double xLeft = x1i > boxJ[0] ? x1i : boxJ[0];
      final double yTop = y1i > boxJ[1] ? y1i : boxJ[1];
      final double xRight = x2i < boxJ[2] ? x2i : boxJ[2];
      final double yBottom = y2i < boxJ[3] ? y2i : boxJ[3];
      final double width = xRight - xLeft;
      final double height = yBottom - yTop;
      if (width <= 0 || height <= 0) continue;

      final double intersectionArea = width * height;
      final double iou =
          intersectionArea / (areaI + areas[j] - intersectionArea);
      if (iou > iouThreshold) suppressed[n] = true;
    }
  }

  return (finalClasses, finalBboxes, finalScores);
}

List<double> xywh2xyxy(List<double> bbox) {
  double halfWidth = bbox[2] / 2;
  double halfHeight = bbox[3] / 2;
  return [
    bbox[0] - halfWidth,
    bbox[1] - halfHeight,
    bbox[0] + halfWidth,
    bbox[1] + halfHeight,
  ];
}

/// Computes the intersection over union between two bounding boxes encoded with
/// the xyxy format.
double computeIou(List<double> bbox1, List<double> bbox2) {
  assert(bbox1[0] < bbox1[2]);
  assert(bbox1[1] < bbox1[3]);
  assert(bbox2[0] < bbox2[2]);
  assert(bbox2[1] < bbox2[3]);

  // Determine the coordinate of the intersection rectangle
  double xLeft = max(bbox1[0], bbox2[0]);
  double yTop = max(bbox1[1], bbox2[1]);
  double xRight = min(bbox1[2], bbox2[2]);
  double yBottom = min(bbox1[3], bbox2[3]);

  if (xRight < xLeft || yBottom < yTop) {
    return 0;
  }
  double intersectionArea = (xRight - xLeft) * (yBottom - yTop);
  double bbox1Area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1]);
  double bbox2Area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1]);

  double iou = intersectionArea / (bbox1Area + bbox2Area - intersectionArea);
  assert(iou >= 0 && iou <= 1);
  return iou;
}
