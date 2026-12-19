import 'dart:math';
import 'dart:typed_data';

/// Non-maximum suppression on raw model output.
///
/// The first four rows of [rawOutput] are box coordinates in xyxy format
/// (x1, y1, x2, y2); the remaining rows are the class scores.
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
  final List<double> rowX1 = rawOutput[0];
  final List<double> rowY1 = rawOutput[1];
  final List<double> rowX2 = rawOutput[2];
  final List<double> rowY2 = rawOutput[3];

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

  final List<int> candidateIndices = [];
  final List<int> candidateClasses = [];
  final List<double> candidateScores = [];
  for (int i = 0; i < numPredictions; i++) {
    final double bestScore = bestScores[i];
    if (bestScore > confidenceThreshold) {
      candidateIndices.add(i);
      candidateClasses.add(bestClasses[i]);
      candidateScores.add(bestScore);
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

  // Compute box areas once before suppression. Boxes are already in xyxy.
  final Float64List areas = Float64List(numCandidates);
  for (int c = 0; c < numCandidates; c++) {
    final int i = candidateIndices[c];
    areas[c] = (rowX2[i] - rowX1[i]) * (rowY2[i] - rowY1[i]);
  }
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
    final int indexI = candidateIndices[i];
    final double x1i = rowX1[indexI];
    final double y1i = rowY1[indexI];
    final double x2i = rowX2[indexI];
    final double y2i = rowY2[indexI];
    final double areaI = areas[i];
    final int classI = candidateClasses[i];

    finalClasses.add(classI);
    finalBboxes.add([x1i, y1i, x2i, y2i]);
    finalScores.add(candidateScores[i]);

    for (int n = m + 1; n < numCandidates; n++) {
      if (suppressed[n]) continue;
      final int j = order[n];
      if (!agnostic && classI != candidateClasses[j]) continue;

      final int indexJ = candidateIndices[j];
      final double x1j = rowX1[indexJ];
      final double y1j = rowY1[indexJ];
      final double x2j = rowX2[indexJ];
      final double y2j = rowY2[indexJ];
      final double xLeft = x1i > x1j ? x1i : x1j;
      final double yTop = y1i > y1j ? y1i : y1j;
      final double xRight = x2i < x2j ? x2i : x2j;
      final double yBottom = y2i < y2j ? y2i : y2j;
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
