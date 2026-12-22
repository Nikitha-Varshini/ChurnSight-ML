import { fitPreprocessor, normalizeCustomerInput, Preprocessor } from './dataset';
import {
  ConfusionMatrix,
  CustomerInput,
  CustomerRecord,
  FeatureImportanceItem,
  ModelEvaluation,
  ModelId,
  PredictionResult,
  RiskDriver,
  RocPoint,
} from './types';

// Seeded Mulberry32 PRNG for reproducible train/test split and Random Forest sampling
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function stratifiedSplit(
  records: CustomerRecord[],
  testRatio = 0.2,
  seed = 42
): { train: CustomerRecord[]; test: CustomerRecord[] } {
  const rng = createRng(seed);
  const pos = shuffleInPlace(
    records.filter((r) => r.Churn === 'Yes'),
    rng
  );
  const neg = shuffleInPlace(
    records.filter((r) => r.Churn === 'No'),
    rng
  );

  const posTestCount = Math.round(pos.length * testRatio);
  const negTestCount = Math.round(neg.length * testRatio);

  const test = shuffleInPlace(
    [...pos.slice(0, posTestCount), ...neg.slice(0, negTestCount)],
    rng
  );
  const train = shuffleInPlace(
    [...pos.slice(posTestCount), ...neg.slice(negTestCount)],
    rng
  );

  return { train, test };
}

function computeMetrics(
  yTrue: number[],
  yProb: number[],
  threshold = 0.5
): {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number;
  logLoss: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
} {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;
  let lossSum = 0;
  const eps = 1e-12;

  for (let i = 0; i < yTrue.length; i++) {
    const y = yTrue[i];
    const p = Math.min(1 - eps, Math.max(eps, yProb[i]));
    const pred = p >= threshold ? 1 : 0;
    if (y === 1 && pred === 1) tp++;
    else if (y === 0 && pred === 1) fp++;
    else if (y === 1 && pred === 0) fn++;
    else tn++;
    lossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
  }

  const total = yTrue.length || 1;
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1Score =
    precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const logLoss = lossSum / total;

  // ROC curve & trapezoidal AUC
  const pairs = yTrue.map((y, i) => ({ y, p: yProb[i] })).sort((a, b) => b.p - a.p);
  const totalPos = tp + fn || 1;
  const totalNeg = tn + fp || 1;
  let cumTp = 0;
  let cumFp = 0;
  let rocAuc = 0;
  let prevFpr = 0;
  let prevTpr = 0;
  const rawRoc: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) cumTp++;
    else cumFp++;

    const isLastOrDiff = i === pairs.length - 1 || pairs[i + 1].p !== pairs[i].p;
    if (isLastOrDiff) {
      const fpr = cumFp / totalNeg;
      const tpr = cumTp / totalPos;
      rocAuc += (fpr - prevFpr) * (tpr + prevTpr) * 0.5;
      prevFpr = fpr;
      prevTpr = tpr;
      rawRoc.push({ fpr, tpr, threshold: pairs[i].p });
    }
  }

  // Downsample ROC curve cleanly to ~60 points for smooth responsive charts
  const maxPoints = 64;
  const rocCurve: RocPoint[] = [];
  if (rawRoc.length <= maxPoints) {
    rocCurve.push(...rawRoc);
  } else {
    const step = (rawRoc.length - 1) / (maxPoints - 1);
    for (let i = 0; i < maxPoints; i++) {
      rocCurve.push(rawRoc[Math.round(i * step)]);
    }
  }

  return {
    accuracy,
    precision,
    recall,
    f1Score,
    rocAuc,
    logLoss,
    confusionMatrix: { tn, fp, fn, tp },
    rocCurve,
  };
}

// ============================================================================
// 1. LOGISTIC REGRESSION (L2-Regularized Batch Gradient Descent + Momentum)
// ============================================================================
interface LogisticModel {
  weights: number[];
  bias: number;
}

function trainLogisticRegression(
  X: number[][],
  y: number[],
  epochs = 260,
  lr = 0.35,
  l2 = 0.0025
): LogisticModel {
  const n = X.length;
  const d = X[0].length;
  const weights = new Array(d).fill(0);
  const posRate = y.reduce((a, b) => a + b, 0) / n;
  let bias = Math.log(Math.max(1e-4, posRate) / Math.max(1e-4, 1 - posRate));

  const velW = new Array(d).fill(0);
  let velB = 0;
  const momentum = 0.85;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const xi = X[i];
      let z = bias;
      for (let j = 0; j < d; j++) {
        const val = xi[j];
        if (val !== 0) z += weights[j] * val;
      }
      const err = sigmoid(z) - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        const val = xi[j];
        if (val !== 0) gradW[j] += err * val;
      }
    }

    const invN = 1 / n;
    const stepLr = lr / (1 + epoch * 0.003);
    velB = momentum * velB - stepLr * (gradB * invN);
    bias += velB;

    for (let j = 0; j < d; j++) {
      const g = gradW[j] * invN + l2 * weights[j];
      velW[j] = momentum * velW[j] - stepLr * g;
      weights[j] += velW[j];
    }
  }

  return { weights, bias };
}

function predictLogistic(model: LogisticModel, x: number[]): number {
  let z = model.bias;
  for (let j = 0; j < x.length; j++) {
    if (x[j] !== 0) z += model.weights[j] * x[j];
  }
  return sigmoid(z);
}

// ============================================================================
// 2. DECISION TREE CLASSIFIER (CART with Gini Impurity)
// ============================================================================
interface TreeNode {
  isLeaf: boolean;
  prob: number;
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

interface TreeOptions {
  maxDepth: number;
  minSamplesSplit: number;
  minSamplesLeaf: number;
  maxFeatures?: number;
  rng?: () => number;
}

function giniImpurity(pos: number, count: number): number {
  if (count === 0) return 0;
  const p = pos / count;
  return 2 * p * (1 - p);
}

function fitCartTree(
  X: number[][],
  y: number[],
  indices: number[],
  opts: TreeOptions,
  importances: number[],
  totalSamples: number,
  featureCache: Float64Array[],
  sortedUniqueThresholds: number[][]
): TreeNode {
  const numFeatures = X[0].length;
  const rng = opts.rng ?? createRng(42);

  function build(nodeIndices: number[], depth: number): TreeNode {
    const n = nodeIndices.length;
    let pos = 0;
    for (let i = 0; i < n; i++) pos += y[nodeIndices[i]];
    const prob = n > 0 ? pos / n : 0;

    if (
      depth >= opts.maxDepth ||
      n < opts.minSamplesSplit ||
      pos === 0 ||
      pos === n
    ) {
      return { isLeaf: true, prob };
    }

    const parentGini = giniImpurity(pos, n);
    let bestGain = 1e-7;
    let bestFeature = -1;
    let bestThreshold = 0;

    let candidateFeatures: number[];
    if (opts.maxFeatures && opts.maxFeatures < numFeatures) {
      candidateFeatures = [];
      const pool = Array.from({ length: numFeatures }, (_, i) => i);
      for (let k = 0; k < opts.maxFeatures; k++) {
        const pick = k + Math.floor(rng() * (numFeatures - k));
        const tmp = pool[k];
        pool[k] = pool[pick];
        pool[pick] = tmp;
        candidateFeatures.push(pool[k]);
      }
    } else {
      candidateFeatures = Array.from({ length: numFeatures }, (_, i) => i);
    }

    for (let fi = 0; fi < candidateFeatures.length; fi++) {
      const f = candidateFeatures[fi];
      const col = featureCache[f];
      const thresholds = sortedUniqueThresholds[f];

      for (let ti = 0; ti < thresholds.length; ti++) {
        const t = thresholds[ti];
        let leftCount = 0;
        let leftPos = 0;

        for (let i = 0; i < n; i++) {
          const rowIdx = nodeIndices[i];
          if (col[rowIdx] <= t) {
            leftCount++;
            leftPos += y[rowIdx];
          }
        }

        const rightCount = n - leftCount;
        if (leftCount < opts.minSamplesLeaf || rightCount < opts.minSamplesLeaf) {
          continue;
        }

        const rightPos = pos - leftPos;
        const weightedGini =
          (leftCount * giniImpurity(leftPos, leftCount) +
            rightCount * giniImpurity(rightPos, rightCount)) /
          n;
        const gain = parentGini - weightedGini;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = f;
          bestThreshold = t;
        }
      }
    }

    if (bestFeature === -1) {
      return { isLeaf: true, prob };
    }

    importances[bestFeature] += (n / totalSamples) * bestGain;

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    const col = featureCache[bestFeature];
    for (let i = 0; i < n; i++) {
      const rowIdx = nodeIndices[i];
      if (col[rowIdx] <= bestThreshold) leftIdx.push(rowIdx);
      else rightIdx.push(rowIdx);
    }

    return {
      isLeaf: false,
      prob,
      featureIdx: bestFeature,
      threshold: bestThreshold,
      left: build(leftIdx, depth + 1),
      right: build(rightIdx, depth + 1),
    };
  }

  return build(indices, 0);
}

function predictTree(node: TreeNode, x: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    curr = x[curr.featureIdx!] <= curr.threshold! ? curr.left! : curr.right!;
  }
  return curr.prob;
}

function buildFeatureCacheAndThresholds(X: number[][]): {
  featureCache: Float64Array[];
  thresholds: number[][];
} {
  const n = X.length;
  const d = X[0].length;
  const featureCache: Float64Array[] = [];
  const thresholds: number[][] = [];

  for (let f = 0; f < d; f++) {
    const col = new Float64Array(n);
    const vals = new Set<number>();
    for (let i = 0; i < n; i++) {
      col[i] = X[i][f];
      if (vals.size <= 30) vals.add(X[i][f]);
    }
    featureCache.push(col);

    if (vals.size <= 2) {
      // Binary one-hot feature: single threshold 0.5
      thresholds.push([0.5]);
    } else {
      // Quantile candidate thresholds for continuous features (fast & accurate)
      const sorted = Array.from(col).sort((a, b) => a - b);
      const qCount = 14;
      const cand: number[] = [];
      for (let q = 1; q < qCount; q++) {
        const val = sorted[Math.floor((q * (n - 1)) / qCount)];
        if (cand.length === 0 || val !== cand[cand.length - 1]) {
          cand.push(val);
        }
      }
      thresholds.push(cand);
    }
  }

  return { featureCache, thresholds };
}

function normalizeImportances(
  raw: number[],
  labels: string[],
  names: string[],
  directions?: Array<'churn' | 'retain' | 'neutral'>
): FeatureImportanceItem[] {
  const sum = raw.reduce((a, b) => a + Math.abs(b), 0) || 1;
  return raw
    .map((val, idx) => ({
      feature: names[idx],
      label: labels[idx],
      importance: Math.abs(val) / sum,
      direction: directions ? directions[idx] : ('neutral' as const),
    }))
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 14);
}

// ============================================================================
// TRAINED SUITE CONTAINER
// ============================================================================
export interface TrainedSuite {
  preprocessor: Preprocessor;
  trainRecords: CustomerRecord[];
  testRecords: CustomerRecord[];
  evaluations: Record<ModelId, ModelEvaluation>;
  bestModelId: ModelId;
  testRatio: number;
  randomState: number;
  predictCustomer: (input: CustomerInput, modelId: ModelId) => PredictionResult;
}

export function trainAllModels(
  records: CustomerRecord[],
  testRatio = 0.2,
  randomState = 42,
  forestTrees = 25
): TrainedSuite {
  const { train, test } = stratifiedSplit(records, testRatio, randomState);
  const preprocessor = fitPreprocessor(train);

  const XTrain = train.map((r) => preprocessor.transform(r));
  const yTrain = train.map((r) => (r.Churn === 'Yes' ? 1 : 0));
  const XTest = test.map((r) => preprocessor.transform(r));
  const yTest = test.map((r) => (r.Churn === 'Yes' ? 1 : 0));

  const { featureCache, thresholds } = buildFeatureCacheAndThresholds(XTrain);
  const allTrainIdx = Array.from({ length: XTrain.length }, (_, i) => i);
  const numFeatures = XTrain[0].length;

  // --- 1. Logistic Regression ---
  const t0 = performance.now();
  const lrModel = trainLogisticRegression(XTrain, yTrain);
  const lrProbs = XTest.map((x) => predictLogistic(lrModel, x));
  const lrMetrics = computeMetrics(yTest, lrProbs);
  const lrTime = Math.round(performance.now() - t0);

  const lrDirections = lrModel.weights.map((w) =>
    w > 0.01 ? ('churn' as const) : w < -0.01 ? ('retain' as const) : ('neutral' as const)
  );
  const lrImportance = normalizeImportances(
    lrModel.weights,
    preprocessor.featureLabels,
    preprocessor.featureNames,
    lrDirections
  );

  // --- 2. Decision Tree Classifier ---
  const t1 = performance.now();
  const dtImpRaw = new Array(numFeatures).fill(0);
  const dtModel = fitCartTree(
    XTrain,
    yTrain,
    allTrainIdx,
    { maxDepth: 6, minSamplesSplit: 24, minSamplesLeaf: 10 },
    dtImpRaw,
    XTrain.length,
    featureCache,
    thresholds
  );
  const dtProbs = XTest.map((x) => predictTree(dtModel, x));
  const dtMetrics = computeMetrics(yTest, dtProbs);
  const dtTime = Math.round(performance.now() - t1);
  const dtImportance = normalizeImportances(
    dtImpRaw,
    preprocessor.featureLabels,
    preprocessor.featureNames
  );

  // --- 3. Random Forest Classifier ---
  const t2 = performance.now();
  const rfImpRaw = new Array(numFeatures).fill(0);
  const rfRng = createRng(randomState + 100);
  const rfMaxFeatures = Math.max(4, Math.round(Math.sqrt(numFeatures)));
  const forest: TreeNode[] = [];

  for (let b = 0; b < forestTrees; b++) {
    const sampleIdx: number[] = new Array(XTrain.length);
    for (let i = 0; i < XTrain.length; i++) {
      sampleIdx[i] = Math.floor(rfRng() * XTrain.length);
    }
    const tree = fitCartTree(
      XTrain,
      yTrain,
      sampleIdx,
      {
        maxDepth: 8,
        minSamplesSplit: 14,
        minSamplesLeaf: 5,
        maxFeatures: rfMaxFeatures,
        rng: rfRng,
      },
      rfImpRaw,
      XTrain.length,
      featureCache,
      thresholds
    );
    forest.push(tree);
  }

  const rfProbs = XTest.map((x) => {
    let sum = 0;
    for (let t = 0; t < forest.length; t++) sum += predictTree(forest[t], x);
    return sum / forest.length;
  });
  const rfMetrics = computeMetrics(yTest, rfProbs);
  const rfTime = Math.round(performance.now() - t2);
  const rfImportance = normalizeImportances(
    rfImpRaw,
    preprocessor.featureLabels,
    preprocessor.featureNames
  );

  const evaluations: Record<ModelId, ModelEvaluation> = {
    logistic_regression: {
      id: 'logistic_regression',
      name: 'Logistic Regression',
      shortName: 'Logistic Reg.',
      description:
        'A linear probability classifier using L2 regularization. Fast, well-calibrated, and directly shows whether each feature pushes a customer toward churning or staying.',
      hyperparameters: 'L2 penalty = 0.0025, epochs = 260, momentum = 0.85, StandardScaler',
      trainSamples: train.length,
      testSamples: test.length,
      ...lrMetrics,
      featureImportance: lrImportance,
      trainDurationMs: lrTime,
      bestFor: 'Interpretable probabilities & identifying clear churn drivers',
    },
    decision_tree: {
      id: 'decision_tree',
      name: 'Decision Tree Classifier',
      shortName: 'Decision Tree',
      description:
        'A single rule-based tree splitting customers by Gini impurity. Easy to explain visually as if-then business rules, though more prone to variance than an ensemble.',
      hyperparameters: 'max_depth = 6, min_samples_split = 24, min_samples_leaf = 10, criterion = gini',
      trainSamples: train.length,
      testSamples: test.length,
      ...dtMetrics,
      featureImportance: dtImportance,
      trainDurationMs: dtTime,
      bestFor: 'Transparent decision rules for non-technical stakeholders',
    },
    random_forest: {
      id: 'random_forest',
      name: 'Random Forest Classifier',
      shortName: 'Random Forest',
      description: `An ensemble of ${forestTrees} bootstrapped decision trees voting together on random feature subsets. Captures non-linear interactions while controlling overfitting.`,
      hyperparameters: `n_estimators = ${forestTrees}, max_depth = 8, max_features = sqrt(p) (${rfMaxFeatures})`,
      trainSamples: train.length,
      testSamples: test.length,
      ...rfMetrics,
      featureImportance: rfImportance,
      trainDurationMs: rfTime,
      bestFor: 'Robust ensemble generalization on tabular customer profiles',
    },
  };

  // Select best model objectively by ROC-AUC + F1 composite (breaking ties cleanly)
  const candidates: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  let bestModelId: ModelId = 'logistic_regression';
  let bestScore = -1;
  for (const id of candidates) {
    const m = evaluations[id];
    const score = m.f1Score * 0.55 + m.rocAuc * 0.45;
    if (score > bestScore) {
      bestScore = score;
      bestModelId = id;
    }
  }

  const predictCustomer = (rawInput: CustomerInput, modelId: ModelId): PredictionResult => {
    const input = normalizeCustomerInput(rawInput);
    const vec = preprocessor.transform(input);

    const lrP = predictLogistic(lrModel, vec);
    const dtP = predictTree(dtModel, vec);
    const rfP = forest.reduce((s, tree) => s + predictTree(tree, vec), 0) / forest.length;

    const modelProbabilities: Record<ModelId, number> = {
      logistic_regression: lrP,
      decision_tree: dtP,
      random_forest: rfP,
    };

    const probability = modelProbabilities[modelId];
    const predictedChurn = probability >= 0.5;
    const riskTier: PredictionResult['riskTier'] =
      probability >= 0.65 ? 'High Risk' : probability >= 0.35 ? 'Moderate Risk' : 'Low Risk';

    const drivers = analyzeRiskDrivers(input);
    const recommendations = buildRetentionRecommendations(input, riskTier);

    const headline = predictedChurn
      ? `Likely to Churn (${(probability * 100).toFixed(1)}% probability)`
      : `Likely to Stay (${((1 - probability) * 100).toFixed(1)}% retention confidence)`;

    const summary =
      riskTier === 'High Risk'
        ? 'This profile strongly matches customers who discontinued service. Immediate retention outreach is recommended.'
        : riskTier === 'Moderate Risk'
          ? 'This customer exhibits mixed churn signals. Proactive value reinforcement or a contract incentive can reduce risk.'
          : 'This customer shows strong retention indicators. Maintain service quality and monitor during upcoming billing cycles.';

    return {
      modelId,
      modelName: evaluations[modelId].name,
      probability,
      predictedChurn,
      riskTier,
      headline,
      summary,
      drivers,
      recommendations,
      modelProbabilities,
    };
  };

  return {
    preprocessor,
    trainRecords: train,
    testRecords: test,
    evaluations,
    bestModelId,
    testRatio,
    randomState,
    predictCustomer,
  };
}

function analyzeRiskDrivers(input: CustomerInput): RiskDriver[] {
  const drivers: RiskDriver[] = [];

  if (input.Contract === 'Month-to-month') {
    drivers.push({
      factor: 'Month-to-month contract',
      impact: 'high',
      detail: 'No switching commitment makes leaving low-friction compared to annual plans.',
    });
  } else if (input.Contract === 'Two year') {
    drivers.push({
      factor: 'Two-year contract',
      impact: 'protective',
      detail: 'Long-term contract commitment strongly correlates with customer retention.',
    });
  } else {
    drivers.push({
      factor: 'One-year contract',
      impact: 'protective',
      detail: 'Annual agreement lowers churn likelihood versus month-to-month billing.',
    });
  }

  if (input.tenure <= 6) {
    drivers.push({
      factor: `Very short tenure (${input.tenure} mo)`,
      impact: 'high',
      detail: 'Early-stage subscribers churn at the highest rate during the first 6 months.',
    });
  } else if (input.tenure <= 18) {
    drivers.push({
      factor: `Developing tenure (${input.tenure} mo)`,
      impact: 'medium',
      detail: 'Customer has not yet crossed the long-term loyalty threshold.',
    });
  } else if (input.tenure >= 36) {
    drivers.push({
      factor: `Long tenure (${input.tenure} mo)`,
      impact: 'protective',
      detail: 'Established customers demonstrate much lower switching probability.',
    });
  }

  if (input.InternetService === 'Fiber optic') {
    drivers.push({
      factor: 'Fiber optic plan',
      impact: 'medium',
      detail: 'Higher monthly pricing and competitive fiber alternatives elevate churn risk.',
    });
  } else if (input.InternetService === 'No') {
    drivers.push({
      factor: 'Phone-only customer',
      impact: 'protective',
      detail: 'Customers without internet service historically show much lower churn.',
    });
  }

  if (input.PaymentMethod === 'Electronic check') {
    drivers.push({
      factor: 'Electronic check payment',
      impact: 'high',
      detail: 'Electronic check users consistently show the highest churn rate across payment types.',
    });
  } else if (input.PaymentMethod.includes('automatic')) {
    drivers.push({
      factor: 'Automatic payment enrolled',
      impact: 'protective',
      detail: 'Autopay reduces billing friction and correlates with lower voluntary churn.',
    });
  }

  if (input.InternetService !== 'No' && input.TechSupport === 'No') {
    drivers.push({
      factor: 'No tech support',
      impact: 'medium',
      detail: 'Subscribers without technical support report higher unresolved service frustration.',
    });
  }

  if (input.InternetService !== 'No' && input.OnlineSecurity === 'No') {
    drivers.push({
      factor: 'No online security add-on',
      impact: 'medium',
      detail: 'Lack of security add-ons reduces ecosystem stickiness and perceived value.',
    });
  } else if (input.OnlineSecurity === 'Yes' && input.TechSupport === 'Yes') {
    drivers.push({
      factor: 'Security & support bundle',
      impact: 'protective',
      detail: 'Active protection services noticeably reinforce customer retention.',
    });
  }

  if (input.MonthlyCharges >= 80) {
    drivers.push({
      factor: `High monthly bill ($${input.MonthlyCharges.toFixed(2)})`,
      impact: 'medium',
      detail: 'Elevated monthly spend increases price sensitivity if value feels unclear.',
    });
  }

  return drivers.slice(0, 6);
}

function buildRetentionRecommendations(
  input: CustomerInput,
  riskTier: PredictionResult['riskTier']
): string[] {
  const recs: string[] = [];

  if (input.Contract === 'Month-to-month') {
    recs.push(
      'Offer a discounted 1-year or 2-year contract upgrade (e.g., 10–15% bill credit) to lock in commitment.'
    );
  }
  if (input.PaymentMethod === 'Electronic check') {
    recs.push(
      'Incentivize switching from electronic check to automatic bank transfer or credit card autopay with a one-time $10–$20 credit.'
    );
  }
  if (input.InternetService !== 'No' && (input.TechSupport === 'No' || input.OnlineSecurity === 'No')) {
    recs.push(
      'Provide a complimentary 3-month trial of Online Security and Tech Support to increase service value and stickiness.'
    );
  }
  if (input.tenure <= 6) {
    recs.push(
      'Trigger a proactive onboarding check-in call during the first 90 days to verify internet reliability and billing clarity.'
    );
  }
  if (input.MonthlyCharges >= 80) {
    recs.push(
      'Review the customer’s plan tier for a right-sized bundle so perceived value aligns with monthly charges.'
    );
  }
  if (recs.length === 0) {
    recs.push(
      riskTier === 'Low Risk'
        ? 'Enroll the customer in a loyalty appreciation program or referral bonus rather than applying unnecessary discounts.'
        : 'Schedule a periodic satisfaction check-in ahead of the next contract renewal window.'
    );
  }

  return recs.slice(0, 4);
}
