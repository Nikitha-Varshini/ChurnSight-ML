export type ModelId = 'logistic_regression' | 'decision_tree' | 'random_forest';

export interface CustomerRecord {
  customerID: string;
  gender: 'Male' | 'Female';
  SeniorCitizen: 0 | 1;
  Partner: 'Yes' | 'No';
  Dependents: 'Yes' | 'No';
  tenure: number;
  PhoneService: 'Yes' | 'No';
  MultipleLines: 'Yes' | 'No' | 'No phone service';
  InternetService: 'DSL' | 'Fiber optic' | 'No';
  OnlineSecurity: 'Yes' | 'No' | 'No internet service';
  OnlineBackup: 'Yes' | 'No' | 'No internet service';
  DeviceProtection: 'Yes' | 'No' | 'No internet service';
  TechSupport: 'Yes' | 'No' | 'No internet service';
  StreamingTV: 'Yes' | 'No' | 'No internet service';
  StreamingMovies: 'Yes' | 'No' | 'No internet service';
  Contract: 'Month-to-month' | 'One year' | 'Two year';
  PaperlessBilling: 'Yes' | 'No';
  PaymentMethod:
    | 'Electronic check'
    | 'Mailed check'
    | 'Bank transfer (automatic)'
    | 'Credit card (automatic)';
  MonthlyCharges: number;
  TotalCharges: number | null;
  Churn: 'Yes' | 'No';
}

export interface CustomerInput {
  gender: 'Male' | 'Female';
  SeniorCitizen: 0 | 1;
  Partner: 'Yes' | 'No';
  Dependents: 'Yes' | 'No';
  tenure: number;
  PhoneService: 'Yes' | 'No';
  MultipleLines: 'Yes' | 'No' | 'No phone service';
  InternetService: 'DSL' | 'Fiber optic' | 'No';
  OnlineSecurity: 'Yes' | 'No' | 'No internet service';
  OnlineBackup: 'Yes' | 'No' | 'No internet service';
  DeviceProtection: 'Yes' | 'No' | 'No internet service';
  TechSupport: 'Yes' | 'No' | 'No internet service';
  StreamingTV: 'Yes' | 'No' | 'No internet service';
  StreamingMovies: 'Yes' | 'No' | 'No internet service';
  Contract: 'Month-to-month' | 'One year' | 'Two year';
  PaperlessBilling: 'Yes' | 'No';
  PaymentMethod:
    | 'Electronic check'
    | 'Mailed check'
    | 'Bank transfer (automatic)'
    | 'Credit card (automatic)';
  MonthlyCharges: number;
  TotalCharges: number;
}

export interface DatasetStats {
  totalRows: number;
  totalColumns: number;
  churnCount: number;
  retainedCount: number;
  churnRate: number;
  retentionRate: number;
  missingTotalCharges: number;
  duplicateRows: number;
  avgMonthlyCharges: number;
  avgMonthlyChargesChurned: number;
  avgMonthlyChargesRetained: number;
  avgTenure: number;
  avgTenureChurned: number;
  avgTenureRetained: number;
  monthlyRevenueAtRisk: number;
  totalMonthlyRevenue: number;
  medianTotalCharges: number;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number;
  direction?: 'churn' | 'retain' | 'neutral';
}

export interface ModelEvaluation {
  id: ModelId;
  name: string;
  shortName: string;
  description: string;
  hyperparameters: string;
  trainSamples: number;
  testSamples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number;
  logLoss: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
  featureImportance: FeatureImportanceItem[];
  trainDurationMs: number;
  bestFor: string;
}

export interface RiskDriver {
  factor: string;
  impact: 'high' | 'medium' | 'protective';
  detail: string;
}

export interface PredictionResult {
  modelId: ModelId;
  modelName: string;
  probability: number;
  predictedChurn: boolean;
  riskTier: 'Low Risk' | 'Moderate Risk' | 'High Risk';
  headline: string;
  summary: string;
  drivers: RiskDriver[];
  recommendations: string[];
  modelProbabilities: Record<ModelId, number>;
}
