import { CustomerInput, CustomerRecord, DatasetStats } from './types';

export const CATEGORICAL_FEATURES: Array<{
  key: keyof CustomerInput;
  label: string;
  categories: string[];
}> = [
  { key: 'gender', label: 'Gender', categories: ['Female', 'Male'] },
  { key: 'Partner', label: 'Partner', categories: ['No', 'Yes'] },
  { key: 'Dependents', label: 'Dependents', categories: ['No', 'Yes'] },
  { key: 'PhoneService', label: 'Phone Service', categories: ['No', 'Yes'] },
  {
    key: 'MultipleLines',
    label: 'Multiple Lines',
    categories: ['No', 'No phone service', 'Yes'],
  },
  {
    key: 'InternetService',
    label: 'Internet Service',
    categories: ['DSL', 'Fiber optic', 'No'],
  },
  {
    key: 'OnlineSecurity',
    label: 'Online Security',
    categories: ['No', 'No internet service', 'Yes'],
  },
  {
    key: 'OnlineBackup',
    label: 'Online Backup',
    categories: ['No', 'No internet service', 'Yes'],
  },
  {
    key: 'DeviceProtection',
    label: 'Device Protection',
    categories: ['No', 'No internet service', 'Yes'],
  },
  {
    key: 'TechSupport',
    label: 'Tech Support',
    categories: ['No', 'No internet service', 'Yes'],
  },
  {
    key: 'StreamingTV',
    label: 'Streaming TV',
    categories: ['No', 'No internet service', 'Yes'],
  },
  {
    key: 'StreamingMovies',
    label: 'Streaming Movies',
    categories: ['No', 'No internet service', 'Yes'],
  },
  {
    key: 'Contract',
    label: 'Contract',
    categories: ['Month-to-month', 'One year', 'Two year'],
  },
  { key: 'PaperlessBilling', label: 'Paperless Billing', categories: ['No', 'Yes'] },
  {
    key: 'PaymentMethod',
    label: 'Payment Method',
    categories: [
      'Bank transfer (automatic)',
      'Credit card (automatic)',
      'Electronic check',
      'Mailed check',
    ],
  },
];

export const NUMERIC_FEATURES: Array<{ key: keyof CustomerInput; label: string }> = [
  { key: 'SeniorCitizen', label: 'Senior Citizen' },
  { key: 'tenure', label: 'Tenure (Months)' },
  { key: 'MonthlyCharges', label: 'Monthly Charges ($)' },
  { key: 'TotalCharges', label: 'Total Charges ($)' },
];

export interface Preprocessor {
  featureNames: string[];
  featureLabels: string[];
  numericMeans: number[];
  numericStds: number[];
  totalChargesMedian: number;
  transform: (record: CustomerInput | CustomerRecord) => number[];
}

export function parseTelcoCsv(csvText: string): CustomerRecord[] {
  const lines = csvText.replace(/\r\n/g, '\n').replace(/\r/g, '\n').trim().split('\n');
  if (lines.length < 2) {
    throw new Error('CSV dataset appears empty or malformed.');
  }

  const headers = lines[0].split(',').map((h) => h.trim());
  const idx = (name: string) => headers.indexOf(name);

  const records: CustomerRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const rawLine = lines[i].trim();
    if (!rawLine) continue;
    const cols = rawLine.split(',');
    if (cols.length < headers.length) continue;

    const totalChargesRaw = cols[idx('TotalCharges')]?.trim() ?? '';
    const parsedTotal = totalChargesRaw === '' ? null : Number.parseFloat(totalChargesRaw);
    const totalCharges = parsedTotal !== null && Number.isFinite(parsedTotal) ? parsedTotal : null;

    records.push({
      customerID: cols[idx('customerID')].trim(),
      gender: cols[idx('gender')].trim() as CustomerRecord['gender'],
      SeniorCitizen: Number.parseInt(cols[idx('SeniorCitizen')].trim(), 10) === 1 ? 1 : 0,
      Partner: cols[idx('Partner')].trim() as 'Yes' | 'No',
      Dependents: cols[idx('Dependents')].trim() as 'Yes' | 'No',
      tenure: Number.parseInt(cols[idx('tenure')].trim(), 10) || 0,
      PhoneService: cols[idx('PhoneService')].trim() as 'Yes' | 'No',
      MultipleLines: cols[idx('MultipleLines')].trim() as CustomerRecord['MultipleLines'],
      InternetService: cols[idx('InternetService')].trim() as CustomerRecord['InternetService'],
      OnlineSecurity: cols[idx('OnlineSecurity')].trim() as CustomerRecord['OnlineSecurity'],
      OnlineBackup: cols[idx('OnlineBackup')].trim() as CustomerRecord['OnlineBackup'],
      DeviceProtection: cols[idx('DeviceProtection')].trim() as CustomerRecord['DeviceProtection'],
      TechSupport: cols[idx('TechSupport')].trim() as CustomerRecord['TechSupport'],
      StreamingTV: cols[idx('StreamingTV')].trim() as CustomerRecord['StreamingTV'],
      StreamingMovies: cols[idx('StreamingMovies')].trim() as CustomerRecord['StreamingMovies'],
      Contract: cols[idx('Contract')].trim() as CustomerRecord['Contract'],
      PaperlessBilling: cols[idx('PaperlessBilling')].trim() as 'Yes' | 'No',
      PaymentMethod: cols[idx('PaymentMethod')].trim() as CustomerRecord['PaymentMethod'],
      MonthlyCharges: Number.parseFloat(cols[idx('MonthlyCharges')].trim()) || 0,
      TotalCharges: totalCharges,
      Churn: cols[idx('Churn')].trim() as 'Yes' | 'No',
    });
  }

  return records;
}

export function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export function computeDatasetStats(records: CustomerRecord[]): DatasetStats {
  const totalRows = records.length;
  const churned = records.filter((r) => r.Churn === 'Yes');
  const retained = records.filter((r) => r.Churn === 'No');
  const missingTotalCharges = records.filter((r) => r.TotalCharges === null).length;

  const seenIds = new Set<string>();
  let duplicateRows = 0;
  for (const r of records) {
    if (seenIds.has(r.customerID)) duplicateRows++;
    else seenIds.add(r.customerID);
  }

  const validTotals = records
    .map((r) => r.TotalCharges)
    .filter((v): v is number => v !== null);
  const medianTotalCharges = computeMedian(validTotals);

  const avg = (arr: CustomerRecord[], fn: (r: CustomerRecord) => number) =>
    arr.length ? arr.reduce((sum, r) => sum + fn(r), 0) / arr.length : 0;

  const totalMonthlyRevenue = records.reduce((s, r) => s + r.MonthlyCharges, 0);
  const monthlyRevenueAtRisk = churned.reduce((s, r) => s + r.MonthlyCharges, 0);

  return {
    totalRows,
    totalColumns: 21,
    churnCount: churned.length,
    retainedCount: retained.length,
    churnRate: totalRows ? churned.length / totalRows : 0,
    retentionRate: totalRows ? retained.length / totalRows : 0,
    missingTotalCharges,
    duplicateRows,
    avgMonthlyCharges: avg(records, (r) => r.MonthlyCharges),
    avgMonthlyChargesChurned: avg(churned, (r) => r.MonthlyCharges),
    avgMonthlyChargesRetained: avg(retained, (r) => r.MonthlyCharges),
    avgTenure: avg(records, (r) => r.tenure),
    avgTenureChurned: avg(churned, (r) => r.tenure),
    avgTenureRetained: avg(retained, (r) => r.tenure),
    monthlyRevenueAtRisk,
    totalMonthlyRevenue,
    medianTotalCharges,
  };
}

/**
 * Fits imputation median, StandardScaler mean/std, and OneHotEncoder columns
 * STRICTLY on training records to eliminate data leakage.
 */
export function fitPreprocessor(trainRecords: CustomerRecord[]): Preprocessor {
  const trainTotals = trainRecords
    .map((r) => r.TotalCharges)
    .filter((v): v is number => v !== null);
  const totalChargesMedian = computeMedian(trainTotals);

  const featureNames: string[] = [];
  const featureLabels: string[] = [];

  for (const num of NUMERIC_FEATURES) {
    featureNames.push(num.key);
    featureLabels.push(num.label);
  }

  for (const cat of CATEGORICAL_FEATURES) {
    // Drop first category only? Keep all categories for tree interpretability
    // and L2 regularization handles collinearity cleanly in Logistic Regression.
    for (const c of cat.categories) {
      featureNames.push(`${cat.key}_${c}`);
      featureLabels.push(`${cat.label}: ${c}`);
    }
  }

  const numericMeans: number[] = [];
  const numericStds: number[] = [];

  for (const num of NUMERIC_FEATURES) {
    const vals = trainRecords.map((r) => {
      if (num.key === 'TotalCharges') {
        return r.TotalCharges === null ? totalChargesMedian : r.TotalCharges;
      }
      return Number(r[num.key]);
    });
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length;
    const std = Math.sqrt(variance) || 1;
    numericMeans.push(mean);
    numericStds.push(std);
  }

  const transform = (record: CustomerInput | CustomerRecord): number[] => {
    const vec: number[] = new Array(featureNames.length).fill(0);
    let offset = 0;

    for (let i = 0; i < NUMERIC_FEATURES.length; i++) {
      const key = NUMERIC_FEATURES[i].key;
      let val: number;
      if (key === 'TotalCharges') {
        val =
          record.TotalCharges === null || !Number.isFinite(record.TotalCharges)
            ? totalChargesMedian
            : Number(record.TotalCharges);
      } else {
        val = Number(record[key]);
      }
      vec[offset++] = (val - numericMeans[i]) / numericStds[i];
    }

    for (const cat of CATEGORICAL_FEATURES) {
      const val = String(record[cat.key]);
      for (const c of cat.categories) {
        vec[offset++] = val === c ? 1 : 0;
      }
    }

    return vec;
  };

  return {
    featureNames,
    featureLabels,
    numericMeans,
    numericStds,
    totalChargesMedian,
    transform,
  };
}

export async function loadTelcoDataset(): Promise<CustomerRecord[]> {
  const res = await fetch('/data/Telco-Customer-Churn.csv');
  if (!res.ok) {
    throw new Error(`Failed to load IBM Telco dataset (HTTP ${res.status}).`);
  }
  const text = await res.text();
  return parseTelcoCsv(text);
}

export function formatCurrency(value: number, decimals = 2): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

export function formatPercent(ratio: number, decimals = 1): string {
  return `${(ratio * 100).toFixed(decimals)}%`;
}

export function computePearsonCorrelation(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n === 0) return 0;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const denom = Math.sqrt(denX * denY);
  return denom === 0 ? 0 : num / denom;
}

export function normalizeCustomerInput(input: CustomerInput): CustomerInput {
  const next = { ...input };
  if (next.PhoneService === 'No') {
    next.MultipleLines = 'No phone service';
  } else if (next.MultipleLines === 'No phone service') {
    next.MultipleLines = 'No';
  }
  if (next.InternetService === 'No') {
    next.OnlineSecurity = 'No internet service';
    next.OnlineBackup = 'No internet service';
    next.DeviceProtection = 'No internet service';
    next.TechSupport = 'No internet service';
    next.StreamingTV = 'No internet service';
    next.StreamingMovies = 'No internet service';
  } else {
    if (next.OnlineSecurity === 'No internet service') next.OnlineSecurity = 'No';
    if (next.OnlineBackup === 'No internet service') next.OnlineBackup = 'No';
    if (next.DeviceProtection === 'No internet service') next.DeviceProtection = 'No';
    if (next.TechSupport === 'No internet service') next.TechSupport = 'No';
    if (next.StreamingTV === 'No internet service') next.StreamingTV = 'No';
    if (next.StreamingMovies === 'No internet service') next.StreamingMovies = 'No';
  }
  return next;
}

export const SAMPLE_CUSTOMER_PROFILES: Array<{
  id: string;
  title: string;
  expectedOutcome: string;
  input: CustomerInput;
}> = [
  {
    id: 'high-risk',
    title: 'High Risk: New Fiber Month-to-Month',
    expectedOutcome: 'Likely to Churn (~70–85%)',
    input: {
      gender: 'Female',
      SeniorCitizen: 0,
      Partner: 'No',
      Dependents: 'No',
      tenure: 2,
      PhoneService: 'Yes',
      MultipleLines: 'No',
      InternetService: 'Fiber optic',
      OnlineSecurity: 'No',
      OnlineBackup: 'No',
      DeviceProtection: 'No',
      TechSupport: 'No',
      StreamingTV: 'Yes',
      StreamingMovies: 'Yes',
      Contract: 'Month-to-month',
      PaperlessBilling: 'Yes',
      PaymentMethod: 'Electronic check',
      MonthlyCharges: 95.6,
      TotalCharges: 191.2,
    },
  },
  {
    id: 'low-risk',
    title: 'Low Risk: Loyal Two-Year Subscriber',
    expectedOutcome: 'Likely to Stay (~2–10%)',
    input: {
      gender: 'Male',
      SeniorCitizen: 0,
      Partner: 'Yes',
      Dependents: 'Yes',
      tenure: 64,
      PhoneService: 'Yes',
      MultipleLines: 'Yes',
      InternetService: 'DSL',
      OnlineSecurity: 'Yes',
      OnlineBackup: 'Yes',
      DeviceProtection: 'Yes',
      TechSupport: 'Yes',
      StreamingTV: 'Yes',
      StreamingMovies: 'Yes',
      Contract: 'Two year',
      PaperlessBilling: 'No',
      PaymentMethod: 'Bank transfer (automatic)',
      MonthlyCharges: 82.5,
      TotalCharges: 5280.0,
    },
  },
  {
    id: 'moderate-risk',
    title: 'Borderline: Senior DSL Monthly',
    expectedOutcome: 'Moderate Risk (~35–55%)',
    input: {
      gender: 'Male',
      SeniorCitizen: 1,
      Partner: 'Yes',
      Dependents: 'No',
      tenure: 14,
      PhoneService: 'Yes',
      MultipleLines: 'Yes',
      InternetService: 'Fiber optic',
      OnlineSecurity: 'No',
      OnlineBackup: 'Yes',
      DeviceProtection: 'No',
      TechSupport: 'No',
      StreamingTV: 'No',
      StreamingMovies: 'No',
      Contract: 'Month-to-month',
      PaperlessBilling: 'Yes',
      PaymentMethod: 'Credit card (automatic)',
      MonthlyCharges: 79.85,
      TotalCharges: 1117.9,
    },
  },
];
