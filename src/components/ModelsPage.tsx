import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RefreshCw } from 'lucide-react';
import { formatPercent } from '../ml/dataset';
import { TrainedSuite } from '../ml/models';
import { ModelId } from '../ml/types';

interface ModelsPageProps {
  suite: TrainedSuite;
  isRetraining: boolean;
  onRetrain: (testRatio: number, randomState: number) => void;
}

export function ModelsPage({ suite, isRetraining, onRetrain }: ModelsPageProps) {
  const [testRatio, setTestRatio] = useState(suite.testRatio);
  const [randomState, setRandomState] = useState(suite.randomState);
  const [importanceModel, setImportanceModel] = useState<ModelId>(suite.bestModelId);

  const modelIds: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];

  // Interpolate ROC curves onto common FPR grid for smooth multi-line comparison
  const rocData = useMemo(() => {
    const sampleGrid = Array.from({ length: 41 }, (_, i) => Number((i * 0.025).toFixed(3)));
    const interp = (curve: Array<{ fpr: number; tpr: number }>, targetFpr: number) => {
      if (targetFpr <= 0) return 0;
      if (targetFpr >= 1) return 1;
      for (let i = 1; i < curve.length; i++) {
        if (curve[i].fpr >= targetFpr) {
          const prev = curve[i - 1];
          const curr = curve[i];
          const span = curr.fpr - prev.fpr;
          if (span === 0) return curr.tpr;
          const ratio = (targetFpr - prev.fpr) / span;
          return prev.tpr + ratio * (curr.tpr - prev.tpr);
        }
      }
      return 1;
    };

    return sampleGrid.map((fpr) => ({
      fpr: Number((fpr * 100).toFixed(1)),
      'Logistic Reg.': Number(
        (interp(suite.evaluations.logistic_regression.rocCurve, fpr) * 100).toFixed(1)
      ),
      'Decision Tree': Number(
        (interp(suite.evaluations.decision_tree.rocCurve, fpr) * 100).toFixed(1)
      ),
      'Random Forest': Number(
        (interp(suite.evaluations.random_forest.rocCurve, fpr) * 100).toFixed(1)
      ),
      Baseline: Number((fpr * 100).toFixed(1)),
    }));
  }, [suite]);

  const featureData = useMemo(() => {
    return suite.evaluations[importanceModel].featureImportance.slice(0, 10).map((item) => ({
      label: item.label.length > 26 ? `${item.label.slice(0, 25)}…` : item.label,
      fullLabel: item.label,
      pct: Number((item.importance * 100).toFixed(2)),
      direction: item.direction,
    }));
  }, [suite, importanceModel]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-[#E4E7EC]">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">
            Model Architecture & Live Evaluation
          </h1>
          <p className="text-sm text-[#475569]">
            Inspect how all three algorithms are trained, compare ROC curves and feature importances, or retrain live with a different split.
          </p>
        </div>

        {/* Live Retrain Control */}
        <div className="flex flex-wrap items-center gap-2.5 bg-white border border-[#E4E7EC] rounded-lg px-3 py-2">
          <label className="text-xs text-[#64748B] font-medium" htmlFor="split-select">
            Test split
          </label>
          <select
            id="split-select"
            value={String(testRatio)}
            onChange={(e) => setTestRatio(Number(e.target.value))}
            className="text-xs font-mono font-medium text-[#0F172A] bg-[#F8FAFC] border border-[#CBD5E1] rounded px-2 py-1"
          >
            <option value="0.15">15%</option>
            <option value="0.2">20%</option>
            <option value="0.25">25%</option>
            <option value="0.3">30%</option>
          </select>

          <label className="text-xs text-[#64748B] font-medium ml-1" htmlFor="seed-select">
            Seed
          </label>
          <select
            id="seed-select"
            value={String(randomState)}
            onChange={(e) => setRandomState(Number(e.target.value))}
            className="text-xs font-mono font-medium text-[#0F172A] bg-[#F8FAFC] border border-[#CBD5E1] rounded px-2 py-1"
          >
            <option value="42">42</option>
            <option value="7">7</option>
            <option value="123">123</option>
          </select>

          <button
            onClick={() => onRetrain(testRatio, randomState)}
            disabled={isRetraining}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625C] disabled:opacity-60 rounded-md transition-colors cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isRetraining ? 'animate-spin' : ''}`} />
            {isRetraining ? 'Training...' : 'Retrain Models'}
          </button>
        </div>
      </div>

      {/* Exact Metrics Table */}
      <section className="bg-white border border-[#E4E7EC] rounded-xl overflow-hidden">
        <div className="p-6 border-b border-[#E4E7EC]">
          <h2 className="text-base font-semibold text-[#0F172A]">
            Test Set Benchmark Summary
          </h2>
          <p className="text-xs text-[#64748B] mt-1">
            Trained on {suite.trainRecords.length.toLocaleString()} records · Evaluated on{' '}
            {suite.testRecords.length.toLocaleString()} unseen records · Selected using 55% F1-Score + 45% ROC-AUC
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-[#F8FAFC] border-b border-[#E4E7EC] text-left text-xs font-medium text-[#64748B]">
                <th className="py-3 px-6">Algorithm</th>
                <th className="py-3 px-4 text-right">Accuracy</th>
                <th className="py-3 px-4 text-right">Precision</th>
                <th className="py-3 px-4 text-right">Recall</th>
                <th className="py-3 px-4 text-right">F1-Score</th>
                <th className="py-3 px-4 text-right">ROC-AUC</th>
                <th className="py-3 px-4 text-right">Log Loss</th>
                <th className="py-3 px-6 text-right">Train Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {modelIds.map((id) => {
                const m = suite.evaluations[id];
                const isBest = id === suite.bestModelId;
                return (
                  <tr
                    key={id}
                    className={isBest ? 'bg-[#F0FDFA]/50 hover:bg-[#F0FDFA]' : 'hover:bg-[#F8FAFC]'}
                  >
                    <td className="py-4 px-6">
                      <div className="font-semibold text-[#0F172A]">
                        {m.name}
                        {isBest && (
                          <span className="ml-2 text-xs font-medium text-[#0F766E]">
                            · Best Selected
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-[#64748B] font-mono mt-0.5">
                        {m.hyperparameters}
                      </div>
                    </td>
                    <td className="py-4 px-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {formatPercent(m.accuracy)}
                    </td>
                    <td className="py-4 px-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {formatPercent(m.precision)}
                    </td>
                    <td className="py-4 px-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {formatPercent(m.recall)}
                    </td>
                    <td className="py-4 px-4 text-right font-mono tabular-nums font-semibold text-[#0F766E]">
                      {formatPercent(m.f1Score)}
                    </td>
                    <td className="py-4 px-4 text-right font-mono tabular-nums font-semibold text-[#0F172A]">
                      {formatPercent(m.rocAuc)}
                    </td>
                    <td className="py-4 px-4 text-right font-mono tabular-nums text-[#64748B]">
                      {m.logLoss.toFixed(3)}
                    </td>
                    <td className="py-4 px-6 text-right font-mono tabular-nums text-[#64748B]">
                      {m.trainDurationMs} ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* ROC Curve + Feature Importance */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-6 bg-white border border-[#E4E7EC] rounded-xl p-6">
          <h2 className="text-base font-semibold text-[#0F172A]">ROC Curve Comparison</h2>
          <p className="text-xs text-[#64748B] mt-1 mb-4">
            True Positive Rate vs False Positive Rate (closer to top-left is better)
          </p>
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fill: '#64748B', fontSize: 11 }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -2, fontSize: 11, fill: '#64748B' }}
                />
                <YAxis
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fill: '#64748B', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 12 }}
                  formatter={(val) => [`${val}%`, '']}
                  labelFormatter={(label) => `FPR: ${label}%`}
                />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 6 }} />
                <Line
                  type="monotone"
                  dataKey="Logistic Reg."
                  stroke="#0F766E"
                  strokeWidth={2.2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="Random Forest"
                  stroke="#0F172A"
                  strokeWidth={2.2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="Decision Tree"
                  stroke="#BE123C"
                  strokeWidth={1.8}
                  dot={false}
                />
                <Line
                  type="linear"
                  dataKey="Baseline"
                  stroke="#94A3B8"
                  strokeDasharray="4 4"
                  strokeWidth={1.2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 bg-white border border-[#E4E7EC] rounded-xl p-6">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-base font-semibold text-[#0F172A]">Top Feature Importance</h2>
              <p className="text-xs text-[#64748B] mt-0.5">
                {importanceModel === 'logistic_regression'
                  ? 'Rose pushes toward Churn · Teal pushes toward Retention'
                  : 'Normalized Gini impurity reduction across splits'}
              </p>
            </div>
            <select
              value={importanceModel}
              onChange={(e) => setImportanceModel(e.target.value as ModelId)}
              aria-label="Select model for feature importance"
              className="px-2.5 py-1.5 text-xs font-medium bg-white border border-[#CBD5E1] rounded-lg text-[#0F172A]"
            >
              <option value="logistic_regression">Logistic Regression</option>
              <option value="decision_tree">Decision Tree</option>
              <option value="random_forest">Random Forest</option>
            </select>
          </div>
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={featureData}
                layout="vertical"
                margin={{ top: 0, right: 20, left: 6, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis
                  type="number"
                  unit="%"
                  tick={{ fill: '#64748B', fontSize: 11 }}
                  axisLine={{ stroke: '#CBD5E1' }}
                  tickLine={false}
                />
                <YAxis
                  dataKey="label"
                  type="category"
                  width={158}
                  tick={{ fill: '#334155', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 12 }}
                  formatter={(v) => [`${v}%`, 'Relative weight']}
                />
                <Bar dataKey="pct" radius={[0, 4, 4, 0]} maxBarSize={20}>
                  {featureData.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={
                        entry.direction === 'churn'
                          ? '#BE123C'
                          : entry.direction === 'retain'
                            ? '#0F766E'
                            : '#334155'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Algorithm Explanations & Zero-Leakage Pipeline */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {modelIds.map((id) => {
          const m = suite.evaluations[id];
          return (
            <div key={id} className="bg-white border border-[#E4E7EC] rounded-xl p-6 space-y-2.5">
              <h3 className="text-base font-semibold text-[#0F172A]">{m.name}</h3>
              <p className="text-sm leading-relaxed text-[#475569]">{m.description}</p>
              <p className="text-xs text-[#64748B] pt-2 border-t border-[#F1F5F9]">
                <strong className="text-[#0F172A]">Best for:</strong> {m.bestFor}
              </p>
            </div>
          );
        })}
      </section>

      <section className="bg-white border border-[#E4E7EC] rounded-xl p-6 space-y-4">
        <h2 className="text-base font-semibold text-[#0F172A]">
          How the Prediction System Avoids Data Leakage
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-sm">
          {[
            {
              step: '01. Stratified Split',
              text: 'Data is divided into training and testing subsets first, preserving the exact churn ratio (~26.5%) in both.',
            },
            {
              step: '02. Train-Only Imputation',
              text: 'The median for missing TotalCharges rows is calculated exclusively from the training fold—never the test set.',
            },
            {
              step: '03. Feature Scaling & Encoding',
              text: 'StandardScaler mean/std and OneHotEncoder mappings are fitted on training records and reused unchanged at inference.',
            },
            {
              step: '04. Shared Joblib Pipeline',
              text: 'In the downloadable Python project, preprocessing and the classifier live inside one Pipeline saved via joblib.',
            },
          ].map((item) => (
            <div key={item.step} className="space-y-1.5">
              <p className="font-semibold text-[#0F766E] text-xs">{item.step}</p>
              <p className="text-xs leading-relaxed text-[#475569]">{item.text}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
