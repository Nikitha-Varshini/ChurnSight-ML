import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RotateCcw } from 'lucide-react';
import { computePearsonCorrelation, formatPercent } from '../ml/dataset';
import { TrainedSuite } from '../ml/models';
import { CustomerRecord, ModelId } from '../ml/types';

interface AnalyticsPageProps {
  records: CustomerRecord[];
  suite: TrainedSuite;
}

export function AnalyticsPage({ records, suite }: AnalyticsPageProps) {
  const [contractFilter, setContractFilter] = useState<string>('All');
  const [internetFilter, setInternetFilter] = useState<string>('All');
  const [paymentFilter, setPaymentFilter] = useState<string>('All');
  const [seniorFilter, setSeniorFilter] = useState<string>('All');
  const [cmModelId, setCmModelId] = useState<ModelId>(suite.bestModelId);

  const filtered = useMemo(() => {
    return records.filter((r) => {
      if (contractFilter !== 'All' && r.Contract !== contractFilter) return false;
      if (internetFilter !== 'All' && r.InternetService !== internetFilter) return false;
      if (paymentFilter !== 'All' && r.PaymentMethod !== paymentFilter) return false;
      if (seniorFilter === 'Yes' && r.SeniorCitizen !== 1) return false;
      if (seniorFilter === 'No' && r.SeniorCitizen !== 0) return false;
      return true;
    });
  }, [records, contractFilter, internetFilter, paymentFilter, seniorFilter]);

  const filteredChurnCount = filtered.filter((r) => r.Churn === 'Yes').length;
  const filteredChurnRate = filtered.length ? filteredChurnCount / filtered.length : 0;

  // Monthly charges binned histogram
  const chargesBins = useMemo(() => {
    const bins = [
      { label: '$18–35', min: 0, max: 35 },
      { label: '$35–55', min: 35, max: 55 },
      { label: '$55–75', min: 55, max: 75 },
      { label: '$75–95', min: 75, max: 95 },
      { label: '$95+', min: 95, max: 500 },
    ];
    return bins.map((b) => {
      const subset = filtered.filter(
        (r) => r.MonthlyCharges >= b.min && r.MonthlyCharges < b.max
      );
      const churned = subset.filter((r) => r.Churn === 'Yes').length;
      return {
        range: b.label,
        Retained: subset.length - churned,
        Churned: churned,
      };
    });
  }, [filtered]);

  // Tenure cohort churn rate
  const tenureBins = useMemo(() => {
    const bins = [
      { label: '0–6 mo', min: 0, max: 6 },
      { label: '7–12 mo', min: 7, max: 12 },
      { label: '13–24 mo', min: 13, max: 24 },
      { label: '25–48 mo', min: 25, max: 48 },
      { label: '49–72 mo', min: 49, max: 72 },
    ];
    return bins.map((b) => {
      const subset = filtered.filter((r) => r.tenure >= b.min && r.tenure <= b.max);
      const churned = subset.filter((r) => r.Churn === 'Yes').length;
      return {
        cohort: b.label,
        churnRate: subset.length ? Number(((churned / subset.length) * 100).toFixed(1)) : 0,
        Retained: subset.length - churned,
        Churned: churned,
      };
    });
  }, [filtered]);

  // Payment method churn rate
  const paymentRates = useMemo(() => {
    const methods = [
      'Electronic check',
      'Mailed check',
      'Bank transfer (automatic)',
      'Credit card (automatic)',
    ];
    return methods.map((m) => {
      const subset = filtered.filter((r) => r.PaymentMethod === m);
      const churned = subset.filter((r) => r.Churn === 'Yes').length;
      return {
        method: m.replace(' (automatic)', ' (auto)'),
        churnRate: subset.length ? Number(((churned / subset.length) * 100).toFixed(1)) : 0,
        count: subset.length,
      };
    });
  }, [filtered]);

  // Correlation matrix computed live on filtered records
  const corrMatrix = useMemo(() => {
    if (filtered.length < 3) return [];
    const cols: Array<{ key: string; label: string; values: number[] }> = [
      { key: 'senior', label: 'Senior', values: filtered.map((r) => r.SeniorCitizen) },
      { key: 'tenure', label: 'Tenure', values: filtered.map((r) => r.tenure) },
      { key: 'monthly', label: 'Monthly $', values: filtered.map((r) => r.MonthlyCharges) },
      {
        key: 'total',
        label: 'Total $',
        values: filtered.map((r) => r.TotalCharges ?? suite.preprocessor.totalChargesMedian),
      },
      {
        key: 'churn',
        label: 'Churn',
        values: filtered.map((r) => (r.Churn === 'Yes' ? 1 : 0)),
      },
    ];
    return cols.map((row) => ({
      label: row.label,
      cells: cols.map((col) => ({
        colLabel: col.label,
        r: computePearsonCorrelation(row.values, col.values),
      })),
    }));
  }, [filtered, suite.preprocessor.totalChargesMedian]);

  // Model comparison chart data
  const comparisonData = useMemo(() => {
    return (['logistic_regression', 'decision_tree', 'random_forest'] as ModelId[]).map(
      (id) => {
        const m = suite.evaluations[id];
        return {
          model: m.shortName,
          Accuracy: Number((m.accuracy * 100).toFixed(1)),
          Precision: Number((m.precision * 100).toFixed(1)),
          Recall: Number((m.recall * 100).toFixed(1)),
          'F1-Score': Number((m.f1Score * 100).toFixed(1)),
          'ROC-AUC': Number((m.rocAuc * 100).toFixed(1)),
        };
      }
    );
  }, [suite]);

  const activeEval = suite.evaluations[cmModelId];
  const cm = activeEval.confusionMatrix;
  const cmMax = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);

  const cellBg = (val: number, isCorrect: boolean) => {
    const intensity = Math.max(0.12, val / cmMax);
    if (isCorrect) {
      return `rgba(15, 118, 110, ${(intensity * 0.85).toFixed(2)})`;
    }
    return `rgba(190, 18, 60, ${(intensity * 0.72).toFixed(2)})`;
  };

  const resetFilters = () => {
    setContractFilter('All');
    setInternetFilter('All');
    setPaymentFilter('All');
    setSeniorFilter('All');
  };

  const hasFilters =
    contractFilter !== 'All' ||
    internetFilter !== 'All' ||
    paymentFilter !== 'All' ||
    seniorFilter !== 'All';

  const selectClass =
    'px-3 py-2 text-xs font-medium bg-white border border-[#CBD5E1] rounded-lg text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-[#0F766E]/25 focus:border-[#0F766E]';

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-[#E4E7EC]">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">
            Exploratory Analytics & Model Evaluation
          </h1>
          <p className="text-sm text-[#475569]">
            Filter the dataset dynamically to uncover churn patterns across tenure, pricing, and payment methods, then inspect held-out test metrics.
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-[#475569] shrink-0">
          {filtered.length.toLocaleString()} / {records.length.toLocaleString()} records ·{' '}
          <span className="font-semibold text-[#BE123C]">
            {formatPercent(filteredChurnRate)} churn
          </span>
        </div>
      </div>

      {/* Interactive Filter Toolbar */}
      <div className="bg-white border border-[#E4E7EC] rounded-xl p-4 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2">
          <label htmlFor="f-contract" className="text-xs font-medium text-[#64748B]">
            Contract
          </label>
          <select
            id="f-contract"
            value={contractFilter}
            onChange={(e) => setContractFilter(e.target.value)}
            className={selectClass}
          >
            <option value="All">All contracts</option>
            <option value="Month-to-month">Month-to-month</option>
            <option value="One year">One year</option>
            <option value="Two year">Two year</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="f-net" className="text-xs font-medium text-[#64748B]">
            Internet
          </label>
          <select
            id="f-net"
            value={internetFilter}
            onChange={(e) => setInternetFilter(e.target.value)}
            className={selectClass}
          >
            <option value="All">All tiers</option>
            <option value="Fiber optic">Fiber optic</option>
            <option value="DSL">DSL</option>
            <option value="No">Phone only</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="f-pay" className="text-xs font-medium text-[#64748B]">
            Payment
          </label>
          <select
            id="f-pay"
            value={paymentFilter}
            onChange={(e) => setPaymentFilter(e.target.value)}
            className={selectClass}
          >
            <option value="All">All methods</option>
            <option value="Electronic check">Electronic check</option>
            <option value="Mailed check">Mailed check</option>
            <option value="Bank transfer (automatic)">Bank transfer (auto)</option>
            <option value="Credit card (automatic)">Credit card (auto)</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="f-senior" className="text-xs font-medium text-[#64748B]">
            Senior
          </label>
          <select
            id="f-senior"
            value={seniorFilter}
            onChange={(e) => setSeniorFilter(e.target.value)}
            className={selectClass}
          >
            <option value="All">All ages</option>
            <option value="Yes">Senior citizen</option>
            <option value="No">Non-senior</option>
          </select>
        </div>

        {hasFilters && (
          <button
            onClick={resetFilters}
            className="ml-auto inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F766E] hover:bg-[#F0FDFA] rounded-lg transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Clear Filters
          </button>
        )}
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white border border-[#E4E7EC] rounded-xl p-12 text-center space-y-3">
          <p className="text-base font-semibold text-[#0F172A]">
            No customer records match this filter combination
          </p>
          <p className="text-sm text-[#64748B]">
            Try broadening your contract, internet, or payment selection.
          </p>
          <button
            onClick={resetFilters}
            className="px-4 py-2 text-sm font-medium text-white bg-[#0F766E] rounded-lg hover:bg-[#0D625C] cursor-pointer"
          >
            Reset All Filters
          </button>
        </div>
      ) : (
        <>
          {/* Charts Row 1: Monthly Charges & Tenure Cohorts */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
            <div className="bg-white border border-[#E4E7EC] rounded-xl p-6">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Monthly Charges Distribution
              </h2>
              <p className="text-xs text-[#64748B] mt-1 mb-4">
                Higher monthly fee tiers exhibit disproportionately more churned accounts
              </p>
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chargesBins} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="range" tick={{ fill: '#475569', fontSize: 12 }} axisLine={{ stroke: '#CBD5E1' }} tickLine={false} />
                    <YAxis tick={{ fill: '#64748B', fontSize: 12 }} axisLine={false} tickLine={false} />
                    <Tooltip
                      cursor={{ fill: '#F1F5F9' }}
                      contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 13 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Retained" stackId="a" fill="#0F766E" maxBarSize={52} />
                    <Bar dataKey="Churned" stackId="a" fill="#BE123C" radius={[4, 4, 0, 0]} maxBarSize={52} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-white border border-[#E4E7EC] rounded-xl p-6">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Churn Rate by Customer Tenure
              </h2>
              <p className="text-xs text-[#64748B] mt-1 mb-4">
                Percentage of subscribers leaving within each tenure cohort
              </p>
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={tenureBins} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="cohort" tick={{ fill: '#475569', fontSize: 12 }} axisLine={{ stroke: '#CBD5E1' }} tickLine={false} />
                    <YAxis
                      unit="%"
                      tick={{ fill: '#64748B', fontSize: 12 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: '#F1F5F9' }}
                      contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 13 }}
                      formatter={(value) => [`${value}%`, 'Churn Rate']}
                    />
                    <Bar dataKey="churnRate" fill="#BE123C" radius={[4, 4, 0, 0]} maxBarSize={48} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Charts Row 2: Payment Method & Live Correlation Matrix */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-6 bg-white border border-[#E4E7EC] rounded-xl p-6">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Churn Rate by Payment Method
              </h2>
              <p className="text-xs text-[#64748B] mt-1 mb-4">
                Comparing manual payment options against automatic billing
              </p>
              <div className="h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={paymentRates}
                    layout="vertical"
                    margin={{ top: 4, right: 24, left: 8, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                    <XAxis
                      type="number"
                      unit="%"
                      tick={{ fill: '#64748B', fontSize: 12 }}
                      axisLine={{ stroke: '#CBD5E1' }}
                      tickLine={false}
                    />
                    <YAxis
                      dataKey="method"
                      type="category"
                      width={136}
                      tick={{ fill: '#334155', fontSize: 11.5 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: '#F1F5F9' }}
                      contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 13 }}
                      formatter={(val) => [`${val}%`, 'Churn Rate']}
                    />
                    <Bar dataKey="churnRate" fill="#0F766E" radius={[0, 4, 4, 0]} maxBarSize={28} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lg:col-span-6 bg-white border border-[#E4E7EC] rounded-xl p-6">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Numeric Feature Correlation Matrix
              </h2>
              <p className="text-xs text-[#64748B] mt-1 mb-4">
                Live Pearson r across filtered records (+1 positive, -1 inverse)
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr>
                      <th className="py-2 pr-2 text-left text-[#64748B] font-medium">Feature</th>
                      {corrMatrix.map((c) => (
                        <th key={c.label} className="py-2 px-1.5 text-center text-[#64748B] font-medium">
                          {c.label}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {corrMatrix.map((row) => (
                      <tr key={row.label}>
                        <td className="py-2 pr-2 font-medium text-[#334155] whitespace-nowrap">
                          {row.label}
                        </td>
                        {row.cells.map((cell) => {
                          const abs = Math.abs(cell.r);
                          const bg =
                            cell.r >= 0
                              ? `rgba(190, 18, 60, ${(abs * 0.45).toFixed(2)})`
                              : `rgba(15, 118, 110, ${(abs * 0.45).toFixed(2)})`;
                          const textLight = abs > 0.7;
                          return (
                            <td
                              key={cell.colLabel}
                              style={{ backgroundColor: bg }}
                              className={`py-2.5 px-1.5 text-center font-mono tabular-nums border border-white rounded ${
                                textLight ? 'text-white font-semibold' : 'text-[#0F172A]'
                              }`}
                            >
                              {cell.r.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] text-[#64748B] mt-3">
                Note: Negative correlation with Churn (teal) means higher values are linked to staying longer (e.g., tenure).
              </p>
            </div>
          </section>
        </>
      )}

      {/* Model Performance Comparison & Interactive Confusion Matrix */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch pt-2">
        <div className="lg:col-span-7 bg-white border border-[#E4E7EC] rounded-xl p-6">
          <h2 className="text-base font-semibold text-[#0F172A]">
            Model Evaluation Comparison (Held-Out Test Set)
          </h2>
          <p className="text-xs text-[#64748B] mt-1 mb-4">
            Real scores on {activeEval.testSamples.toLocaleString()} unseen customers ({Math.round(suite.testRatio * 100)}% stratified split)
          </p>
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="model" tick={{ fill: '#475569', fontSize: 12 }} axisLine={{ stroke: '#CBD5E1' }} tickLine={false} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fill: '#64748B', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  cursor={{ fill: '#F1F5F9' }}
                  contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 13 }}
                  formatter={(v) => [`${v}%`, '']}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Accuracy" fill="#0F172A" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Precision" fill="#334155" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Recall" fill="#BE123C" radius={[3, 3, 0, 0]} />
                <Bar dataKey="F1-Score" fill="#0F766E" radius={[3, 3, 0, 0]} />
                <Bar dataKey="ROC-AUC" fill="#64748B" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-[#E4E7EC] rounded-xl p-6 flex flex-col justify-between gap-4">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-[#0F172A]">Confusion Matrix</h2>
              <select
                value={cmModelId}
                onChange={(e) => setCmModelId(e.target.value as ModelId)}
                aria-label="Select model for confusion matrix"
                className={selectClass}
              >
                <option value="logistic_regression">Logistic Regression</option>
                <option value="decision_tree">Decision Tree</option>
                <option value="random_forest">Random Forest</option>
              </select>
            </div>

            <div className="grid grid-cols-3 gap-2 text-center text-xs">
              <div />
              <div className="font-medium text-[#64748B] pb-1">Pred: Stay</div>
              <div className="font-medium text-[#64748B] pb-1">Pred: Churn</div>

              <div className="flex items-center justify-end pr-2 font-medium text-[#64748B]">
                Actual: Stay
              </div>
              <div
                style={{ backgroundColor: cellBg(cm.tn, true) }}
                className="rounded-lg p-4 border border-[#E2E8F0]"
              >
                <p className={`text-xl font-bold font-mono tabular-nums ${cm.tn / cmMax > 0.55 ? 'text-white' : 'text-[#0F172A]'}`}>
                  {cm.tn}
                </p>
                <p className={`text-[11px] mt-0.5 ${cm.tn / cmMax > 0.55 ? 'text-white/90' : 'text-[#475569]'}`}>
                  True Negative
                </p>
              </div>
              <div
                style={{ backgroundColor: cellBg(cm.fp, false) }}
                className="rounded-lg p-4 border border-[#E2E8F0]"
              >
                <p className={`text-xl font-bold font-mono tabular-nums ${cm.fp / cmMax > 0.55 ? 'text-white' : 'text-[#0F172A]'}`}>
                  {cm.fp}
                </p>
                <p className={`text-[11px] mt-0.5 ${cm.fp / cmMax > 0.55 ? 'text-white/90' : 'text-[#475569]'}`}>
                  False Positive
                </p>
              </div>

              <div className="flex items-center justify-end pr-2 font-medium text-[#64748B]">
                Actual: Churn
              </div>
              <div
                style={{ backgroundColor: cellBg(cm.fn, false) }}
                className="rounded-lg p-4 border border-[#E2E8F0]"
              >
                <p className={`text-xl font-bold font-mono tabular-nums ${cm.fn / cmMax > 0.55 ? 'text-white' : 'text-[#0F172A]'}`}>
                  {cm.fn}
                </p>
                <p className={`text-[11px] mt-0.5 ${cm.fn / cmMax > 0.55 ? 'text-white/90' : 'text-[#475569]'}`}>
                  False Negative
                </p>
              </div>
              <div
                style={{ backgroundColor: cellBg(cm.tp, true) }}
                className="rounded-lg p-4 border border-[#E2E8F0]"
              >
                <p className={`text-xl font-bold font-mono tabular-nums ${cm.tp / cmMax > 0.55 ? 'text-white' : 'text-[#0F172A]'}`}>
                  {cm.tp}
                </p>
                <p className={`text-[11px] mt-0.5 ${cm.tp / cmMax > 0.55 ? 'text-white/90' : 'text-[#475569]'}`}>
                  True Positive
                </p>
              </div>
            </div>
          </div>

          <p className="text-xs leading-relaxed text-[#475569] bg-[#F8FAFC] border border-[#E4E7EC] rounded-lg p-3.5">
            <strong>Plain-English reading:</strong> {activeEval.name} correctly caught{' '}
            <strong className="text-[#0F172A]">{cm.tp}</strong> leaving customers and correctly kept{' '}
            <strong className="text-[#0F172A]">{cm.tn}</strong> loyal customers. It missed{' '}
            <strong className="text-[#BE123C]">{cm.fn}</strong> actual churners (false negatives) and flagged{' '}
            <strong className="text-[#B45309]">{cm.fp}</strong> loyal customers unnecessarily (false positives).
          </p>
        </div>
      </section>
    </div>
  );
}
