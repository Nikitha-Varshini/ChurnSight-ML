import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, RotateCcw } from 'lucide-react';
import { normalizeCustomerInput, SAMPLE_CUSTOMER_PROFILES } from '../ml/dataset';
import { TrainedSuite } from '../ml/models';
import { CustomerInput, ModelId, PredictionResult } from '../ml/types';

interface PredictPageProps {
  suite: TrainedSuite;
}

const DEFAULT_CUSTOMER: CustomerInput = SAMPLE_CUSTOMER_PROFILES[0].input;

function ProbabilityGauge({ probability }: { probability: number }) {
  const pct = Math.min(100, Math.max(0, probability * 100));
  const strokeColor =
    probability >= 0.65 ? '#BE123C' : probability >= 0.35 ? '#B45309' : '#0F766E';

  const radius = 84;
  const cx = 110;
  const cy = 104;
  const circumference = Math.PI * radius;
  const dashOffset = circumference - (pct / 100) * circumference;

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 220 124" className="w-full max-w-[240px]" aria-label={`Churn probability ${pct.toFixed(1)} percent`}>
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="#E2E8F0"
          strokeWidth="16"
          strokeLinecap="round"
        />
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={strokeColor}
          strokeWidth="16"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dashoffset 220ms cubic-bezier(0.16, 1, 0.3, 1)' }}
        />
        <text
          x={cx}
          y={cy - 14}
          textAnchor="middle"
          className="font-mono font-bold fill-[#0F172A]"
          fontSize="32"
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x={cx}
          y={cy + 8}
          textAnchor="middle"
          className="fill-[#64748B]"
          fontSize="12"
        >
          Churn Probability
        </text>
      </svg>
    </div>
  );
}

export function PredictPage({ suite }: PredictPageProps) {
  const [form, setForm] = useState<CustomerInput>(DEFAULT_CUSTOMER);
  const [selectedModel, setSelectedModel] = useState<ModelId>(suite.bestModelId);
  const [result, setResult] = useState<PredictionResult>(() =>
    suite.predictCustomer(DEFAULT_CUSTOMER, suite.bestModelId)
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    setResult(suite.predictCustomer(form, selectedModel));
    // Only refresh when suite or active model changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [suite, selectedModel]);

  const updateField = <K extends keyof CustomerInput>(key: K, value: CustomerInput[K]) => {
    setForm((prev) => {
      const updated = normalizeCustomerInput({ ...prev, [key]: value });
      return updated;
    });
    setErrorMsg(null);
  };

  const applyPreset = (input: CustomerInput) => {
    const normalized = normalizeCustomerInput(input);
    setForm(normalized);
    setResult(suite.predictCustomer(normalized, selectedModel));
    setErrorMsg(null);
  };

  const handlePredict = (e: React.FormEvent) => {
    e.preventDefault();
    if (form.tenure < 0 || form.tenure > 120) {
      setErrorMsg('Please enter a valid tenure between 0 and 120 months.');
      return;
    }
    if (form.MonthlyCharges <= 0 || form.MonthlyCharges > 500) {
      setErrorMsg('Please enter monthly charges between $0.01 and $500.00.');
      return;
    }
    if (form.TotalCharges < 0) {
      setErrorMsg('Total charges cannot be negative.');
      return;
    }
    setErrorMsg(null);
    setResult(suite.predictCustomer(form, selectedModel));
  };

  const noInternet = form.InternetService === 'No';
  const noPhone = form.PhoneService === 'No';

  const selectClass =
    'w-full px-3 py-2 text-sm bg-white border border-[#CBD5E1] rounded-lg text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-[#0F766E]/25 focus:border-[#0F766E] disabled:bg-[#F1F5F9] disabled:text-[#64748B]';
  const labelClass = 'block text-xs font-medium text-[#475569] mb-1.5';

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-[#E4E7EC]">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">
            Customer Churn Prediction
          </h1>
          <p className="text-sm text-[#475569]">
            Complete all customer attributes below and click Predict Churn to evaluate risk using the exact same preprocessing pipeline used in training.
          </p>
        </div>

        {/* Active Model Segmented Switch */}
        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/70 rounded-lg shrink-0 self-start">
          {(['logistic_regression', 'decision_tree', 'random_forest'] as ModelId[]).map(
            (id) => (
              <button
                key={id}
                type="button"
                onClick={() => setSelectedModel(id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedModel === id
                    ? 'bg-white text-[#0F172A] shadow-sm'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                {suite.evaluations[id].shortName}
              </button>
            )
          )}
        </div>
      </div>

      {/* Quick Sample Profiles */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-[#64748B] mr-1">Load sample profile:</span>
        {SAMPLE_CUSTOMER_PROFILES.map((profile) => (
          <button
            key={profile.id}
            type="button"
            onClick={() => applyPreset(profile.input)}
            className="px-3 py-1.5 text-xs font-medium bg-white border border-[#E4E7EC] hover:border-[#0F766E] hover:text-[#0F766E] text-[#334155] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {profile.title}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Input Form */}
        <form
          onSubmit={handlePredict}
          className="xl:col-span-7 bg-white border border-[#E4E7EC] rounded-xl p-6 space-y-6"
        >
          {/* Section 1: Demographics */}
          <div className="space-y-4">
            <h2 className="text-sm font-semibold text-[#0F172A] pb-2 border-b border-[#F1F5F9]">
              01. Customer Demographics
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div>
                <label className={labelClass} htmlFor="gender">
                  Gender
                </label>
                <select
                  id="gender"
                  value={form.gender}
                  onChange={(e) => updateField('gender', e.target.value as CustomerInput['gender'])}
                  className={selectClass}
                >
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                </select>
              </div>
              <div>
                <label className={labelClass} htmlFor="senior">
                  Senior Citizen
                </label>
                <select
                  id="senior"
                  value={String(form.SeniorCitizen)}
                  onChange={(e) => updateField('SeniorCitizen', Number(e.target.value) as 0 | 1)}
                  className={selectClass}
                >
                  <option value="0">No</option>
                  <option value="1">Yes</option>
                </select>
              </div>
              <div>
                <label className={labelClass} htmlFor="partner">
                  Partner
                </label>
                <select
                  id="partner"
                  value={form.Partner}
                  onChange={(e) => updateField('Partner', e.target.value as 'Yes' | 'No')}
                  className={selectClass}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>
              <div>
                <label className={labelClass} htmlFor="dependents">
                  Dependents
                </label>
                <select
                  id="dependents"
                  value={form.Dependents}
                  onChange={(e) => updateField('Dependents', e.target.value as 'Yes' | 'No')}
                  className={selectClass}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>
            </div>
          </div>

          {/* Section 2: Subscribed Services */}
          <div className="space-y-4">
            <h2 className="text-sm font-semibold text-[#0F172A] pb-2 border-b border-[#F1F5F9]">
              02. Subscribed Services
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              <div>
                <label className={labelClass} htmlFor="phone">
                  Phone Service
                </label>
                <select
                  id="phone"
                  value={form.PhoneService}
                  onChange={(e) => updateField('PhoneService', e.target.value as 'Yes' | 'No')}
                  className={selectClass}
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>
              <div>
                <label className={labelClass} htmlFor="multi">
                  Multiple Lines
                </label>
                <select
                  id="multi"
                  value={form.MultipleLines}
                  disabled={noPhone}
                  onChange={(e) =>
                    updateField('MultipleLines', e.target.value as CustomerInput['MultipleLines'])
                  }
                  className={selectClass}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  {noPhone && <option value="No phone service">No phone service</option>}
                </select>
              </div>
              <div>
                <label className={labelClass} htmlFor="internet">
                  Internet Service
                </label>
                <select
                  id="internet"
                  value={form.InternetService}
                  onChange={(e) =>
                    updateField('InternetService', e.target.value as CustomerInput['InternetService'])
                  }
                  className={selectClass}
                >
                  <option value="Fiber optic">Fiber optic</option>
                  <option value="DSL">DSL</option>
                  <option value="No">No</option>
                </select>
              </div>

              {(
                [
                  { id: 'sec', key: 'OnlineSecurity', label: 'Online Security' },
                  { id: 'bak', key: 'OnlineBackup', label: 'Online Backup' },
                  { id: 'dev', key: 'DeviceProtection', label: 'Device Protection' },
                  { id: 'tech', key: 'TechSupport', label: 'Tech Support' },
                  { id: 'tv', key: 'StreamingTV', label: 'Streaming TV' },
                  { id: 'mov', key: 'StreamingMovies', label: 'Streaming Movies' },
                ] as const
              ).map((field) => (
                <div key={field.key}>
                  <label className={labelClass} htmlFor={field.id}>
                    {field.label}
                  </label>
                  <select
                    id={field.id}
                    value={form[field.key]}
                    disabled={noInternet}
                    onChange={(e) =>
                      updateField(field.key, e.target.value as CustomerInput['OnlineSecurity'])
                    }
                    className={selectClass}
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                    {noInternet && (
                      <option value="No internet service">No internet service</option>
                    )}
                  </select>
                </div>
              ))}
            </div>
          </div>

          {/* Section 3: Account & Billing */}
          <div className="space-y-4">
            <h2 className="text-sm font-semibold text-[#0F172A] pb-2 border-b border-[#F1F5F9]">
              03. Account & Billing Information
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              <div className="sm:col-span-2 lg:col-span-1">
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-medium text-[#475569]" htmlFor="tenure">
                    Tenure (Months)
                  </label>
                  <span className="text-xs font-mono font-semibold tabular-nums text-[#0F172A]">
                    {form.tenure} mo
                  </span>
                </div>
                <input
                  id="tenure"
                  type="range"
                  min={0}
                  max={72}
                  value={form.tenure}
                  onChange={(e) => updateField('tenure', Number(e.target.value))}
                  className="w-full accent-[#0F766E] mt-2 cursor-pointer"
                />
              </div>

              <div>
                <label className={labelClass} htmlFor="contract">
                  Contract Type
                </label>
                <select
                  id="contract"
                  value={form.Contract}
                  onChange={(e) =>
                    updateField('Contract', e.target.value as CustomerInput['Contract'])
                  }
                  className={selectClass}
                >
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </div>

              <div>
                <label className={labelClass} htmlFor="paperless">
                  Paperless Billing
                </label>
                <select
                  id="paperless"
                  value={form.PaperlessBilling}
                  onChange={(e) =>
                    updateField('PaperlessBilling', e.target.value as 'Yes' | 'No')
                  }
                  className={selectClass}
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>

              <div>
                <label className={labelClass} htmlFor="payment">
                  Payment Method
                </label>
                <select
                  id="payment"
                  value={form.PaymentMethod}
                  onChange={(e) =>
                    updateField('PaymentMethod', e.target.value as CustomerInput['PaymentMethod'])
                  }
                  className={selectClass}
                >
                  <option value="Electronic check">Electronic check</option>
                  <option value="Mailed check">Mailed check</option>
                  <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>
              </div>

              <div>
                <label className={labelClass} htmlFor="monthly">
                  Monthly Charges ($)
                </label>
                <input
                  id="monthly"
                  type="number"
                  step="0.05"
                  min={0}
                  max={250}
                  value={form.MonthlyCharges}
                  onChange={(e) => updateField('MonthlyCharges', Number(e.target.value))}
                  className={`${selectClass} font-mono tabular-nums`}
                />
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-medium text-[#475569]" htmlFor="total">
                    Total Charges ($)
                  </label>
                  <button
                    type="button"
                    onClick={() =>
                      updateField(
                        'TotalCharges',
                        Number((form.tenure * form.MonthlyCharges).toFixed(2))
                      )
                    }
                    className="text-[11px] font-medium text-[#0F766E] hover:underline cursor-pointer"
                  >
                    Auto-calc
                  </button>
                </div>
                <input
                  id="total"
                  type="number"
                  step="0.5"
                  min={0}
                  max={15000}
                  value={form.TotalCharges}
                  onChange={(e) => updateField('TotalCharges', Number(e.target.value))}
                  className={`${selectClass} font-mono tabular-nums`}
                />
              </div>
            </div>
          </div>

          {errorMsg && (
            <p className="text-sm text-[#BE123C] bg-[#FFF1F2] border border-[#FECDD3] rounded-lg px-4 py-2.5">
              {errorMsg}
            </p>
          )}

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              type="submit"
              className="px-6 py-2.5 text-sm font-semibold text-white bg-[#0F766E] hover:bg-[#0D625C] rounded-lg transition-colors cursor-pointer"
            >
              Predict Churn
            </button>
            <button
              type="button"
              onClick={() => applyPreset(DEFAULT_CUSTOMER)}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 text-sm font-medium text-[#475569] hover:text-[#0F172A] hover:bg-[#F1F5F9] rounded-lg transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Form
            </button>
          </div>
        </form>

        {/* Right: Results Panel */}
        <div className="xl:col-span-5 space-y-6">
          <div className="bg-white border border-[#E4E7EC] rounded-xl p-6 space-y-5">
            <div className="flex items-center justify-between border-b border-[#F1F5F9] pb-3">
              <h2 className="text-base font-semibold text-[#0F172A]">Prediction Result</h2>
              <span className="text-xs font-medium text-[#64748B]">
                Model: {result.modelName}
              </span>
            </div>

            <ProbabilityGauge probability={result.probability} />

            <div className="text-center space-y-2">
              <div className="inline-flex items-center gap-2 text-base font-semibold">
                {result.riskTier === 'High Risk' ? (
                  <>
                    <AlertTriangle className="w-5 h-5 text-[#BE123C]" />
                    <span className="text-[#BE123C]">{result.riskTier} — Likely to Churn</span>
                  </>
                ) : result.riskTier === 'Moderate Risk' ? (
                  <>
                    <Info className="w-5 h-5 text-[#B45309]" />
                    <span className="text-[#B45309]">
                      {result.riskTier} — Monitor Closely
                    </span>
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="w-5 h-5 text-[#0F766E]" />
                    <span className="text-[#0F766E]">{result.riskTier} — Likely to Stay</span>
                  </>
                )}
              </div>
              <p className="text-sm text-[#475569] leading-relaxed">{result.summary}</p>
            </div>

            {/* All 3 Models Probability Comparison */}
            <div className="pt-4 border-t border-[#F1F5F9] space-y-2.5">
              <p className="text-xs font-medium text-[#64748B]">
                Cross-Model Probability Consensus
              </p>
              {(['logistic_regression', 'decision_tree', 'random_forest'] as ModelId[]).map(
                (id) => {
                  const p = result.modelProbabilities[id] * 100;
                  const active = id === selectedModel;
                  const barColor =
                    p >= 65 ? 'bg-[#BE123C]' : p >= 35 ? 'bg-[#B45309]' : 'bg-[#0F766E]';
                  return (
                    <div key={id} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className={active ? 'font-semibold text-[#0F172A]' : 'text-[#475569]'}>
                          {suite.evaluations[id].name}
                          {active ? ' (active)' : ''}
                        </span>
                        <span className="font-mono tabular-nums text-[#0F172A]">
                          {p.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full bg-[#F1F5F9] rounded-full overflow-hidden">
                        <div
                          className={`h-full ${barColor} rounded-full transition-all duration-200`}
                          style={{ width: `${Math.max(2, p)}%` }}
                        />
                      </div>
                    </div>
                  );
                }
              )}
            </div>
          </div>

          {/* Key Drivers & Retention Recommendations */}
          <div className="bg-white border border-[#E4E7EC] rounded-xl p-6 space-y-5">
            <div className="space-y-3">
              <h3 className="text-sm font-semibold text-[#0F172A]">Recommended Retention Plan</h3>
              <ol className="space-y-2.5 text-sm text-[#334155]">
                {result.recommendations.map((rec, idx) => (
                  <li key={idx} className="flex gap-2.5 leading-relaxed">
                    <span className="font-mono text-xs font-semibold text-[#0F766E] pt-0.5 shrink-0">
                      0{idx + 1}.
                    </span>
                    <span>{rec}</span>
                  </li>
                ))}
              </ol>
            </div>

            <div className="pt-4 border-t border-[#F1F5F9] space-y-3">
              <h3 className="text-sm font-semibold text-[#0F172A]">Key Risk & Protective Factors</h3>
              <ul className="divide-y divide-[#F1F5F9] text-xs">
                {result.drivers.map((driver, idx) => (
                  <li key={idx} className="py-2.5 flex items-start justify-between gap-4">
                    <div className="space-y-0.5">
                      <p className="font-medium text-[#0F172A]">{driver.factor}</p>
                      <p className="text-[#64748B] leading-snug">{driver.detail}</p>
                    </div>
                    <span
                      className={`font-medium shrink-0 ${
                        driver.impact === 'high'
                          ? 'text-[#BE123C]'
                          : driver.impact === 'medium'
                            ? 'text-[#B45309]'
                            : 'text-[#0F766E]'
                      }`}
                    >
                      {driver.impact === 'high'
                        ? 'High risk'
                        : driver.impact === 'medium'
                          ? 'Moderate'
                          : 'Protective'}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
