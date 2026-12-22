import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowUpRight, Search } from 'lucide-react';
import { formatCurrency, formatPercent } from '../ml/dataset';
import { CustomerRecord, DatasetStats, ModelEvaluation } from '../ml/types';

interface OverviewPageProps {
  records: CustomerRecord[];
  stats: DatasetStats;
  bestModel: ModelEvaluation;
  onNavigate: (page: 'overview' | 'predict' | 'analytics' | 'models' | 'project') => void;
}

export function OverviewPage({
  records,
  stats,
  bestModel,
  onNavigate,
}: OverviewPageProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<'all' | 'Yes' | 'No'>('all');

  const churnDistData = useMemo(
    () => [
      {
        name: 'Retained (No)',
        customers: stats.retainedCount,
        share: `${(stats.retentionRate * 100).toFixed(1)}%`,
        color: '#0F766E',
      },
      {
        name: 'Churned (Yes)',
        customers: stats.churnCount,
        share: `${(stats.churnRate * 100).toFixed(1)}%`,
        color: '#BE123C',
      },
    ],
    [stats]
  );

  const contractData = useMemo(() => {
    const groups = ['Month-to-month', 'One year', 'Two year'] as const;
    return groups.map((contract) => {
      const subset = records.filter((r) => r.Contract === contract);
      const churned = subset.filter((r) => r.Churn === 'Yes').length;
      const retained = subset.length - churned;
      return {
        contract,
        Retained: retained,
        Churned: churned,
        churnRate: subset.length ? Number(((churned / subset.length) * 100).toFixed(1)) : 0,
      };
    });
  }, [records]);

  const internetData = useMemo(() => {
    const groups = ['Fiber optic', 'DSL', 'No'] as const;
    return groups.map((net) => {
      const subset = records.filter((r) => r.InternetService === net);
      const churned = subset.filter((r) => r.Churn === 'Yes');
      const revRisk = churned.reduce((s, r) => s + r.MonthlyCharges, 0);
      const rate = subset.length ? (churned.length / subset.length) * 100 : 0;
      return {
        service: net === 'No' ? 'Phone Only' : net,
        customers: subset.length,
        churnRate: rate,
        revenueAtRisk: revRisk,
      };
    });
  }, [records]);

  const previewRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return records
      .filter((r) => {
        if (statusFilter !== 'all' && r.Churn !== statusFilter) return false;
        if (!q) return true;
        return (
          r.customerID.toLowerCase().includes(q) ||
          r.Contract.toLowerCase().includes(q) ||
          r.InternetService.toLowerCase().includes(q) ||
          r.PaymentMethod.toLowerCase().includes(q)
        );
      })
      .slice(0, 8);
  }, [records, searchQuery, statusFilter]);

  return (
    <div className="space-y-8">
      {/* Compact Executive Header */}
      <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-6 border-b border-[#E4E7EC]">
        <div className="max-w-2xl space-y-2">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
            Customer Churn Prediction and Analysis System
          </h1>
          <p className="text-[15px] leading-relaxed text-[#475569]">
            Trained live on the IBM Telco dataset ({stats.totalRows.toLocaleString()} customer
            records) with a zero-leakage preprocessing pipeline. Top evaluated model:{' '}
            <span className="font-semibold text-[#0F172A]">{bestModel.name}</span>{' '}
            <span className="text-[#64748B] font-mono text-[13px] tabular-nums">
              ({formatPercent(bestModel.rocAuc)} ROC-AUC · {formatPercent(bestModel.accuracy)} Acc)
            </span>
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => onNavigate('predict')}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-[#0F766E] hover:bg-[#0D625C] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Predict Customer
            <ArrowUpRight className="w-4 h-4" />
          </button>
          <button
            onClick={() => onNavigate('analytics')}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-[#0F172A] bg-white border border-[#E4E7EC] hover:bg-[#F8FAFC] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Explore Analytics
          </button>
        </div>
      </section>

      {/* 4-Column Flat KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 bg-white border border-[#E4E7EC] rounded-xl divide-y sm:divide-y-0 sm:divide-x divide-[#E4E7EC]">
        <div className="p-6 space-y-1.5">
          <p className="text-xs font-medium text-[#64748B]">Total Customer Records</p>
          <p className="text-3xl font-bold font-mono tabular-nums tracking-tight text-[#0F172A]">
            {stats.totalRows.toLocaleString()}
          </p>
          <p className="text-xs text-[#64748B]">
            {stats.totalColumns} attributes · {stats.avgTenure.toFixed(1)} mo avg tenure
          </p>
        </div>
        <div className="p-6 space-y-1.5">
          <p className="text-xs font-medium text-[#64748B]">Churned Customers</p>
          <div className="flex items-baseline gap-2.5">
            <p className="text-3xl font-bold font-mono tabular-nums tracking-tight text-[#BE123C]">
              {formatPercent(stats.churnRate)}
            </p>
            <span className="text-xs font-mono tabular-nums text-[#64748B]">
              {stats.churnCount.toLocaleString()}
            </span>
          </div>
          <p className="text-xs text-[#64748B]">
            Avg bill {formatCurrency(stats.avgMonthlyChargesChurned)}/mo
          </p>
        </div>
        <div className="p-6 space-y-1.5">
          <p className="text-xs font-medium text-[#64748B]">Retained Customers</p>
          <div className="flex items-baseline gap-2.5">
            <p className="text-3xl font-bold font-mono tabular-nums tracking-tight text-[#0F766E]">
              {formatPercent(stats.retentionRate)}
            </p>
            <span className="text-xs font-mono tabular-nums text-[#64748B]">
              {stats.retainedCount.toLocaleString()}
            </span>
          </div>
          <p className="text-xs text-[#64748B]">
            Avg tenure {stats.avgTenureRetained.toFixed(1)} months
          </p>
        </div>
        <div className="p-6 space-y-1.5">
          <p className="text-xs font-medium text-[#64748B]">Monthly Revenue at Risk</p>
          <p className="text-3xl font-bold font-mono tabular-nums tracking-tight text-[#0F172A]">
            {formatCurrency(stats.monthlyRevenueAtRisk, 0)}
          </p>
          <p className="text-xs text-[#64748B]">
            of {formatCurrency(stats.totalMonthlyRevenue, 0)} monthly total
          </p>
        </div>
      </section>

      {/* Primary Visualization Row */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 bg-white border border-[#E4E7EC] rounded-xl p-6 flex flex-col">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-[#0F172A]">Churn vs Retention Split</h2>
            <p className="text-xs text-[#64748B] mt-1">
              Class balance across the IBM Telco dataset
            </p>
          </div>
          <div className="h-[260px] w-full flex-1">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={churnDistData} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#475569', fontSize: 12 }}
                  axisLine={{ stroke: '#CBD5E1' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: '#F1F5F9' }}
                  contentStyle={{
                    borderRadius: 8,
                    border: '1px solid #E2E8F0',
                    boxShadow: '0 4px 12px rgba(15,23,42,0.06)',
                    fontSize: 13,
                  }}
                  formatter={(value) => [Number(value).toLocaleString(), 'Customers']}
                />
                <Bar dataKey="customers" radius={[6, 6, 0, 0]} maxBarSize={76}>
                  {churnDistData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-[#E4E7EC] rounded-xl p-6 flex flex-col">
          <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[#0F172A]">
                Customer Outcome by Contract Type
              </h2>
              <p className="text-xs text-[#64748B] mt-1">
                Month-to-month plans account for the sharpest churn concentration
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs text-[#64748B] font-mono tabular-nums">
              {contractData.map((c) => (
                <span key={c.contract}>
                  {c.contract.split(' ')[0]}: <strong className="text-[#0F172A]">{c.churnRate}%</strong>
                </span>
              ))}
            </div>
          </div>
          <div className="h-[260px] w-full flex-1">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={contractData} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="contract"
                  tick={{ fill: '#475569', fontSize: 12 }}
                  axisLine={{ stroke: '#CBD5E1' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: '#F1F5F9' }}
                  contentStyle={{
                    borderRadius: 8,
                    border: '1px solid #E2E8F0',
                    boxShadow: '0 4px 12px rgba(15,23,42,0.06)',
                    fontSize: 13,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Retained" fill="#0F766E" radius={[4, 4, 0, 0]} maxBarSize={56} />
                <Bar dataKey="Churned" fill="#BE123C" radius={[4, 4, 0, 0]} maxBarSize={56} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Secondary Row: Internet Exposure + Data Quality Audit */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-white border border-[#E4E7EC] rounded-xl p-6">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Churn Exposure by Internet Service
            </h2>
            <p className="text-xs text-[#64748B] mt-1">
              Monthly recurring revenue lost among churned subscribers in each tier
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-[#E4E7EC] text-left text-xs font-medium text-[#64748B]">
                  <th className="pb-3 pr-4">Service Tier</th>
                  <th className="pb-3 px-4 text-right">Customers</th>
                  <th className="pb-3 px-4 text-right">Churn Rate</th>
                  <th className="pb-3 pl-4 text-right">Monthly Rev at Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F5F9]">
                {internetData.map((row) => (
                  <tr key={row.service} className="hover:bg-[#F8FAFC] transition-colors">
                    <td className="py-3.5 pr-4 font-medium text-[#0F172A]">{row.service}</td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-[#475569]">
                      {row.customers.toLocaleString()}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums font-medium">
                      <span
                        className={
                          row.churnRate >= 30
                            ? 'text-[#BE123C]'
                            : row.churnRate >= 15
                              ? 'text-[#B45309]'
                              : 'text-[#0F766E]'
                        }
                      >
                        {row.churnRate.toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-3.5 pl-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {formatCurrency(row.revenueAtRisk, 0)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-[#E4E7EC] rounded-xl p-6">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-[#0F172A]">Data Quality Inspection</h2>
            <p className="text-xs text-[#64748B] mt-1">
              Automated audit performed before splitting and model training
            </p>
          </div>
          <dl className="divide-y divide-[#F1F5F9] text-sm">
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-[#475569]">Missing TotalCharges values</dt>
              <dd className="font-mono tabular-nums font-medium text-[#0F172A]">
                {stats.missingTotalCharges} (median imputed on train split)
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-[#475569]">Duplicate customer IDs</dt>
              <dd className="font-mono tabular-nums font-medium text-[#0F172A]">
                {stats.duplicateRows}
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-[#475569]">Train / Test Split</dt>
              <dd className="font-mono tabular-nums font-medium text-[#0F172A]">
                80% / 20% stratified
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-[#475569]">Median Total Charges</dt>
              <dd className="font-mono tabular-nums font-medium text-[#0F172A]">
                {formatCurrency(stats.medianTotalCharges)}
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-[#475569]">Average Monthly Charges</dt>
              <dd className="font-mono tabular-nums font-medium text-[#0F172A]">
                {formatCurrency(stats.avgMonthlyCharges)}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Dataset Preview Table */}
      <section className="bg-white border border-[#E4E7EC] rounded-xl overflow-hidden">
        <div className="p-6 border-b border-[#E4E7EC] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#0F172A]">Customer Dataset Explorer</h2>
            <p className="text-xs text-[#64748B] mt-1">
              Live sample from Telco-Customer-Churn.csv (showing up to 8 matching rows)
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <Search className="w-4 h-4 text-[#94A3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search ID, contract..."
                aria-label="Search customer records"
                className="pl-9 pr-3 py-2 text-sm bg-[#F8FAFC] border border-[#E4E7EC] rounded-lg text-[#0F172A] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#0F766E]/25 focus:border-[#0F766E] w-52"
              />
            </div>
            <div className="flex items-center gap-1 p-1 bg-[#F1F5F9] rounded-lg">
              {([
                { id: 'all', label: 'All' },
                { id: 'Yes', label: 'Churned' },
                { id: 'No', label: 'Retained' },
              ] as const).map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setStatusFilter(opt.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    statusFilter === opt.id
                      ? 'bg-white text-[#0F172A] shadow-sm'
                      : 'text-[#64748B] hover:text-[#0F172A]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-[#F8FAFC] border-b border-[#E4E7EC] text-left text-xs font-medium text-[#64748B]">
                <th className="py-3 px-6">Customer ID</th>
                <th className="py-3 px-4">Contract</th>
                <th className="py-3 px-4">Internet</th>
                <th className="py-3 px-4">Payment Method</th>
                <th className="py-3 px-4 text-right">Tenure</th>
                <th className="py-3 px-4 text-right">Monthly</th>
                <th className="py-3 px-6 text-right">Outcome</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {previewRows.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-sm text-[#64748B]">
                    No customer records match your filter. Try clearing the search box.
                  </td>
                </tr>
              ) : (
                previewRows.map((row) => (
                  <tr key={row.customerID} className="hover:bg-[#F8FAFC] transition-colors">
                    <td className="py-3 px-6 font-mono text-xs text-[#0F172A]">{row.customerID}</td>
                    <td className="py-3 px-4 text-[#475569]">{row.Contract}</td>
                    <td className="py-3 px-4 text-[#475569]">{row.InternetService}</td>
                    <td className="py-3 px-4 text-[#475569]">{row.PaymentMethod}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-[#475569]">
                      {row.tenure} mo
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {formatCurrency(row.MonthlyCharges)}
                    </td>
                    <td className="py-3 px-6 text-right font-medium">
                      <span
                        className={
                          row.Churn === 'Yes' ? 'text-[#BE123C]' : 'text-[#0F766E]'
                        }
                      >
                        {row.Churn === 'Yes' ? 'Churned' : 'Retained'}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
