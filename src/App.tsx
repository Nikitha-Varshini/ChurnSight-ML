import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  BarChart3,
  Cpu,
  Download,
  FolderCode,
  LayoutDashboard,
  Menu,
  UserCheck,
  X,
} from 'lucide-react';
import { AnalyticsPage } from './components/AnalyticsPage';
import { ModelsPage } from './components/ModelsPage';
import { OverviewPage } from './components/OverviewPage';
import { PredictPage } from './components/PredictPage';
import { PythonProjectPage } from './components/PythonProjectPage';
import { computeDatasetStats, loadTelcoDataset } from './ml/dataset';
import { trainAllModels, TrainedSuite } from './ml/models';
import { downloadPythonProjectZip } from './ml/pythonProject';
import { CustomerRecord } from './ml/types';

type PageId = 'overview' | 'predict' | 'analytics' | 'models' | 'project';

const NAV_ITEMS: Array<{
  id: PageId;
  label: string;
  breadcrumb: string;
  icon: typeof LayoutDashboard;
}> = [
  { id: 'overview', label: 'Overview', breadcrumb: 'Home Dashboard', icon: LayoutDashboard },
  { id: 'predict', label: 'Predict Churn', breadcrumb: 'Customer Prediction', icon: UserCheck },
  { id: 'analytics', label: 'Analytics', breadcrumb: 'EDA & Evaluation', icon: BarChart3 },
  { id: 'models', label: 'Models', breadcrumb: 'Model Information', icon: Cpu },
  { id: 'project', label: 'Python Project', breadcrumb: 'Streamlit Package', icon: FolderCode },
];

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [records, setRecords] = useState<CustomerRecord[] | null>(null);
  const [suite, setSuite] = useState<TrainedSuite | null>(null);
  const [loadingStage, setLoadingStage] = useState<string>('Loading IBM Telco dataset...');
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isRetraining, setIsRetraining] = useState(false);
  const [isDownloadingZip, setIsDownloadingZip] = useState(false);

  const bootstrap = useCallback(async () => {
    setLoadError(null);
    setLoadingStage('Loading IBM Telco dataset (7,043 records)...');
    try {
      const data = await loadTelcoDataset();
      setRecords(data);
      setLoadingStage('Training Logistic Regression, Decision Tree & Random Forest...');
      // Yield one frame so progress copy paints cleanly before synchronous training
      await new Promise((resolve) => setTimeout(resolve, 40));
      const trained = trainAllModels(data, 0.2, 42, 25);
      setSuite(trained);
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : 'Unable to load dataset and train models.'
      );
    }
  }, []);

  useEffect(() => {
    bootstrap();
  }, [bootstrap]);

  const stats = useMemo(() => (records ? computeDatasetStats(records) : null), [records]);

  const handleRetrain = useCallback(
    async (testRatio: number, randomState: number) => {
      if (!records) return;
      setIsRetraining(true);
      await new Promise((resolve) => setTimeout(resolve, 35));
      try {
        const updated = trainAllModels(records, testRatio, randomState, 25);
        setSuite(updated);
      } finally {
        setIsRetraining(false);
      }
    },
    [records]
  );

  const handleDownloadZip = useCallback(async () => {
    setIsDownloadingZip(true);
    try {
      await downloadPythonProjectZip();
    } finally {
      setIsDownloadingZip(false);
    }
  }, []);

  const navigate = (page: PageId) => {
    setActivePage(page);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) ?? NAV_ITEMS[0];

  return (
    <div className="min-h-screen flex bg-[#F7F8FA] text-[#0F172A]">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-[248px] lg:shrink-0 lg:fixed lg:inset-y-0 bg-white border-r border-[#E4E7EC]">
        <div className="h-16 px-6 flex items-center border-b border-[#E4E7EC]">
          <button
            onClick={() => navigate('overview')}
            className="text-lg font-bold tracking-tight text-[#0F172A] font-[var(--font-display)] whitespace-nowrap shrink-0 cursor-pointer"
          >
            ChurnSight ML
          </button>
        </div>

        <nav className="flex-1 p-4 space-y-1" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = item.id === activePage;
            return (
              <button
                key={item.id}
                onClick={() => navigate(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? 'bg-[#F0FDFA] text-[#0F766E]'
                    : 'text-[#475569] hover:text-[#0F172A] hover:bg-[#F8FAFC]'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-[#0F766E]' : 'text-[#64748B]'}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-[#E4E7EC] space-y-1 text-xs text-[#64748B]">
          <p className="font-medium text-[#334155]">IBM Telco Dataset</p>
          <p className="font-mono tabular-nums">
            {records ? `${records.length.toLocaleString()} records` : 'Loading...'}
            {suite ? ` · ${Math.round((1 - suite.testRatio) * 100)}/${Math.round(suite.testRatio * 100)} split` : ''}
          </p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-[#0F172A]/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full flex flex-col border-r border-[#E4E7EC] z-10">
            <div className="h-16 px-5 flex items-center justify-between border-b border-[#E4E7EC]">
              <span className="text-base font-bold text-[#0F172A] whitespace-nowrap">
                ChurnSight ML
              </span>
              <button
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation menu"
                className="p-2 text-[#475569] hover:text-[#0F172A] cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = item.id === activePage;
                return (
                  <button
                    key={item.id}
                    onClick={() => navigate(item.id)}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      active
                        ? 'bg-[#F0FDFA] text-[#0F766E]'
                        : 'text-[#475569] hover:text-[#0F172A] hover:bg-[#F8FAFC]'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-[248px] flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb on left, 1 primary action on right */}
        <header className="sticky top-0 z-30 h-16 bg-white/95 backdrop-blur border-b border-[#E4E7EC] px-4 sm:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-2 -ml-2 text-[#475569] hover:text-[#0F172A] cursor-pointer"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 truncate">
              <span className="text-[#64748B] whitespace-nowrap shrink-0 hidden sm:inline">
                ChurnSight ML
              </span>
              <span className="text-[#CBD5E1] hidden sm:inline" aria-hidden="true">
                /
              </span>
              <span className="font-semibold text-[#0F172A] truncate">
                {currentNav.breadcrumb}
              </span>
            </div>
          </div>

          <button
            onClick={handleDownloadZip}
            disabled={isDownloadingZip}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#0F172A] hover:bg-[#1E293B] disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            <span>{isDownloadingZip ? 'Packaging...' : 'Download Python Zip'}</span>
          </button>
        </header>

        <main className="flex-1 px-4 sm:px-8 py-8 max-w-[1280px] w-full mx-auto">
          {loadError ? (
            <div className="bg-white border border-[#FECDD3] rounded-xl p-10 text-center space-y-4 max-w-lg mx-auto mt-12">
              <h1 className="text-lg font-bold text-[#BE123C]">Dataset Load Error</h1>
              <p className="text-sm text-[#475569]">{loadError}</p>
              <button
                onClick={bootstrap}
                className="px-4 py-2 text-sm font-medium text-white bg-[#0F766E] hover:bg-[#0D625C] rounded-lg cursor-pointer"
              >
                Retry Loading
              </button>
            </div>
          ) : !records || !stats || !suite ? (
            <div className="py-20 space-y-6">
              <div className="max-w-md mx-auto text-center space-y-2">
                <div className="w-9 h-9 border-2 border-[#0F766E] border-t-transparent rounded-full animate-spin mx-auto" />
                <p className="text-sm font-medium text-[#0F172A]">{loadingStage}</p>
                <p className="text-xs text-[#64748B]">
                  Fitting StandardScaler, OneHotEncoder, and evaluating all three classifiers on real records.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 max-w-4xl mx-auto">
                {[1, 2, 3, 4].map((n) => (
                  <div
                    key={n}
                    className="h-24 bg-white border border-[#E4E7EC] rounded-xl animate-pulse"
                  />
                ))}
              </div>
            </div>
          ) : activePage === 'overview' ? (
            <OverviewPage
              records={records}
              stats={stats}
              bestModel={suite.evaluations[suite.bestModelId]}
              onNavigate={navigate}
            />
          ) : activePage === 'predict' ? (
            <PredictPage suite={suite} />
          ) : activePage === 'analytics' ? (
            <AnalyticsPage records={records} suite={suite} />
          ) : activePage === 'models' ? (
            <ModelsPage
              suite={suite}
              isRetraining={isRetraining}
              onRetrain={handleRetrain}
            />
          ) : (
            <PythonProjectPage />
          )}
        </main>

        <footer className="px-4 sm:px-8 py-5 border-t border-[#E4E7EC] text-xs text-[#64748B] flex flex-wrap items-center justify-between gap-2">
          <span>Customer Churn Prediction & Analysis System</span>
          <span>IBM Telco Dataset · Logistic Regression · Decision Tree · Random Forest</span>
        </footer>
      </div>
    </div>
  );
}
