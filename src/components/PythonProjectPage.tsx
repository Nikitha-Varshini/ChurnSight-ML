import { useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderOpen } from 'lucide-react';
import { INTERNSHIP_GUIDE_SECTIONS } from '../ml/internshipGuide';
import {
  downloadPythonProjectZip,
  ProjectFile,
  PYTHON_PROJECT_FILES,
} from '../ml/pythonProject';

export function PythonProjectPage() {
  const [activeTab, setActiveTab] = useState<'files' | 'guide'>('files');
  const [selectedFile, setSelectedFile] = useState<ProjectFile>(
    PYTHON_PROJECT_FILES.find((f) => f.path === 'app.py') ?? PYTHON_PROJECT_FILES[0]
  );
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [downloadingZip, setDownloadingZip] = useState(false);

  const copyText = async (text: string, key: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1800);
    } catch {
      // Fallback for restricted iframe clipboards
      const area = document.createElement('textarea');
      area.value = text;
      document.body.appendChild(area);
      area.select();
      document.execCommand('copy');
      document.body.removeChild(area);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1800);
    }
  };

  const handleDownloadSingle = (file: ProjectFile) => {
    const blob = new Blob([file.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = file.path.split('/').pop() ?? 'file.txt';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleDownloadZip = async () => {
    setDownloadingZip(true);
    try {
      await downloadPythonProjectZip();
    } finally {
      setDownloadingZip(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-[#E4E7EC]">
        <div className="space-y-1.5 max-w-2xl">
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">
            Complete Python & Streamlit Internship Project
          </h1>
          <p className="text-sm text-[#475569]">
            Browse every executable file in <span className="font-mono text-xs text-[#0F172A]">Customer_Churn_Prediction/</span>, copy code individually, or download the full ready-to-run Windows VS Code project zip (dataset included).
          </p>
        </div>

        <button
          onClick={handleDownloadZip}
          disabled={downloadingZip}
          className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-[#0F766E] hover:bg-[#0D625C] disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start"
        >
          <Download className="w-4 h-4" />
          {downloadingZip ? 'Packaging Zip...' : 'Download Project (.zip)'}
        </button>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/70 rounded-lg w-fit">
        <button
          onClick={() => setActiveTab('files')}
          className={`px-4 py-2 text-xs font-semibold rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
            activeTab === 'files'
              ? 'bg-white text-[#0F172A] shadow-sm'
              : 'text-[#475569] hover:text-[#0F172A]'
          }`}
        >
          Source Files ({PYTHON_PROJECT_FILES.length})
        </button>
        <button
          onClick={() => setActiveTab('guide')}
          className={`px-4 py-2 text-xs font-semibold rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
            activeTab === 'guide'
              ? 'bg-white text-[#0F172A] shadow-sm'
              : 'text-[#475569] hover:text-[#0F172A]'
          }`}
        >
          15-Step Setup, Report & Deploy Guide
        </button>
      </div>

      {activeTab === 'files' ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
          {/* File Tree Sidebar */}
          <aside className="xl:col-span-4 bg-white border border-[#E4E7EC] rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-[#E4E7EC] bg-[#F8FAFC] flex items-center gap-2 text-xs font-semibold text-[#0F172A]">
              <FolderOpen className="w-4 h-4 text-[#0F766E]" />
              Customer_Churn_Prediction/
            </div>
            <ul className="divide-y divide-[#F1F5F9]">
              {PYTHON_PROJECT_FILES.map((file) => {
                const isSelected = file.path === selectedFile.path;
                return (
                  <li key={file.path}>
                    <button
                      onClick={() => setSelectedFile(file)}
                      className={`w-full text-left px-4 py-3 flex items-start gap-2.5 transition-colors cursor-pointer ${
                        isSelected ? 'bg-[#F0FDFA]' : 'hover:bg-[#F8FAFC]'
                      }`}
                    >
                      <FileCode2
                        className={`w-4 h-4 mt-0.5 shrink-0 ${
                          isSelected ? 'text-[#0F766E]' : 'text-[#94A3B8]'
                        }`}
                      />
                      <div className="min-w-0">
                        <p
                          className={`font-mono text-xs truncate ${
                            isSelected ? 'font-semibold text-[#0F766E]' : 'text-[#0F172A]'
                          }`}
                        >
                          {file.path}
                        </p>
                        <p className="text-[11px] text-[#64748B] line-clamp-2 mt-0.5">
                          {file.description}
                        </p>
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          </aside>

          {/* Code Viewer */}
          <div className="xl:col-span-8 bg-white border border-[#E4E7EC] rounded-xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[#E4E7EC] bg-[#F8FAFC] flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="font-mono text-xs font-semibold text-[#0F172A]">
                  Customer_Churn_Prediction/{selectedFile.path}
                </p>
                <p className="text-xs text-[#64748B] mt-0.5">{selectedFile.description}</p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  onClick={() => copyText(selectedFile.content, selectedFile.path)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-white border border-[#CBD5E1] hover:bg-[#F1F5F9] text-[#0F172A] rounded-md transition-colors cursor-pointer"
                >
                  {copiedKey === selectedFile.path ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-[#0F766E]" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy File
                    </>
                  )}
                </button>
                <button
                  onClick={() => handleDownloadSingle(selectedFile)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-white border border-[#CBD5E1] hover:bg-[#F1F5F9] text-[#0F172A] rounded-md transition-colors cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Save
                </button>
              </div>
            </div>
            <pre className="p-5 text-xs leading-relaxed font-mono text-[#E2E8F0] bg-[#0F172A] overflow-x-auto max-h-[620px]">
              <code>{selectedFile.content}</code>
            </pre>
          </div>
        </div>
      ) : (
        <div className="space-y-5">
          {INTERNSHIP_GUIDE_SECTIONS.map((section) => (
            <article
              key={section.stepNumber}
              className="bg-white border border-[#E4E7EC] rounded-xl p-6 space-y-4"
            >
              <div className="border-b border-[#F1F5F9] pb-3">
                <p className="text-xs font-semibold text-[#0F766E]">{section.stepNumber}</p>
                <h2 className="text-lg font-bold text-[#0F172A] mt-0.5">{section.title}</h2>
                <p className="text-sm text-[#475569] mt-1">{section.summary}</p>
              </div>

              <div className="space-y-5">
                {section.blocks.map((block, bIdx) => (
                  <div key={bIdx} className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-[#0F172A]">{block.heading}</h3>
                      {block.code && (
                        <button
                          onClick={() => copyText(block.code!, `${section.stepNumber}-${bIdx}`)}
                          className="inline-flex items-center gap-1 text-xs font-medium text-[#0F766E] hover:underline cursor-pointer"
                        >
                          {copiedKey === `${section.stepNumber}-${bIdx}` ? (
                            <>
                              <Check className="w-3.5 h-3.5" />
                              Copied
                            </>
                          ) : (
                            <>
                              <Copy className="w-3.5 h-3.5" />
                              Copy
                            </>
                          )}
                        </button>
                      )}
                    </div>
                    {block.body && (
                      <p className="text-sm leading-relaxed text-[#475569]">{block.body}</p>
                    )}
                    {block.bullets && (
                      <ul className="space-y-1.5 text-sm text-[#334155] list-disc pl-5">
                        {block.bullets.map((bullet, i) => (
                          <li key={i} className="leading-relaxed">
                            {bullet}
                          </li>
                        ))}
                      </ul>
                    )}
                    {block.code && (
                      <pre className="p-4 text-xs leading-relaxed font-mono text-[#E2E8F0] bg-[#0F172A] rounded-lg overflow-x-auto">
                        <code>{block.code}</code>
                      </pre>
                    )}
                  </div>
                ))}
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
