'use client';

import React, { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import {
  Check,
  Copy,
  Download,
  ExternalLink,
  FileCode2,
  FileText,
  Folder,
  FolderOpen,
  RefreshCw,
  Search,
  Scissors,
  Terminal,
} from 'lucide-react';
import {
  chunkPaperText,
  cleanExtractedText,
  sanitizePaperId,
  type ArxivPaper,
} from '@/lib/chunking';

export interface ProjectFileEntry {
  path: string;
  label: string;
  language: 'python' | 'text';
  description: string;
  content: string;
  lineCount: number;
}

interface PhaseOneWorkbenchProps {
  files: ProjectFileEntry[];
  folderTreeText: string;
}

type ActiveTab = 'files' | 'arxiv' | 'chunker';

const SAMPLE_ACADEMIC_PDF_TEXT = `Low-Rank Adaptation of Large Language Models: Empirical Evaluation

1. Introduction
Adapting large pre-trained language models to downstream tasks via full fine-tun-
ing becomes prohibitively expensive as parameter counts scale into the tens or
hundreds of billions. Parameter-effi-
cient fine-tuning (PEFT) methods freeze the majority of pre-trained weights and
introduce compact trainable modules. Low-Rank Adaptation (LoRA) injects train-
able rank decomposition matrices into each layer of the Transformer architec-
ture, dramatically reducing optimizer memory footprints while matching or outper-
forming full fine-tuning across standard language understanding benchmarks.

2. Methodological Formulation
For a pre-trained weight matrix W0 in R^{d x k}, we constrain its update by rep-
resenting the delta with a low-rank decomposition W0 + deltaW = W0 + BA, where
B in R^{d x r}, A in R^{r x k}, and the rank r << min(d, k). During training,
W0 remains frozen and receives no gradient updates, whereas A and B contain the
trainable parameters. Both W0 and BA are multiplied with the same input, and
their respective output vectors are summed coordinate-wise. We use a random Gaus-
sian initialization for A and zero for B, ensuring deltaW = BA is zero at the
start of training. We then scale deltaW x by alpha / r, where alpha is a constant
in r. When deploying in production, we can explicitly compute and store W = W0 +
BA, introducing zero additional inference latency compared to a fully fine-tuned
model.

3. Experimental Setup and Ablations
We evaluate LoRA across RoBERTa, DeBERTa, GPT-2, and GPT-3 models using varying
ranks r in {1, 2, 4, 8, 16, 64}. Applying LoRA simultaneously to both query and
value projection matrices (Wq and Wv) consistently yields stronger downstream
generalization than allocating the same parameter budget to a single weight type.
Furthermore, combining 4-bit NormalFloat quantization (QLoRA) with paged opti-
mizers enables fine-tuning 65B-parameter models on a single 48GB GPU without
degrading 16-bit task performance. Across instruction-tuning corpora, rank selec-
tion interacts with dataset diversity: narrow structured tasks saturate quickly
at r = 4, whereas multi-domain reasoning benchmarks benefit from higher ranks or
targeting MLP projections alongside self-attention layers.

4. Corpus Preparation Notes for GraphRAG
When ingesting scholarly PDFs for downstream entity and relationship extraction,
citation sections introduce dense author lists, venue abbreviations, and isolated
years that distort co-occurrence graphs and degrade retrieval precision. Strip-
ping everything after the References or Bibliography heading and repairing line-
break hyphenation preserves clean technical prose for overlapping 600-word win-
dows with 100-word stride overlap.

7 References
[1] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li,
Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-Rank Adaptation of Large Lan-
guage Models. ICLR, 2022.
[2] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA:
Efficient Finetuning of Quantized LLMs. NeurIPS, 2023.
[3] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin
De Laroussilhe, Andrea Gesmundo, Mona Attariyan, and Sylvain Gelly. Parameter-
Efficient Transfer Learning for NLP. ICML, 2019.`;

interface TreeNode {
  name: string;
  kind: 'dir' | 'file';
  note: string;
  filePath?: string;
  depth: number;
}

const FOLDER_TREE_NODES: TreeNode[] = [
  { name: 'graphrag-papers/', kind: 'dir', note: 'Project root', depth: 0 },
  { name: 'requirements.txt', kind: 'file', note: 'Phase 1 deps (arxiv, pymupdf)', filePath: 'requirements.txt', depth: 1 },
  { name: 'src/', kind: 'dir', note: 'Modular Python source package', depth: 1 },
  { name: '__init__.py', kind: 'file', note: 'Package marker', filePath: 'src/__init__.py', depth: 2 },
  { name: 'ingest.py', kind: 'file', note: 'Phase 1 ArXiv + PyMuPDF pipeline', filePath: 'src/ingest.py', depth: 2 },
  { name: 'data/', kind: 'dir', note: 'Local corpus artifacts', depth: 1 },
  { name: 'raw/', kind: 'dir', note: 'Downloaded ArXiv PDFs', depth: 2 },
  { name: 'processed/', kind: 'dir', note: 'Output chunks.jsonl', depth: 2 },
];

export default function PhaseOneWorkbench({ files, folderTreeText }: PhaseOneWorkbenchProps) {
  const [activeTab, setActiveTab] = useState<ActiveTab>('files');
  const [selectedFilePath, setSelectedFilePath] = useState<string>('src/ingest.py');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Live ArXiv query state
  const [arxivQuery, setArxivQuery] = useState('LoRA and parameter-efficient fine-tuning');
  const [maxPapers, setMaxPapers] = useState(15);
  const [papers, setPapers] = useState<ArxivPaper[]>([]);
  const [arxivLoading, setArxivLoading] = useState(false);
  const [arxivError, setArxivError] = useState<string | null>(null);
  const [hasFetchedArxiv, setHasFetchedArxiv] = useState(false);
  const [paperSearchFilter, setPaperSearchFilter] = useState('');

  // Interactive chunker state
  const [sampleText, setSampleText] = useState(SAMPLE_ACADEMIC_PDF_TEXT);
  const [chunkSizeWords, setChunkSizeWords] = useState(600);
  const [overlapWords, setOverlapWords] = useState(100);
  const [chunkPaperMeta, setChunkPaperMeta] = useState({
    paper_id: '2106.09685v2',
    title: 'LoRA: Low-Rank Adaptation of Large Language Models',
    published_year: 2021,
  });

  const activeFile = useMemo(
    () => files.find((f) => f.path === selectedFilePath) ?? files[0],
    [files, selectedFilePath]
  );

  const filteredPapers = useMemo(() => {
    const q = paperSearchFilter.trim().toLowerCase();
    if (!q) return papers;
    return papers.filter(
      (p) =>
        p.title.toLowerCase().includes(q) ||
        p.paper_id.toLowerCase().includes(q) ||
        p.authors.some((a) => a.toLowerCase().includes(q))
    );
  }, [papers, paperSearchFilter]);

  const chunkLabResult = useMemo(() => {
    const { cleanedText, diagnostics } = cleanExtractedText(sampleText);
    const chunks = chunkPaperText(chunkPaperMeta, cleanedText, chunkSizeWords, overlapWords);
    const totalWords = chunks.reduce((acc, c) => acc + c.text.split(/\s+/).filter(Boolean).length, 0);
    const avgWords = chunks.length > 0 ? totalWords / chunks.length : 0;
    const firstPreview = chunks.length > 0 ? chunks[0].text.slice(0, 300) : '';
    const jsonlOutput = chunks.map((c) => JSON.stringify(c)).join('\n');
    return { cleanedText, diagnostics, chunks, avgWords, firstPreview, jsonlOutput };
  }, [sampleText, chunkPaperMeta, chunkSizeWords, overlapWords]);

  async function handleCopy(key: string, value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((current) => (current === key ? null : current));
      }, 1800);
    } catch {
      // Clipboard blocked in restricted iframe context; fallback silently
    }
  }

  function handleDownloadFile(filename: string, content: string) {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  async function fetchArxivPapers(e?: React.FormEvent) {
    if (e) e.preventDefault();
    setArxivLoading(true);
    setArxivError(null);
    setActiveTab('arxiv');

    try {
      const params = new URLSearchParams({
        q: arxivQuery.trim() || 'LoRA and parameter-efficient fine-tuning',
        maxResults: String(maxPapers),
      });
      const response = await fetch(`/api/arxiv?${params.toString()}`);
      const payload = await response.json();

      if (!response.ok) {
        throw new Error(payload.error || `Request failed with HTTP ${response.status}`);
      }

      setPapers(Array.isArray(payload.papers) ? payload.papers : []);
      setHasFetchedArxiv(true);
    } catch (error) {
      setArxivError(error instanceof Error ? error.message : 'Unable to reach ArXiv API.');
    } finally {
      setArxivLoading(false);
    }
  }

  function handleLoadPaperIntoChunker(paper: ArxivPaper) {
    const syntheticBody = `${paper.title}\n\n1. Abstract and Overview\n${paper.summary}\n\nReferences\n[1] Example citation line appended to demonstrate automatic References stripping.`;
    setChunkPaperMeta({
      paper_id: paper.paper_id,
      title: paper.title,
      published_year: paper.published_year || 2024,
    });
    setSampleText(syntheticBody);
    setActiveTab('chunker');
  }

  const ingestFile = files.find((f) => f.path === 'src/ingest.py') ?? files[0];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar: 3-zone contract */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="max-w-[1400px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="font-[family-name:var(--font-display)] text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            GraphRAG Phase 1
          </a>

          <nav aria-label="Workspace views" className="hidden md:flex items-center gap-6 text-sm font-medium">
            <button
              type="button"
              onClick={() => setActiveTab('files')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'files'
                  ? 'text-blue-700 border-b-2 border-blue-700'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Source Files
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('arxiv')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'arxiv'
                  ? 'text-blue-700 border-b-2 border-blue-700'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Live ArXiv Query
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('chunker')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'chunker'
                  ? 'text-blue-700 border-b-2 border-blue-700'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Chunking Verifier
            </button>
            <a
              href="#run-locally"
              onClick={() => setActiveTab('files')}
              className="py-1 text-slate-600 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              CLI Usage
            </a>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => handleDownloadFile('ingest.py', ingestFile.content)}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-4 h-4" />
              Download ingest.py
            </button>
          </div>
        </div>
      </header>

      {/* Hero / Project Specification Bar */}
      <section id="top" className="bg-white border-b border-slate-200">
        <div className="max-w-[1400px] mx-auto px-6 py-8">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
            <div className="max-w-3xl">
              <p className="text-xs font-medium text-slate-500 mb-2">
                Phase 1 · Project Setup &amp; Data Ingestion · Python 3.10+
              </p>
              <h1 className="font-[family-name:var(--font-display)] text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                Research Paper Ingestion Pipeline for Lightweight GraphRAG
              </h1>
              <p className="mt-2.5 text-sm sm:text-base text-slate-600 leading-relaxed max-w-2xl">
                Modular ArXiv retrieval, PyMuPDF body extraction with hyphenation repair and
                References stripping, and deterministic 600-word sliding-window chunking to JSONL.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3 shrink-0">
              <button
                type="button"
                onClick={() => fetchArxivPapers()}
                className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-slate-900 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RefreshCw className={`w-4 h-4 ${arxivLoading ? 'animate-spin' : ''}`} />
                Test Live ArXiv Query (15 Papers)
              </button>
            </div>
          </div>

          {/* Flat metric strip (4 columns, single-elevation hairline divider) */}
          <div className="mt-8 pt-6 border-t border-slate-200 grid grid-cols-2 lg:grid-cols-4 gap-6">
            <div>
              <div className="text-xs text-slate-500">ArXiv Topic Target</div>
              <div className="mt-1 text-sm font-semibold text-slate-900 font-mono tabular-nums">
                15 papers · LoRA &amp; PEFT
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Extraction Engine</div>
              <div className="mt-1 text-sm font-semibold text-slate-900 font-mono tabular-nums">
                PyMuPDF (fitz) · Ref cutoff
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Chunking Window</div>
              <div className="mt-1 text-sm font-semibold text-slate-900 font-mono tabular-nums">
                600 words · 100 overlap
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Output Artifact</div>
              <div className="mt-1 text-sm font-semibold text-slate-900 font-mono tabular-nums">
                data/processed/chunks.jsonl
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Mobile Tab Switcher */}
      <div className="md:hidden bg-white border-b border-slate-200 px-4 py-2 flex items-center gap-1 overflow-x-auto">
        {(
          [
            { id: 'files', label: 'Source Files' },
            { id: 'arxiv', label: 'Live ArXiv Query' },
            { id: 'chunker', label: 'Chunking Verifier' },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveTab(tab.id)}
            className={`px-3 py-2 text-xs font-medium rounded-md whitespace-nowrap shrink-0 ${
              activeTab === tab.id ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Main Workspace */}
      <main className="flex-1 max-w-[1400px] w-full mx-auto px-6 py-8">
        {activeTab === 'files' && (
          <motion.div
            key="files"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
            className="grid grid-cols-1 lg:grid-cols-[290px_1fr] gap-8 items-start"
          >
            {/* Left Sidebar: Folder Structure & CLI Quickstart */}
            <aside className="space-y-6">
              <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                  <h2 className="font-[family-name:var(--font-display)] text-sm font-semibold text-slate-900">
                    Project Structure
                  </h2>
                  <button
                    type="button"
                    onClick={() => handleCopy('tree', folderTreeText)}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                  >
                    {copiedKey === 'tree' ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy Tree
                      </>
                    )}
                  </button>
                </div>

                <ul className="p-2 space-y-0.5 text-sm">
                  {FOLDER_TREE_NODES.map((node) => {
                    const isSelectable = Boolean(node.filePath);
                    const isSelected = node.filePath === selectedFilePath;

                    return (
                      <li key={`${node.depth}-${node.name}`}>
                        {isSelectable ? (
                          <button
                            type="button"
                            onClick={() => setSelectedFilePath(node.filePath!)}
                            style={{ paddingLeft: `${node.depth * 16 + 10}px` }}
                            className={`w-full text-left py-2 pr-3 rounded-lg flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                              isSelected
                                ? 'bg-blue-50 text-blue-800 font-medium'
                                : 'text-slate-700 hover:bg-slate-100'
                            }`}
                          >
                            <span className="flex items-center gap-2 min-w-0">
                              {node.name.endsWith('.py') ? (
                                <FileCode2 className="w-4 h-4 shrink-0 text-blue-700" />
                              ) : (
                                <FileText className="w-4 h-4 shrink-0 text-slate-500" />
                              )}
                              <span className="font-mono text-xs truncate">{node.name}</span>
                            </span>
                          </button>
                        ) : (
                          <div
                            style={{ paddingLeft: `${node.depth * 16 + 10}px` }}
                            className="py-1.5 pr-3 flex items-center gap-2 text-slate-600"
                          >
                            {node.depth === 0 ? (
                              <FolderOpen className="w-4 h-4 shrink-0 text-slate-500" />
                            ) : (
                              <Folder className="w-4 h-4 shrink-0 text-slate-400" />
                            )}
                            <span className="font-mono text-xs font-medium text-slate-800">
                              {node.name}
                            </span>
                            <span className="text-[11px] text-slate-400 truncate">· {node.note}</span>
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              </div>

              <div id="run-locally" className="bg-white border border-slate-200 rounded-xl p-5">
                <div className="flex items-center gap-2 text-slate-900">
                  <Terminal className="w-4 h-4 text-slate-600" />
                  <h2 className="font-[family-name:var(--font-display)] text-sm font-semibold">
                    Run Phase 1 Locally
                  </h2>
                </div>
                <p className="mt-2 text-xs text-slate-600 leading-relaxed">
                  Create a virtual environment, install dependencies, and run the ingestion module.
                </p>
                <div className="mt-3 bg-slate-950 text-slate-100 rounded-lg p-3.5 font-mono text-xs leading-relaxed overflow-x-auto">
                  <div>python -m venv .venv</div>
                  <div>source .venv/bin/activate</div>
                  <div>pip install -r requirements.txt</div>
                  <div>python -m src.ingest</div>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    handleCopy(
                      'cli',
                      'python -m venv .venv\nsource .venv/bin/activate\npip install -r requirements.txt\npython -m src.ingest'
                    )
                  }
                  className="mt-3 w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors cursor-pointer"
                >
                  {copiedKey === 'cli' ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-700" />
                      Copied commands
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy setup commands
                    </>
                  )}
                </button>
              </div>
            </aside>

            {/* Right Pane: Code Viewer */}
            <section className="bg-white border border-slate-200 rounded-xl overflow-hidden min-w-0">
              <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 font-mono">
                    <span>{activeFile.path}</span>
                  </div>
                  <p className="text-xs text-slate-500 mt-0.5">
                    {activeFile.description} · {activeFile.lineCount} lines
                  </p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => handleCopy(activeFile.path, activeFile.content)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    {copiedKey === activeFile.path ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy file
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      handleDownloadFile(activeFile.path.split('/').pop() ?? 'file.txt', activeFile.content)
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download
                  </button>
                </div>
              </div>

              <div className="bg-slate-950 text-slate-100 overflow-x-auto max-h-[680px]">
                <table className="w-full border-collapse font-mono text-xs leading-6">
                  <tbody>
                    {activeFile.content.split('\n').map((line, idx) => (
                      <tr key={idx} className="hover:bg-slate-900/70">
                        <td className="select-none text-right pr-4 pl-4 text-slate-500 tabular-nums w-12 align-top border-r border-slate-800/80">
                          {idx + 1}
                        </td>
                        <td className="pl-4 pr-6 whitespace-pre text-slate-100">{line || ' '}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </motion.div>
        )}

        {activeTab === 'arxiv' && (
          <motion.div
            key="arxiv"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
            className="space-y-6"
          >
            <div className="bg-white border border-slate-200 rounded-xl p-6">
              <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
                <div>
                  <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold text-slate-900">
                    Live ArXiv Query Preview
                  </h2>
                  <p className="text-sm text-slate-600 mt-1">
                    Executes the same relevance query against the public ArXiv API so you can inspect
                    the 15 papers that <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">src/ingest.py</code> downloads into{' '}
                    <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">data/raw/</code>.
                  </p>
                </div>
              </div>

              <form onSubmit={fetchArxivPapers} className="mt-5 grid grid-cols-1 md:grid-cols-[1fr_140px_auto] gap-3">
                <div>
                  <label htmlFor="arxiv-query" className="block text-xs font-medium text-slate-600 mb-1.5">
                    ArXiv search topic
                  </label>
                  <input
                    id="arxiv-query"
                    type="text"
                    value={arxivQuery}
                    onChange={(e) => setArxivQuery(e.target.value)}
                    maxLength={200}
                    className="w-full h-10 px-3.5 text-sm bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                    placeholder="LoRA and parameter-efficient fine-tuning"
                  />
                </div>
                <div>
                  <label htmlFor="max-papers" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Max papers (1-25)
                  </label>
                  <input
                    id="max-papers"
                    type="number"
                    min={1}
                    max={25}
                    value={maxPapers}
                    onChange={(e) =>
                      setMaxPapers(Math.max(1, Math.min(25, Number.parseInt(e.target.value, 10) || 15)))
                    }
                    className="w-full h-10 px-3.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                  />
                </div>
                <div className="flex items-end">
                  <button
                    type="submit"
                    disabled={arxivLoading}
                    className="h-10 px-5 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer inline-flex items-center gap-2"
                  >
                    <RefreshCw className={`w-4 h-4 ${arxivLoading ? 'animate-spin' : ''}`} />
                    {arxivLoading ? 'Querying ArXiv...' : 'Fetch Papers'}
                  </button>
                </div>
              </form>
            </div>

            {arxivError && (
              <div
                role="alert"
                className="bg-red-50 border border-red-200 text-red-800 rounded-xl px-5 py-4 text-sm"
              >
                <span className="font-semibold">ArXiv request error:</span> {arxivError}
              </div>
            )}

            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
                <div className="text-sm font-medium text-slate-900">
                  Returned Corpus Candidates{' '}
                  <span className="text-slate-500 font-mono tabular-nums">
                    · {filteredPapers.length} / {papers.length} papers
                  </span>
                </div>

                {papers.length > 0 && (
                  <div className="relative w-full sm:w-72">
                    <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={paperSearchFilter}
                      onChange={(e) => setPaperSearchFilter(e.target.value)}
                      placeholder="Filter by title, author, or ID"
                      className="w-full h-9 pl-9 pr-3 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:bg-white focus:outline-none focus:border-blue-600"
                    />
                  </div>
                )}
              </div>

              {arxivLoading ? (
                <div className="p-6 space-y-3">
                  {Array.from({ length: 6 }).map((_, i) => (
                    <div key={i} className="h-10 bg-slate-100 rounded animate-pulse" />
                  ))}
                </div>
              ) : !hasFetchedArxiv ? (
                <div className="px-6 py-14 text-center">
                  <p className="text-sm font-medium text-slate-900">No ArXiv papers fetched yet</p>
                  <p className="mt-1 text-sm text-slate-500 max-w-md mx-auto">
                    Click Fetch Papers to query ArXiv live for 15 research papers on LoRA and
                    parameter-efficient fine-tuning.
                  </p>
                  <button
                    type="button"
                    onClick={() => fetchArxivPapers()}
                    className="mt-4 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors cursor-pointer"
                  >
                    Fetch 15 Papers Now
                  </button>
                </div>
              ) : filteredPapers.length === 0 ? (
                <div className="px-6 py-12 text-center text-sm text-slate-500">
                  No papers matched your current filter.
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-600">
                        <th className="py-3 px-4 w-10 text-right">#</th>
                        <th className="py-3 px-4">paper_id</th>
                        <th className="py-3 px-4">Title &amp; Authors</th>
                        <th className="py-3 px-4 text-right">Year</th>
                        <th className="py-3 px-4">Target File (data/raw/)</th>
                        <th className="py-3 px-4 text-right">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 text-sm">
                      {filteredPapers.map((paper, idx) => (
                        <tr key={paper.paper_id} className="hover:bg-slate-50/80 transition-colors">
                          <td className="py-3 px-4 text-right text-xs font-mono text-slate-400 tabular-nums">
                            {idx + 1}
                          </td>
                          <td className="py-3 px-4 font-mono text-xs text-slate-800 whitespace-nowrap">
                            {paper.paper_id}
                          </td>
                          <td className="py-3 px-4 max-w-xl">
                            <div className="font-medium text-slate-900 leading-snug">{paper.title}</div>
                            <div className="text-xs text-slate-500 mt-0.5 truncate">
                              {paper.authors.slice(0, 3).join(', ')}
                              {paper.authors.length > 3 ? ` +${paper.authors.length - 3} more` : ''}
                            </div>
                          </td>
                          <td className="py-3 px-4 text-right font-mono text-xs text-slate-700 tabular-nums">
                            {paper.published_year || '—'}
                          </td>
                          <td className="py-3 px-4 font-mono text-xs text-slate-600 whitespace-nowrap">
                            {sanitizePaperId(paper.paper_id)}.pdf
                          </td>
                          <td className="py-3 px-4 text-right whitespace-nowrap">
                            <div className="inline-flex items-center gap-3">
                              <button
                                type="button"
                                onClick={() => handleLoadPaperIntoChunker(paper)}
                                className="text-xs font-medium text-blue-700 hover:text-blue-900 cursor-pointer"
                              >
                                Test Chunking
                              </button>
                              {paper.pdf_url && (
                                <a
                                  href={paper.pdf_url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900"
                                >
                                  PDF
                                  <ExternalLink className="w-3 h-3" />
                                </a>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </motion.div>
        )}

        {activeTab === 'chunker' && (
          <motion.div
            key="chunker"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
            className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-start"
          >
            {/* Input Text & Controls */}
            <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h2 className="font-[family-name:var(--font-display)] text-base font-semibold text-slate-900">
                    PDF Text Cleaning &amp; Chunking Verifier
                  </h2>
                  <p className="text-xs text-slate-600 mt-1">
                    Mirrors <code className="font-mono bg-slate-100 px-1 py-0.5 rounded">clean_extracted_text()</code> and{' '}
                    <code className="font-mono bg-slate-100 px-1 py-0.5 rounded">chunk_paper_text()</code> in{' '}
                    <code className="font-mono bg-slate-100 px-1 py-0.5 rounded">src/ingest.py</code>.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setSampleText(SAMPLE_ACADEMIC_PDF_TEXT);
                    setChunkSizeWords(600);
                    setOverlapWords(100);
                  }}
                  className="text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap cursor-pointer"
                >
                  Reset sample
                </button>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label htmlFor="chunk-size" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Chunk size (words)
                  </label>
                  <input
                    id="chunk-size"
                    type="number"
                    min={50}
                    max={2000}
                    step={50}
                    value={chunkSizeWords}
                    onChange={(e) =>
                      setChunkSizeWords(Math.max(50, Number.parseInt(e.target.value, 10) || 600))
                    }
                    className="w-full h-9 px-3 text-sm font-mono tabular-nums border border-slate-300 rounded-lg focus:outline-none focus:border-blue-600"
                  />
                </div>
                <div>
                  <label htmlFor="chunk-overlap" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Overlap (words)
                  </label>
                  <input
                    id="chunk-overlap"
                    type="number"
                    min={0}
                    max={Math.max(0, chunkSizeWords - 1)}
                    step={10}
                    value={overlapWords}
                    onChange={(e) =>
                      setOverlapWords(
                        Math.max(
                          0,
                          Math.min(chunkSizeWords - 1, Number.parseInt(e.target.value, 10) || 0)
                        )
                      )
                    }
                    className="w-full h-9 px-3 text-sm font-mono tabular-nums border border-slate-300 rounded-lg focus:outline-none focus:border-blue-600"
                  />
                </div>
              </div>

              <div>
                <label htmlFor="raw-pdf-text" className="block text-xs font-medium text-slate-600 mb-1.5">
                  Raw extracted PDF text (includes hyphen breaks and References heading)
                </label>
                <textarea
                  id="raw-pdf-text"
                  rows={16}
                  value={sampleText}
                  onChange={(e) => setSampleText(e.target.value)}
                  className="w-full p-3.5 text-xs font-mono leading-relaxed bg-slate-50 border border-slate-300 rounded-lg focus:bg-white focus:outline-none focus:border-blue-600"
                />
              </div>
            </section>

            {/* Verification Summary & JSONL Preview */}
            <section className="space-y-6">
              <div className="bg-white border border-slate-200 rounded-xl p-6">
                <div className="flex items-center gap-2 text-slate-900">
                  <Scissors className="w-4 h-4 text-blue-700" />
                  <h2 className="font-[family-name:var(--font-display)] text-base font-semibold">
                    Verification Summary Output
                  </h2>
                </div>

                <dl className="mt-4 grid grid-cols-2 sm:grid-cols-3 gap-4 pt-4 border-t border-slate-200">
                  <div>
                    <dt className="text-xs text-slate-500">Chunks created</dt>
                    <dd className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                      {chunkLabResult.chunks.length}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-slate-500">Avg words / chunk</dt>
                    <dd className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                      {chunkLabResult.avgWords.toFixed(1)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-slate-500">Hyphens repaired</dt>
                    <dd className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                      {chunkLabResult.diagnostics.hyphenArtifactsFixed}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-slate-500">References stripped</dt>
                    <dd className="mt-1 text-sm font-medium text-slate-900">
                      {chunkLabResult.diagnostics.referencesStripped
                        ? `Yes (${chunkLabResult.diagnostics.strippedCharCount} chars removed)`
                        : 'No heading found'}
                    </dd>
                  </div>
                  <div className="col-span-2">
                    <dt className="text-xs text-slate-500">Word count (raw → clean)</dt>
                    <dd className="mt-1 text-sm font-mono tabular-nums text-slate-900">
                      {chunkLabResult.diagnostics.originalWordCount} →{' '}
                      {chunkLabResult.diagnostics.cleanedWordCount} words
                    </dd>
                  </div>
                </dl>

                <div className="mt-5 pt-4 border-t border-slate-200">
                  <div className="text-xs font-medium text-slate-600 mb-2">
                    First 300 characters of Chunk #1
                  </div>
                  <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-lg font-mono text-xs text-slate-800 leading-relaxed">
                    {chunkLabResult.firstPreview || 'No chunk output available.'}
                  </div>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                <div className="px-5 py-3 border-b border-slate-200 flex items-center justify-between gap-3">
                  <div className="text-xs font-semibold text-slate-900 font-mono">
                    data/processed/chunks.jsonl preview
                  </div>
                  <button
                    type="button"
                    onClick={() => handleCopy('jsonl', chunkLabResult.jsonlOutput)}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                  >
                    {copiedKey === 'jsonl' ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" />
                        Copied JSONL
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy JSONL
                      </>
                    )}
                  </button>
                </div>
                <pre className="p-4 bg-slate-950 text-slate-100 font-mono text-xs leading-relaxed overflow-x-auto max-h-72">
                  {chunkLabResult.jsonlOutput || '{}'}
                </pre>
              </div>
            </section>
          </motion.div>
        )}
      </main>
    </div>
  );
}
