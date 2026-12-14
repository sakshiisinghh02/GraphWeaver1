import { readFile } from 'node:fs/promises';
import path from 'node:path';
import PhaseOneWorkbench, { type ProjectFileEntry } from '@/components/PhaseOneWorkbench';

const FOLDER_TREE_TEXT = `graphrag-papers/
├── requirements.txt
├── src/
│   ├── __init__.py
│   └── ingest.py
└── data/
    ├── raw/          # Downloaded ArXiv PDFs (cached)
    └── processed/    # Output chunks.jsonl`;

const ALLOWLISTED_FILES: Array<{
  relPath: string;
  label: string;
  language: 'python' | 'text';
  description: string;
}> = [
  {
    relPath: 'src/ingest.py',
    label: 'src/ingest.py',
    language: 'python',
    description: 'Phase 1 ArXiv retrieval, PyMuPDF text cleaning, chunking, and verification summary',
  },
  {
    relPath: 'requirements.txt',
    label: 'requirements.txt',
    language: 'text',
    description: 'Phase 1 Python dependencies (arxiv and pymupdf)',
  },
  {
    relPath: 'src/__init__.py',
    label: 'src/__init__.py',
    language: 'python',
    description: 'Python package initializer for modular src/ modules',
  },
];

async function loadProjectFiles(): Promise<ProjectFileEntry[]> {
  const rootDir = process.cwd();
  const entries = await Promise.all(
    ALLOWLISTED_FILES.map(async (item) => {
      const fullPath = path.resolve(rootDir, item.relPath);
      const content = await readFile(fullPath, 'utf-8');
      const normalized = content.replace(/\r\n/g, '\n').trimEnd();
      return {
        path: item.relPath,
        label: item.label,
        language: item.language,
        description: item.description,
        content: normalized,
        lineCount: normalized.split('\n').length,
      };
    })
  );
  return entries;
}

export default async function HomePage() {
  const files = await loadProjectFiles();
  return <PhaseOneWorkbench files={files} folderTreeText={FOLDER_TREE_TEXT} />;
}
