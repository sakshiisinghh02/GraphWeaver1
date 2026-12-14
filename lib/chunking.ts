export interface ArxivPaper {
  paper_id: string;
  title: string;
  published_year: number;
  published_date: string;
  authors: string[];
  summary: string;
  pdf_url: string;
  abs_url: string;
}

export interface ChunkRecord {
  paper_id: string;
  title: string;
  published_year: number;
  chunk_id: string;
  text: string;
}

export interface CleaningDiagnostics {
  originalWordCount: number;
  cleanedWordCount: number;
  hyphenArtifactsFixed: number;
  referencesStripped: boolean;
  strippedCharCount: number;
}

const REFERENCES_HEADING_REGEX =
  /^[ \t]*(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+)?(?:references|bibliography)\s*$/gim;

const HYPHEN_LINEBREAK_REGEX = /([A-Za-z])-\s*\n\s*([A-Za-z])/g;

export function sanitizePaperId(shortId: string): string {
  return shortId
    .trim()
    .replace(/\//g, '_')
    .replace(/[^A-Za-z0-9._-]/g, '_');
}

export function cleanExtractedText(rawText: string): {
  cleanedText: string;
  diagnostics: CleaningDiagnostics;
} {
  const normalized = rawText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .replace(/\u00ad/g, '')
    .replace(/\x00/g, '');

  const originalWords = normalized.trim() ? normalized.trim().split(/\s+/).length : 0;

  // Match References / Bibliography standalone heading after first 25% of text when possible
  const matches = Array.from(normalized.matchAll(REFERENCES_HEADING_REGEX));
  let withoutReferences = normalized;
  let referencesStripped = false;
  let strippedCharCount = 0;

  if (matches.length > 0) {
    const minOffset = Math.floor(normalized.length * 0.25);
    const bodyMatches = matches.filter((m) => (m.index ?? 0) >= minOffset);
    const cutoff = bodyMatches.length > 0 ? bodyMatches[bodyMatches.length - 1] : matches[matches.length - 1];
    if (cutoff.index !== undefined) {
      withoutReferences = normalized.slice(0, cutoff.index).trimEnd();
      referencesStripped = true;
      strippedCharCount = normalized.length - withoutReferences.length;
    }
  }

  let hyphenArtifactsFixed = 0;
  const dehyphenated = withoutReferences.replace(HYPHEN_LINEBREAK_REGEX, (_match, left: string, right: string) => {
    hyphenArtifactsFixed += 1;
    return `${left}${right}`;
  });

  const cleanedText = dehyphenated
    .replace(/[ \t]+/g, ' ')
    .replace(/\n+/g, ' ')
    .replace(/\s{2,}/g, ' ')
    .trim();

  const cleanedWordCount = cleanedText ? cleanedText.split(/\s+/).length : 0;

  return {
    cleanedText,
    diagnostics: {
      originalWordCount: originalWords,
      cleanedWordCount,
      hyphenArtifactsFixed,
      referencesStripped,
      strippedCharCount,
    },
  };
}

export function chunkPaperText(
  paper: Pick<ArxivPaper, 'paper_id' | 'title' | 'published_year'>,
  cleanedText: string,
  chunkSizeWords = 600,
  overlapWords = 100
): ChunkRecord[] {
  const safeSize = Math.max(50, Math.min(2000, Math.floor(chunkSizeWords)));
  const safeOverlap = Math.max(0, Math.min(safeSize - 1, Math.floor(overlapWords)));
  const words = cleanedText ? cleanedText.split(/\s+/).filter(Boolean) : [];
  if (words.length === 0) return [];

  const step = safeSize - safeOverlap;
  const chunks: ChunkRecord[] = [];
  let index = 1;

  for (let start = 0; start < words.length; start += step) {
    const end = start + safeSize;
    const window = words.slice(start, end);
    if (window.length === 0) break;

    chunks.push({
      paper_id: paper.paper_id,
      title: paper.title,
      published_year: paper.published_year,
      chunk_id: `${sanitizePaperId(paper.paper_id)}_chunk_${String(index).padStart(4, '0')}`,
      text: window.join(' '),
    });

    index += 1;
    if (end >= words.length) break;
  }

  return chunks;
}
