import { NextRequest, NextResponse } from 'next/server';
import type { ArxivPaper } from '@/lib/chunking';

const DEFAULT_QUERY = 'LoRA and parameter-efficient fine-tuning';
const ARXIV_API_ENDPOINT = 'https://export.arxiv.org/api/query';

function decodeXmlEntities(input: string): string {
  return input
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, '&');
}

function normalizeWhitespace(input: string): string {
  return input.replace(/\s+/g, ' ').trim();
}

function extractTag(block: string, tagName: string): string {
  const regex = new RegExp(`<${tagName}(?:\\s[^>]*)?>([\\s\\S]*?)</${tagName}>`, 'i');
  const match = block.match(regex);
  return match ? normalizeWhitespace(decodeXmlEntities(match[1])) : '';
}

function toSafeArxivUrl(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.hostname === 'arxiv.org' || parsed.hostname === 'export.arxiv.org') {
      parsed.protocol = 'https:';
      return parsed.toString();
    }
  } catch {
    // Ignore malformed URLs
  }
  return '';
}

function parseArxivAtom(xml: string): ArxivPaper[] {
  const entries = xml.match(/<entry>[\s\S]*?<\/entry>/gi) ?? [];
  const papers: ArxivPaper[] = [];

  for (const entry of entries) {
    const rawId = extractTag(entry, 'id');
    const shortIdMatch = rawId.match(/arxiv\.org\/abs\/(.+)$/i);
    const paperId = shortIdMatch ? shortIdMatch[1].trim() : rawId;
    if (!paperId) continue;

    const title = extractTag(entry, 'title');
    const summary = extractTag(entry, 'summary');
    const published = extractTag(entry, 'published');
    const publishedYear = /^\d{4}/.test(published) ? Number.parseInt(published.slice(0, 4), 10) : 0;

    const authorMatches = Array.from(
      entry.matchAll(/<author>[\s\S]*?<name>([\s\S]*?)<\/name>[\s\S]*?<\/author>/gi)
    );
    const authors = authorMatches.map((m) => normalizeWhitespace(decodeXmlEntities(m[1]))).filter(Boolean);

    const pdfLinkMatch = entry.match(/<link[^>]*title="pdf"[^>]*href="([^"]+)"/i)
      ?? entry.match(/<link[^>]*href="([^"]+)"[^>]*title="pdf"/i);

    const absUrl = toSafeArxivUrl(rawId);
    const pdfUrl = pdfLinkMatch
      ? toSafeArxivUrl(decodeXmlEntities(pdfLinkMatch[1]))
      : toSafeArxivUrl(`https://arxiv.org/pdf/${paperId}.pdf`);

    papers.push({
      paper_id: paperId,
      title: title || 'Untitled Paper',
      published_year: publishedYear,
      published_date: published.slice(0, 10),
      authors,
      summary,
      pdf_url: pdfUrl,
      abs_url: absUrl,
    });
  }

  return papers;
}

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const rawQuery = (searchParams.get('q') ?? DEFAULT_QUERY).trim();
  const rawMax = searchParams.get('maxResults') ?? '15';

  // Strict input validation
  const sanitizedQuery = rawQuery.replace(/[\x00-\x1F\x7F]/g, '').slice(0, 200);
  if (!sanitizedQuery) {
    return NextResponse.json({ error: 'Search query must not be empty.' }, { status: 400 });
  }

  const parsedMax = Number.parseInt(rawMax, 10);
  const maxResults = Number.isFinite(parsedMax) ? Math.max(1, Math.min(25, parsedMax)) : 15;

  const params = new URLSearchParams({
    search_query: `all:${sanitizedQuery}`,
    start: '0',
    max_results: String(maxResults),
    sortBy: 'relevance',
    sortOrder: 'descending',
  });

  try {
    const upstreamResponse = await fetch(`${ARXIV_API_ENDPOINT}?${params.toString()}`, {
      method: 'GET',
      headers: {
        Accept: 'application/atom+xml',
        'User-Agent': 'GraphRAG-Phase1-Ingestion-Verifier/1.0',
      },
      signal: AbortSignal.timeout(12000),
      cache: 'no-store',
    });

    if (!upstreamResponse.ok) {
      return NextResponse.json(
        { error: `ArXiv API returned HTTP ${upstreamResponse.status}.` },
        { status: 502 }
      );
    }

    const xmlText = await upstreamResponse.text();
    const papers = parseArxivAtom(xmlText);

    return NextResponse.json({
      query: sanitizedQuery,
      maxResults,
      count: papers.length,
      papers,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Failed to reach ArXiv API.';
    return NextResponse.json(
      { error: `Unable to fetch papers from ArXiv: ${message}` },
      { status: 502 }
    );
  }
}
