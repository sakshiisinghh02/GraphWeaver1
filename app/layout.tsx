import type { Metadata } from 'next';
import { DM_Sans, JetBrains_Mono, Plus_Jakarta_Sans } from 'next/font/google';
import './globals.css';

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ['latin'],
  weight: ['500', '600', '700'],
  variable: '--font-display',
});

const dmSans = DM_Sans({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-body',
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-mono',
});

export const metadata: Metadata = {
  title: 'GraphRAG Phase 1 Ingestion Workbench',
  description:
    'Modular Python ArXiv ingestion pipeline, source file explorer, and live chunking verifier for LoRA and parameter-efficient fine-tuning research papers.',
  openGraph: {
    title: 'GraphRAG Phase 1 Ingestion Workbench',
    description:
      'Modular Python ArXiv ingestion pipeline, source file explorer, and live chunking verifier for LoRA and parameter-efficient fine-tuning research papers.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'GraphRAG Phase 1 Ingestion Workbench',
    description:
      'Modular Python ArXiv ingestion pipeline, source file explorer, and live chunking verifier for LoRA and parameter-efficient fine-tuning research papers.',
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${plusJakarta.variable} ${dmSans.variable} ${jetbrainsMono.variable}`}
    >
      <body
        suppressHydrationWarning
        className="bg-slate-50 text-slate-900 antialiased font-[family-name:var(--font-body)] selection:bg-blue-100 selection:text-blue-900"
      >
        {children}
      </body>
    </html>
  );
}
