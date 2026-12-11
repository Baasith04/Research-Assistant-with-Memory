"use client";

import type { ReactNode } from "react";

function isSafeHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const tokens: ReactNode[] = [];
  const pattern =
    /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\(([^)]+)\))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let idx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(text.slice(lastIndex, match.index));
    }
    const full = match[0];
    if (full.startsWith("`") && full.endsWith("`")) {
      tokens.push(
        <code
          key={`${keyPrefix}-code-${idx++}`}
          className="rounded bg-[var(--surface-sand)] px-1.5 py-0.5 font-mono text-[12px] text-[var(--text-primary)]"
        >
          {full.slice(1, -1)}
        </code>
      );
    } else if (full.startsWith("**") && full.endsWith("**")) {
      tokens.push(
        <strong key={`${keyPrefix}-b-${idx++}`} className="font-semibold">
          {full.slice(2, -2)}
        </strong>
      );
    } else if (full.startsWith("*") && full.endsWith("*")) {
      tokens.push(
        <em key={`${keyPrefix}-i-${idx++}`} className="italic">
          {full.slice(1, -1)}
        </em>
      );
    } else if (full.startsWith("[")) {
      const linkMatch = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(full);
      if (linkMatch && isSafeHttpUrl(linkMatch[2])) {
        tokens.push(
          <a
            key={`${keyPrefix}-a-${idx++}`}
            href={linkMatch[2]}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-[var(--accent-primary)] underline underline-offset-2"
          >
            {linkMatch[1]}
          </a>
        );
      } else {
        tokens.push(full);
      }
    }
    lastIndex = match.index + full.length;
  }

  if (lastIndex < text.length) {
    tokens.push(text.slice(lastIndex));
  }
  return tokens;
}

export function MarkdownContent({ content }: { content: string }) {
  const segments = content.split(/(```[\s\S]*?```)/g);

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-[var(--text-primary)]">
      {segments.map((segment, segIdx) => {
        if (!segment) return null;

        if (segment.startsWith("```") && segment.endsWith("```")) {
          const inner = segment.slice(3, -3);
          const firstNewline = inner.indexOf("\n");
          const lang =
            firstNewline > -1 ? inner.slice(0, firstNewline).trim() : "";
          const code =
            firstNewline > -1 ? inner.slice(firstNewline + 1) : inner;
          return (
            <div
              key={`codeblock-${segIdx}`}
              className="overflow-x-auto rounded-lg border border-[var(--border-subtle)] bg-[#232524] p-3 text-xs text-[#f3f2ee]"
            >
              {lang && (
                <p className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-[#a5a39c]">
                  {lang}
                </p>
              )}
              <pre className="font-mono whitespace-pre">{code}</pre>
            </div>
          );
        }

        const lines = segment.split("\n");
        const blocks: ReactNode[] = [];
        let listItems: { ordered: boolean; items: string[] } | null = null;

        const flushList = (keySuffix: number) => {
          if (!listItems) return;
          const Tag = listItems.ordered ? "ol" : "ul";
          blocks.push(
            <Tag
              key={`list-${segIdx}-${keySuffix}`}
              className={`space-y-1 pl-5 ${
                listItems.ordered ? "list-decimal" : "list-disc"
              }`}
            >
              {listItems.items.map((item, liIdx) => (
                <li key={liIdx}>{renderInline(item, `li-${segIdx}-${keySuffix}-${liIdx}`)}</li>
              ))}
            </Tag>
          );
          listItems = null;
        };

        lines.forEach((rawLine, lineIdx) => {
          const line = rawLine.trimEnd();
          const trimmed = line.trim();

          if (!trimmed) {
            flushList(lineIdx);
            return;
          }

          const ulMatch = /^[-*]\s+(.+)$/.exec(trimmed);
          const olMatch = /^\d+\.\s+(.+)$/.exec(trimmed);

          if (ulMatch) {
            if (listItems && listItems.ordered) flushList(lineIdx);
            if (!listItems) listItems = { ordered: false, items: [] };
            listItems.items.push(ulMatch[1]);
            return;
          }
          if (olMatch) {
            if (listItems && !listItems.ordered) flushList(lineIdx);
            if (!listItems) listItems = { ordered: true, items: [] };
            listItems.items.push(olMatch[1]);
            return;
          }

          flushList(lineIdx);

          if (trimmed.startsWith("### ")) {
            blocks.push(
              <h4
                key={`h3-${segIdx}-${lineIdx}`}
                className="pt-1 text-sm font-semibold text-[var(--text-primary)]"
              >
                {renderInline(trimmed.slice(4), `h3-${segIdx}-${lineIdx}`)}
              </h4>
            );
          } else if (trimmed.startsWith("## ")) {
            blocks.push(
              <h3
                key={`h2-${segIdx}-${lineIdx}`}
                className="font-editorial pt-1 text-base font-medium text-[var(--text-primary)]"
              >
                {renderInline(trimmed.slice(3), `h2-${segIdx}-${lineIdx}`)}
              </h3>
            );
          } else if (trimmed.startsWith("# ")) {
            blocks.push(
              <h2
                key={`h1-${segIdx}-${lineIdx}`}
                className="font-editorial pt-1 text-lg font-medium text-[var(--text-primary)]"
              >
                {renderInline(trimmed.slice(2), `h1-${segIdx}-${lineIdx}`)}
              </h2>
            );
          } else {
            blocks.push(
              <p key={`p-${segIdx}-${lineIdx}`}>
                {renderInline(trimmed, `p-${segIdx}-${lineIdx}`)}
              </p>
            );
          }
        });

        flushList(lines.length);
        return (
          <div key={`seg-${segIdx}`} className="space-y-2">
            {blocks}
          </div>
        );
      })}
    </div>
  );
}
