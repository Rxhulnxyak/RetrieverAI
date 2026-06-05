'use client';

import React from 'react';

export function SourceCitations({ sources }: { sources: any[] }) {
  if (!sources || sources.length === 0) return null;

  return (
    <div className="bg-slate-900 rounded-lg p-6 border border-slate-800">
      <h3 className="text-lg font-semibold mb-4 text-slate-200">Sources</h3>
      <div className="space-y-4">
        {sources.map((source, index) => (
          <div key={index} className="p-4 bg-slate-800/50 rounded-md border border-slate-700">
            <div className="flex justify-between items-center mb-2">
              <span className="text-xs font-medium bg-blue-500/20 text-blue-400 px-2 py-1 rounded">
                Source {index + 1}
              </span>
              <span className="text-xs text-slate-400">
                Score: {(source.score * 100).toFixed(1)}%
              </span>
            </div>
            <p className="text-sm text-slate-300 line-clamp-3">
              {source.content}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
