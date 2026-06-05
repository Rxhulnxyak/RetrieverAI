'use client';

import React from 'react';

export function LatencyMetrics({ metrics }: { metrics: any }) {
  if (!metrics) return null;

  return (
    <div className="bg-slate-900 rounded-lg p-6 border border-slate-800">
      <h3 className="text-lg font-semibold mb-4 text-slate-200">System Latency</h3>
      
      <div className="space-y-3">
        <MetricRow label="Query Expansion" value={metrics.query_expansion_ms} />
        <MetricRow label="Retrieval (Hybrid)" value={metrics.retrieval_ms} />
        <MetricRow label="Cross-Encoder Re-rank" value={metrics.reranking_ms} />
        <MetricRow label="Generation (TTFT)" value={metrics.generation_ms} />
        
        <div className="pt-3 mt-3 border-t border-slate-800">
          <MetricRow 
            label="Total Request Time" 
            value={metrics.total_ms} 
            isTotal 
          />
        </div>
      </div>
    </div>
  );
}

function MetricRow({ label, value, isTotal = false }: { label: string; value: number; isTotal?: boolean }) {
  if (value === undefined) return null;
  
  return (
    <div className={`flex justify-between items-center ${isTotal ? 'text-blue-400 font-bold' : 'text-slate-300'}`}>
      <span className="text-sm">{label}</span>
      <span className="text-sm font-mono">{value.toFixed(1)} ms</span>
    </div>
  );
}
