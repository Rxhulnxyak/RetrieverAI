'use client';

import { useState } from 'react';
import { SourceCitations } from './SourceCitations';
import { LatencyMetrics } from './LatencyMetrics';

export function QueryInterface() {
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [metrics, setMetrics] = useState(null);
  const [sources, setSources] = useState([]);

  const handleQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    setIsLoading(true);
    setAnswer('');

    try {
      const response = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          top_k: 5,
          use_expansion: true,
          streaming: true,
        }),
      });

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let fullAnswer = '';

      while (true) {
        if (!reader) break;
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n');

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6));
              if (data.token) {
                fullAnswer += data.token;
                setAnswer(fullAnswer);
              }
            } catch (e) {
                // ignore
            }
          }
        }
      }
    } catch (err) {
      console.error('Query failed:', err);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-gray-900 to-gray-950 text-white">
      <div className="max-w-6xl mx-auto p-8">
        <h1 className="text-4xl font-bold mb-2">🔍 RetrieverAI</h1>
        <p className="text-gray-400 mb-8">
          Advanced RAG with hybrid search, re-ranking, and explainability
        </p>

        <form onSubmit={handleQuery} className="mb-8">
          <div className="flex gap-2">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a question..."
              className="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-4 py-3
                        text-white focus:outline-none focus:border-blue-500"
              disabled={isLoading}
            />
            <button
              type="submit"
              disabled={isLoading}
              className="bg-blue-600 hover:bg-blue-700 px-6 py-3 rounded-lg
                        font-semibold transition disabled:opacity-50"
            >
              {isLoading ? 'Searching...' : 'Search'}
            </button>
          </div>
        </form>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2">
            {answer && (
              <div className="bg-gray-800 rounded-lg p-6 border border-gray-700">
                <h2 className="text-lg font-semibold mb-4">Answer</h2>
                <div className="text-gray-300 leading-relaxed">{answer}</div>
              </div>
            )}
          </div>

          <div className="space-y-4">
            {sources.length > 0 && (
              <SourceCitations sources={sources} />
            )}

            {metrics && (
              <LatencyMetrics metrics={metrics} />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
