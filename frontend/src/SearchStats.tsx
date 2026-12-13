import type { SearchReport } from './types';

export function SearchStats({ report, recorded = false, square = '' }: {
  report?: SearchReport; recorded?: boolean; square?: string;
}) {
  if (!report) return <p>{recorded ? 'No search statistics were recorded at this position.' : 'Evaluate this position to see search results.'}</p>;
  const candidates = report.candidates.filter(row => !square || row.move.startsWith(square));
  const hasStatic = report.candidates.some(row => row.static_nnue_cp != null);
  candidates.sort((a, b) => b.visits - a.visits || b.prior - a.prior);
  return <div className="search-stats">
    <p><strong>{recorded ? 'Recorded search' : 'New analysis'}</strong> · Recommended move <code>{report.move}</code></p>
    {report.simulations != null && <p>{report.simulations} simulations · root value {report.value?.toFixed(3)} for the mover</p>}
    {report.static_nnue_cp != null && <p>Static NNUE · {report.static_nnue_cp} cp for the side to move</p>}
    {!!report.excluded?.length && <p>Excluded by challenge · {report.excluded.join(', ')}</p>}
    {candidates.length > 0 && <table><thead>
      <tr><th>Move</th><th>Visits</th><th>Value</th><th>Prior</th>{hasStatic && <th>NNUE cp</th>}</tr>
    </thead><tbody>{candidates.map(row => <tr key={row.move}>
      <td><code>{row.move}</code></td><td>{row.visits}</td><td>{row.value?.toFixed(3) ?? '—'}</td>
      <td>{(row.prior * 100).toFixed(1)}%</td>{hasStatic && <td>{row.static_nnue_cp ?? '—'}</td>}
    </tr>)}</tbody></table>}
  </div>;
}
