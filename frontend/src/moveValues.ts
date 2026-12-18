import type { MoveEstimate } from './types';

export function formatEstimate(value: number) {
  return (value > 0 ? '+' : '') + value.toFixed(2);
}

export function estimateColor(value: number) {
  const magnitude = Math.min(1, Math.abs(value));
  const hue = value < 0 ? 48 * (1 - magnitude) : 48 + 91 * magnitude;
  return `hsl(${hue} 66% ${86 - 35 * magnitude}%)`;
}

export function destinationTiles(moves: MoveEstimate[], origin: string) {
  const groups: Record<string, MoveEstimate[]> = {};
  for (const move of moves) {
    if (origin && !move.move.startsWith(origin)) continue;
    const destination = move.move.slice(2, 4);
    (groups[destination] ??= []).push(move);
  }
  return Object.fromEntries(Object.entries(groups).map(([destination, rows]) => {
    const representative = rows.reduce((best, row) =>
      row.compliant !== best.compliant ? (row.compliant ? row : best) : row.value > best.value ? row : best);
    return [destination, { ...representative, aggregateCount: rows.length,
      hasExcluded: rows.some(row => !row.compliant) }];
  }));
}
