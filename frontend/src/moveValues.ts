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
  const tiles: Record<string, MoveEstimate> = {};
  for (const move of moves) {
    if (origin && !move.move.startsWith(origin)) continue;
    const destination = move.move.slice(2, 4);
    const previous = tiles[destination];
    if (!previous || (move.compliant !== previous.compliant ? move.compliant : move.value > previous.value)) {
      tiles[destination] = move;
    }
  }
  return tiles;
}
