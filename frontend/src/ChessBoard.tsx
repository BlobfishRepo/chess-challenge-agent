import { useEffect, useRef, useState } from 'react';
import { Chessboard, type ChessboardOptions } from 'react-chessboard';
import { estimateColor, formatEstimate } from './moveValues';
import type { MoveEstimate } from './types';

type Arrow = { startSquare: string; endSquare: string; color: string };

export type BoardTheme = {
  light: string; dark: string; lastMove: string; check: string;
  circles: Record<string, string>;
};

export const CLASSIC_THEME: BoardTheme = {
  light: '#ebecd0', dark: '#779556', lastMove: 'rgba(246,246,105,.56)', check: 'radial-gradient(circle, #ff5252 0%, #e53935 34%, rgba(229,57,53,0) 72%)',
  circles: { default: 'rgba(235, 151, 42, .72)', shift: 'rgba(235, 69, 69, .72)', ctrl: 'rgba(65, 155, 82, .72)', alt: 'rgba(64, 124, 201, .72)' },
};
export const ANALYSIS_THEME: BoardTheme = { ...CLASSIC_THEME, light: '#d7d7d2', dark: '#858985' };

type Props = { id: string; fen: string; orientation: 'white' | 'black'; lastMove?: string | null; checkSquare?: string | null;
  analysis?: boolean; onMove?: (uci: string) => Promise<boolean>; onSquare?: (square: string) => void;
  overlay?: Record<string, string>; valueTiles?: Record<string, MoveEstimate> };

export function ChessBoard({ id, fen, orientation, lastMove, checkSquare, analysis = false, onMove, onSquare, overlay, valueTiles }: Props) {
  const [arrows, setArrows] = useState<Arrow[]>([]);
  const [circles, setCircles] = useState<Record<string, string>>({});
  const modifiers = useRef({ shift: false, ctrl: false, alt: false });
  const theme = analysis ? ANALYSIS_THEME : CLASSIC_THEME;
  useEffect(() => { setArrows([]); setCircles({}); }, [fen]);
  useEffect(() => {
    const update = (event: KeyboardEvent) => {
      modifiers.current = { shift: event.shiftKey, ctrl: event.ctrlKey || event.metaKey, alt: event.altKey };
      if (event.type === 'keydown' && event.key === 'Escape') { setArrows([]); setCircles({}); }
    };
    window.addEventListener('keydown', update); window.addEventListener('keyup', update);
    return () => { window.removeEventListener('keydown', update); window.removeEventListener('keyup', update); };
  }, []);
  const squareStyles: Record<string, React.CSSProperties> = {};
  if (lastMove?.length === 4) {
    squareStyles[lastMove.slice(0, 2)] = { background: theme.lastMove };
    squareStyles[lastMove.slice(2, 4)] = { background: theme.lastMove };
  }
  if (checkSquare) squareStyles[checkSquare] = { background: theme.check };
  for (const [square, color] of Object.entries(circles)) {
    squareStyles[square] = { ...squareStyles[square], boxShadow: `inset 0 0 0 clamp(4px, .7vw, 8px) ${color}`, borderRadius: '50%' };
  }
  for (const [square, color] of Object.entries(overlay ?? {})) {
    squareStyles[square] = { ...squareStyles[square], boxShadow: `inset 0 0 0 4px ${color}` };
  }
  const options: ChessboardOptions = {
    id, position: fen, boardOrientation: orientation,
    allowDragging: Boolean(onMove), allowDrawingArrows: true, arrows,
    lightSquareStyle: { backgroundColor: theme.light }, darkSquareStyle: { backgroundColor: theme.dark },
    squareStyles, boardStyle: { borderRadius: 5, boxShadow: '0 12px 30px rgba(0,0,0,.28)', overflow: 'hidden' },
    onSquareClick: ({ square }) => onSquare?.(square),
    clearArrowsOnClick: false, clearArrowsOnPositionChange: true,
    onArrowsChange: ({ arrows: next }) => setArrows(next),
    onSquareRightClick: ({ square }) => {
      const key = modifiers.current.shift ? 'shift' : modifiers.current.ctrl ? 'ctrl' : modifiers.current.alt ? 'alt' : 'default';
      setCircles((current) => current[square] ? Object.fromEntries(Object.entries(current).filter(([item]) => item !== square)) : { ...current, [square]: theme.circles[key] });
    },
    onPieceDrop: ({ piece, sourceSquare, targetSquare }) => {
      if (!targetSquare || !onMove) return false;
      const promotion = piece.pieceType.toLowerCase().endsWith('p') && (targetSquare.endsWith('1') || targetSquare.endsWith('8')) ? 'q' : '';
      void onMove(sourceSquare + targetSquare + promotion);
      return false;
    },
  };
  const files = orientation === 'white' ? 'abcdefgh' : 'hgfedcba';
  const ranks = orientation === 'white' ? '87654321' : '12345678';
  const annotationCount = arrows.length + Object.keys(circles).length;
  return <div className={`board-shell ${analysis ? 'analysis-board' : ''}`} onContextMenu={(event) => event.preventDefault()}>
    <Chessboard options={options} />
    {annotationCount > 0 && <button type="button" className="clear-board-annotations"
      onClick={() => { setArrows([]); setCircles({}); }} title="Clear board annotations (Escape)">Clear marks</button>}
    {valueTiles && <div className="move-value-grid" aria-hidden="true">
      {Object.entries(valueTiles).map(([destination, row]) => <div key={destination}
        className={`move-value-tile${row.compliant ? '' : ' excluded'}${row.hasExcluded && row.compliant ? ' mixed' : ''}`}
        style={{ gridColumn: files.indexOf(destination[0]) + 1, gridRow: ranks.indexOf(destination[1]) + 1,
          color: estimateColor(row.value) }}>
        <span>{row.compliant ? '' : '× '}{formatEstimate(row.value)}{row.terminal ? '*' : ''}</span>
      </div>)}
    </div>}
  </div>;
}
