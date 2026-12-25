import { useCallback, useRef, useState } from 'react';
import { Chess } from 'chess.js';

function describeStatus(game) {
  const turn = game.turn() === 'w' ? 'White' : 'Black';
  const other = game.turn() === 'w' ? 'Black' : 'White';

  if (game.isCheckmate()) return `Checkmate. ${other} wins.`;
  if (game.isStalemate()) return 'Draw by stalemate.';
  if (game.isInsufficientMaterial()) return 'Draw by insufficient material.';
  if (game.isThreefoldRepetition()) return 'Draw by threefold repetition.';
  if (game.isDraw()) return 'Draw.';
  return game.inCheck() ? `${turn} to move (in check).` : `${turn} to move.`;
}

function takeSnapshot(game) {
  return {
    fen: game.fen(),
    turn: game.turn(), // 'w' or 'b'
    history: game.history(),
    isGameOver: game.isGameOver(),
    statusText: describeStatus(game),
  };
}

/** Local chess game state powered by chess.js. */
export default function useChessGame() {
  const gameRef = useRef(new Chess());
  const [snapshot, setSnapshot] = useState(() => takeSnapshot(gameRef.current));

  const sync = useCallback(() => setSnapshot(takeSnapshot(gameRef.current)), []);

  /** Returns true if the move was legal and played. */
  const makeMove = useCallback(
    (from, to, promotion) => {
      try {
        gameRef.current.move({ from, to, promotion });
      } catch {
        return false;
      }
      sync();
      return true;
    },
    [sync],
  );

  const getLegalMoves = useCallback(() => gameRef.current.moves({ verbose: true }), []);

  /** Undo up to `plies` half-moves. */
  const undo = useCallback(
    (plies = 1) => {
      for (let i = 0; i < plies; i += 1) {
        if (!gameRef.current.undo()) break;
      }
      sync();
    },
    [sync],
  );

  const reset = useCallback(() => {
    gameRef.current = new Chess();
    sync();
  }, [sync]);

  return { ...snapshot, makeMove, getLegalMoves, undo, reset };
}
