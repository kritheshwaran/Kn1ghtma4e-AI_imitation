
import { useEffect, useMemo, useState } from 'react';
import { Chess } from 'chess.js';
import { Chessboard } from 'react-chessboard';

const DARK_SQUARE = { backgroundColor: '#3b6a73' };
const LIGHT_SQUARE = { backgroundColor: '#cfe3e1' };

export default function ChessBoardPanel({
  fen,
  orientation = 'white',
  onPieceDrop,
  legalMoves = [],
  interactive = true,
}) {
  const [selectedSquare, setSelectedSquare] = useState(null);

  const game = useMemo(() => new Chess(fen), [fen]);

  useEffect(() => {
    setSelectedSquare(null);
  }, [fen, interactive]);

  const selectedPiece = selectedSquare
    ? game.get(selectedSquare)
    : null;

  const legalTargets = selectedSquare
    ? legalMoves
        .filter((move) => move.from === selectedSquare)
        .map((move) => move.to)
    : [];

  const customSquareStyles = {};

  if (selectedSquare) {
    customSquareStyles[selectedSquare] = {
      backgroundColor: 'rgba(250, 204, 21, 0.55)',
    };

    legalTargets.forEach((square) => {
      customSquareStyles[square] = {
        background: 'radial-gradient(circle, rgba(20, 20, 20, 0.3) 22%, transparent 24%)',
      };
    });
  }

  function handleSquareClick(square) {
    if (!interactive) return;

    const clickedPiece = game.get(square);

    // A selected piece can move to a legal destination.
    if (selectedSquare && legalTargets.includes(square)) {
      const pieceCode = selectedPiece
        ? `${selectedPiece.color}${selectedPiece.type.toUpperCase()}`
        : undefined;

      onPieceDrop(selectedSquare, square, pieceCode);
      setSelectedSquare(null);
      return;
    }

    // Select a piece belonging to the player whose turn it is.
    if (clickedPiece && clickedPiece.color === game.turn()) {
      setSelectedSquare(
        selectedSquare === square ? null : square
      );
      return;
    }

    setSelectedSquare(null);
  }

  function handlePieceDrop(from, to, piece) {
    setSelectedSquare(null);
    return onPieceDrop(from, to, piece);
  }

  return (
    <div className="mx-auto w-full max-w-[640px] overflow-hidden rounded-lg border border-ink-700 shadow-lg">
      <Chessboard
        id="kn1ghtma4e-board"
        position={fen}
        boardOrientation={orientation}
        arePiecesDraggable={interactive}
        onPieceDrop={handlePieceDrop}
        onSquareClick={handleSquareClick}
        customSquareStyles={customSquareStyles}
        customDarkSquareStyle={DARK_SQUARE}
        customLightSquareStyle={LIGHT_SQUARE}
        animationDuration={150}
      />
    </div>
  );
}
