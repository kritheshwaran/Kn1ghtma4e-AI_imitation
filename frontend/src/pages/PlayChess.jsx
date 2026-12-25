
import { useEffect, useState } from 'react';

import BotSelector from '../components/chess/BotSelector.jsx';
import ChessBoardPanel from '../components/chess/ChessBoardPanel.jsx';
import MoveHistory from '../components/chess/MoveHistory.jsx';
import PageHeader from '../components/common/PageHeader.jsx';
import useChessGame from '../hooks/useChessGame.js';
import { predictMoves } from '../services/api.js';

const DEFAULT_OPPONENT = 'random';
const DEFAULT_SIDE = 'white';
const BOT_DELAY_MS = 450;

export default function PlayChess() {
  const game = useChessGame();

  const {
    fen,
    turn,
    history,
    isGameOver,
    statusText,
    makeMove,
    getLegalMoves,
    undo,
    reset,
  } = game;

  const [opponent, setOpponent] = useState(DEFAULT_OPPONENT);
  const [playerSide, setPlayerSide] = useState(DEFAULT_SIDE);
  const [flipped, setFlipped] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [botError, setBotError] = useState('');
  const [botNotice, setBotNotice] = useState('');

  const playerTurnChar = playerSide === 'white' ? 'w' : 'b';

  const vsBot = opponent !== 'human';

  const orientation = flipped
    ? (playerSide === 'white' ? 'black' : 'white')
    : playerSide;

  // Random bot
  useEffect(() => {
    if (
      opponent !== 'random' ||
      isGameOver ||
      turn === playerTurnChar
    ) {
      return undefined;
    }

    const timer = setTimeout(() => {
      const moves = getLegalMoves();

      if (moves.length === 0) return;

      const pick = moves[Math.floor(Math.random() * moves.length)];

      makeMove(pick.from, pick.to, pick.promotion);
    }, BOT_DELAY_MS);

    return () => clearTimeout(timer);
  }, [
    opponent,
    isGameOver,
    turn,
    playerTurnChar,
    fen,
    getLegalMoves,
    makeMove,
  ]);

  // Krith 700 prediction bot
  useEffect(() => {
    if (
      opponent !== 'krith_700' ||
      isGameOver ||
      turn === playerTurnChar
    ) {
      return undefined;
    }

    const controller = new AbortController();

    async function playModelMove() {
      setIsThinking(true);
      setBotError('');
      setBotNotice('');

      try {
        const response = await predictMoves(
          fen,
          5,
          { signal: controller.signal }
        );

        if (controller.signal.aborted) return;

        const bestMove = response.predictions?.[0];

        if (!bestMove) {
          throw new Error('Krith 700 returned no legal predictions.');
        }

        if (response.fallback_used) {
          setBotNotice(
            'Krith 700 has no learned move for this position, so it played an arbitrary legal move. This is not a prediction of your style.'
          );
        }

        const uci = bestMove.uci;

        const from = uci.slice(0, 2);
        const to = uci.slice(2, 4);
        const promotion = uci.length === 5 ? uci[4] : undefined;

        const success = makeMove(from, to, promotion);

        if (!success) {
          throw new Error('Krith 700 returned an invalid move.');
        }
      } catch (error) {
        if (error.name !== 'AbortError') {
          setBotError(error.message || 'Krith 700 prediction failed.');
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsThinking(false);
        }
      }
    }

    playModelMove();

    return () => controller.abort();
  }, [
    opponent,
    fen,
    turn,
    playerTurnChar,
    isGameOver,
    makeMove,
  ]);

  function handleDrop(from, to, piece) {
    if (isGameOver || isThinking) return false;

    if (vsBot && turn !== playerTurnChar) return false;

    const isWhitePawn = piece === 'wP' && to[1] === '8';
    const isBlackPawn = piece === 'bP' && to[1] === '1';

    const promotion =
      isWhitePawn || isBlackPawn ? 'q' : undefined;

    return makeMove(from, to, promotion);
  }

  function handleNewGame() {
    setBotError('');
    setBotNotice('');
    reset();
  }

  function handleResetAll() {
    setOpponent(DEFAULT_OPPONENT);
    setPlayerSide(DEFAULT_SIDE);
    setFlipped(false);
    setBotError('');
    setBotNotice('');
    reset();
  }

  function handleUndo() {
    const plies =
      vsBot && turn === playerTurnChar ? 2 : 1;

    setBotError('');
    setBotNotice('');
    undo(plies);
  }

  function handleOpponentChange(id) {
    setOpponent(id);
    setBotError('');
    setBotNotice('');
    setIsThinking(false);
    reset();
  }

  function handleSideChange(side) {
    setPlayerSide(side);
    setFlipped(false);
    setBotError('');
    setBotNotice('');
    reset();
  }

  const boardInteractive =
    !isGameOver &&
    !isThinking &&
    (!vsBot || turn === playerTurnChar);

  return (
    <div>
      <PageHeader
        title="Play Chess"
        subtitle="Play against your personal chess AI or another player."
      />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <section aria-label="Chessboard">
          <ChessBoardPanel
            fen={fen}
            orientation={orientation}
            onPieceDrop={handleDrop}
            interactive={boardInteractive}
          />

          <p
            className={`mt-4 text-center text-sm font-medium ${
              isGameOver ? 'text-warn-400' : 'text-ink-200'
            }`}
            role="status"
          >
            {isThinking
              ? 'Krith 700 is thinking...'
              : statusText}
          </p>

          {botNotice && !botError && (
            <p className="mt-2 text-center text-sm text-warn-400" role="status">
              {botNotice}
            </p>
          )}

          {botError && (
            <p className="mt-2 text-center text-sm text-red-400" role="alert">
              {botError}
            </p>
          )}

          <p className="mt-1 text-center text-xs text-ink-400">
            Pawns promote to a queen automatically.
          </p>
        </section>

        <aside className="flex flex-col gap-4">
          <div className="card flex flex-col gap-5">
            <BotSelector
              value={opponent}
              onChange={handleOpponentChange}
            />

            <fieldset>
              <legend className="mb-2 text-sm font-medium text-white">
                Your side
              </legend>

              <div className="inline-flex rounded-lg border border-ink-700 p-1">
                {['white', 'black'].map((side) => (
                  <button
                    key={side}
                    type="button"
                    onClick={() => handleSideChange(side)}
                    className={`rounded-md px-3 py-1.5 text-sm font-medium capitalize ${
                      playerSide === side
                        ? 'bg-ink-700 text-white'
                        : 'text-ink-300 hover:text-white'
                    }`}
                  >
                    {side}
                  </button>
                ))}
              </div>

              {!vsBot && (
                <p className="mt-1 text-xs text-ink-400">
                  Both players use this board.
                </p>
              )}
            </fieldset>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                className="btn-primary"
                onClick={handleNewGame}
              >
                New Game
              </button>

              <button
                type="button"
                className="btn-secondary"
                onClick={handleResetAll}
              >
                Reset
              </button>

              <button
                type="button"
                className="btn-secondary"
                onClick={handleUndo}
                disabled={history.length === 0 || isThinking}
              >
                Undo
              </button>

              <button
                type="button"
                className="btn-secondary"
                onClick={() => setFlipped((f) => !f)}
              >
                Flip board
              </button>
            </div>

            <p className="-mt-2 text-xs text-ink-400">
              New Game keeps your settings. Reset restores defaults.
            </p>
          </div>

          <div className="card">
            <h2 className="mb-3 text-sm font-medium text-white">
              Move history
            </h2>

            <MoveHistory moves={history} />
          </div>

          <div className="card">
            <h2 className="text-sm font-medium text-white">
              Personal AI models
            </h2>

            <p className="mt-2 text-xs text-green-400">
              Krith 700 — Available
            </p>

            <p className="mt-1 text-xs text-ink-400">
              Krith 1500 — Coming soon
            </p>
          </div>
        </aside>
      </div>
    </div>
  );
}
