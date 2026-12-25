import { useEffect, useRef } from 'react';

/** Move list in standard "1. e4 e5" rows. `moves` is an array of SAN strings. */
export default function MoveHistory({ moves, activePly = null, onSelectPly }) {
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'nearest' });
  }, [moves.length, activePly]);

  const rows = [];
  for (let i = 0; i < moves.length; i += 2) {
    rows.push({ number: i / 2 + 1, white: moves[i], black: moves[i + 1], ply: i + 1 });
  }

  function cell(san, ply) {
    if (!san) return <span />;
    const isActive = activePly === ply;
    const base = 'rounded px-2 py-0.5 text-left';
    if (!onSelectPly) return <span className={base}>{san}</span>;
    return (
      <button
        type="button"
        onClick={() => onSelectPly(ply)}
        className={`${base} hover:bg-ink-700 ${isActive ? 'bg-accent-500/20 text-accent-300' : ''}`}
      >
        {san}
      </button>
    );
  }

  return (
    <div className="max-h-72 min-h-[8rem] overflow-y-auto rounded-lg border border-ink-700 bg-ink-950 p-2 font-mono text-sm">
      {rows.length === 0 ? (
        <p className="p-2 text-ink-400">No moves yet.</p>
      ) : (
        <div className="grid grid-cols-[2rem_1fr_1fr] items-center gap-y-0.5">
          {rows.map((row) => (
            <div key={row.number} className="contents">
              <span className="text-ink-400">{row.number}.</span>
              {cell(row.white, row.ply)}
              {cell(row.black, row.ply + 1)}
            </div>
          ))}
        </div>
      )}
      <div ref={endRef} />
    </div>
  );
}
