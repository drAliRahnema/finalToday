import type { A11ySettings, Lang, MethodRow, TokenRow } from '../types';
import { tokenChipStyle } from '../lib/a11y';
import type { Palette } from '../lib/a11y';
import { Badge, cx } from './ui';

function displayText(text: string): string {
  if (text === '\n' || text === '⏎') return '⏎';
  if (text.trim() === '') return text.includes('\n') ? '⏎' : '␣';
  return text;
}

export function TokenView({
  tokens,
  lang,
  a11y,
  palette,
  mode,
  method,
  selectedIndex,
  onSelect,
}: {
  tokens: TokenRow[];
  lang: Lang;
  a11y: A11ySettings;
  palette: Palette;
  mode: 'oracle' | 'method';
  method?: MethodRow | null;
  selectedIndex: number | null;
  onSelect?: (i: number) => void;
}) {
  const isFa = lang === 'fa';
  const clamp = (v: number) => Math.max(0, Math.min(1, v));
  return (
    <div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-slate-400 mb-3">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-sm border" style={{ background: palette.sink, borderColor: palette.sink }} />
          {a11y.symbols && <span>★</span>}
          {isFa ? 'توکن sink' : 'Sink token'}
        </span>
        {mode === 'oracle' && <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-sm border" style={{ background: palette.accent, borderColor: palette.accent }} />
          {isFa ? 'میزان اهمیت (رنگ پررنگ‌تر = مهم‌تر)' : 'Importance (darker = higher)'}
        </span>}
        <span className="inline-flex items-center gap-1.5">
          {a11y.symbols ? <span className="text-emerald-300">✓</span> : <span className="w-3 h-3 rounded-full" style={{ background: palette.kept }} />}
          {isFa ? 'در مجموعهٔ نگه‌داشته' : 'In keep set'}
        </span>
        <span className="inline-flex items-center gap-1.5">
          {a11y.symbols ? <span className="text-slate-500">✗</span> : <span className="w-3 h-3 rounded-full" style={{ background: palette.removed }} />}
          {isFa ? 'حذف‌شده در سهمیه' : 'Removed at budget'}
        </span>
        {mode === 'method' && method?.has_scores && (
          <Badge tone="amber">{isFa ? 'رنگ = نمرهٔ روش' : 'Colour = method score'}</Badge>
        )}
      </div>

      <div
        dir="auto"
        className="flex flex-wrap gap-1.5 max-h-[420px] overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/60 p-3"
      >
        {tokens.map((tok) => {
          const scoreRect = mode === 'method' && method ? clamp(method.scores[tok.i] ?? 0) : clamp(tok.normalized);
          const kept = mode === 'method' && method ? Boolean(method.keep[tok.i]) : tok.kept_by_oracle;
          const mismatch = mode === 'method' && method ? Boolean(method.keep[tok.i]) !== tok.kept_by_oracle : false;
          const selected = selectedIndex === tok.i;
          return (
            <button
              key={tok.i}
              type="button"
              aria-pressed={selected}
              aria-label={`#${tok.i + 1} ${displayText(tok.text)} · ${kept ? (isFa ? 'حفظ شد' : 'kept') : (isFa ? 'حذف شد' : 'removed')} · KL ${tok.importance.toFixed(4)}`}
              onClick={() => onSelect?.(tok.i)}
              style={tokenChipStyle(palette, scoreRect, {
                sink: tok.is_sink,
                mismatch,
                selected,
                keep: kept,
              })}
              title={`#${tok.i + 1} · ${tok.text} · KL=${tok.importance.toFixed(4)} · ${kept ? (isFa ? 'حفظ شد' : 'kept') : (isFa ? 'حذف شد' : 'removed')}`}
              className={cx(
                'group inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-xs leading-snug transition-all cursor-pointer max-w-[260px]',
                !kept && 'border-dashed',
                selected && 'ring-2',
              )}
            >
              <span className="ltr-nums text-[9px] opacity-50 select-none">{tok.i + 1}</span>
              <span className="truncate">{displayText(tok.text)}</span>
              {a11y.symbols && (
                <span className={cx('text-[10px] leading-none', kept ? 'text-emerald-200' : 'text-slate-300/80')}>
                  {tok.is_sink ? '★' : kept ? '✓' : '✗'}
                </span>
              )}
            </button>
          );
        })}
        {tokens.length === 0 && (
          <span className="text-xs text-slate-500 px-1 py-2">{isFa ? 'توکنی برای نمایش نیست.' : 'No tokens to display.'}</span>
        )}
      </div>
    </div>
  );
}
