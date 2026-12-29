import { useId } from 'react';
import type { ButtonHTMLAttributes, CSSProperties, InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from 'react';
import { AlertTriangle, CheckCircle2, Info, Loader2, X } from 'lucide-react';

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(' ');
}

/* ------------------------------------------------------------------ Card */
export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
  style,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <section className={cx('fk-card rounded-2xl border border-slate-800/80 bg-slate-900/45 backdrop-blur-sm shadow-lg shadow-black/20', className)} style={style}>
      {(title || subtitle || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 px-4 sm:px-5 pt-4 pb-3 border-b border-slate-800/70">
          <div className="min-w-0">
            {title && <h2 className="text-sm sm:text-base font-bold text-slate-100">{title}</h2>}
            {subtitle && <p className="text-xs text-slate-400 mt-0.5 leading-relaxed">{subtitle}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2 min-w-0 max-w-full">{actions}</div>}
        </header>
      )}
      <div className="p-4 sm:p-5">{children}</div>
    </section>
  );
}

/* ------------------------------------------------------------------ Badge */
type Tone = 'green' | 'amber' | 'red' | 'slate' | 'violet' | 'blue' | 'cyan';
const TONE_CLASS: Record<Tone, string> = {
  green: 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30',
  amber: 'bg-amber-500/12 text-amber-300 border-amber-500/30',
  red: 'bg-rose-500/12 text-rose-300 border-rose-500/30',
  slate: 'bg-slate-800/70 text-slate-300 border-slate-700',
  violet: 'bg-violet-500/12 text-violet-300 border-violet-500/30',
  blue: 'bg-sky-500/12 text-sky-300 border-sky-500/30',
  cyan: 'bg-cyan-500/12 text-cyan-300 border-cyan-500/30',
};

export function Badge({ children, tone = 'slate', className }: { children: ReactNode; tone?: Tone; className?: string }) {
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-semibold leading-snug max-w-full', TONE_CLASS[tone], className)}>
      {children}
    </span>
  );
}

/* ------------------------------------------------------------------ Button */
type BtnVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'outline';
type BtnSize = 'sm' | 'md' | 'lg';
const VARIANT_CLASS: Record<BtnVariant, string> = {
  primary:
    'bg-gradient-to-l from-indigo-600 to-violet-600 text-white hover:from-indigo-500 hover:to-violet-500 border border-indigo-400/30 shadow-lg shadow-indigo-950/50',
  secondary: 'bg-slate-800 text-slate-100 hover:bg-slate-700 border border-slate-700',
  ghost: 'bg-transparent text-slate-300 hover:bg-slate-800/70 border border-transparent',
  danger: 'bg-rose-600/15 text-rose-200 hover:bg-rose-600/25 border border-rose-500/30',
  outline: 'bg-slate-900/60 text-slate-200 hover:bg-slate-800 border border-slate-700',
};
const SIZE_CLASS: Record<BtnSize, string> = {
  sm: 'px-2.5 py-1.5 text-xs rounded-lg gap-1.5',
  md: 'px-3.5 py-2 text-xs rounded-xl gap-2',
  lg: 'px-4 py-2.5 text-sm rounded-xl gap-2',
};

export function Button({
  variant = 'secondary',
  size = 'md',
  loading = false,
  icon,
  children,
  className,
  disabled,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: BtnVariant;
  size?: BtnSize;
  loading?: boolean;
  icon?: ReactNode;
}) {
  return (
    <button
      {...rest}
      aria-busy={loading || undefined}
      disabled={disabled || loading}
      className={cx(
        'inline-flex items-center justify-center font-semibold transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/70',
        VARIANT_CLASS[variant],
        SIZE_CLASS[size],
        className,
      )}
    >
      {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : icon}
      {children}
    </button>
  );
}

/* ------------------------------------------------------------------ form controls */
export function FieldLabel({ children, hint, htmlFor }: { children: ReactNode; hint?: ReactNode; htmlFor: string }) {
  return (
    <div className="mb-1.5">
      <label htmlFor={htmlFor} className="text-xs font-semibold text-slate-200 block">{children}</label>
      {hint && <p className="text-[11px] text-slate-500 mt-0.5 leading-relaxed">{hint}</p>}
    </div>
  );
}

export function SelectField({
  label,
  hint,
  className,
  ...rest
}: SelectHTMLAttributes<HTMLSelectElement> & { label?: ReactNode; hint?: ReactNode }) {
  const id = useId();
  return (
    <div className={className}>
      {label && <FieldLabel htmlFor={rest.id ?? id} hint={hint}>{label}</FieldLabel>}
      <select
        id={id}
        {...rest}
        className="w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
      />
    </div>
  );
}

export function TextInput({
  label,
  hint,
  className,
  ...rest
}: InputHTMLAttributes<HTMLInputElement> & { label?: ReactNode; hint?: ReactNode }) {
  const id = useId();
  return (
    <div className={className}>
      {label && <FieldLabel htmlFor={rest.id ?? id} hint={hint}>{label}</FieldLabel>}
      <input
        id={id}
        {...rest}
        className="w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
      />
    </div>
  );
}

export function RangeField({
  label,
  hint,
  value,
  min,
  max,
  step = 1,
  onChange,
  display,
}: {
  label: ReactNode;
  hint?: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  display?: ReactNode;
}) {
  const id = useId();
  return (
    <div>
      <div className="flex items-center justify-between gap-2 mb-1">
        <label htmlFor={id} className="text-xs font-semibold text-slate-200">{label}</label>
        <span className="ltr-nums text-[11px] px-2 py-0.5 rounded-md bg-slate-800 text-indigo-300 border border-slate-700 font-bold">
          {display ?? value}
        </span>
      </div>
      <input
        type="range"
        id={id}
        aria-valuetext={typeof display === 'string' ? display : undefined}
        aria-describedby={hint ? `${id}-hint` : undefined}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-indigo-500 cursor-pointer"
      />
      {hint && <p id={`${id}-hint`} className="text-[11px] text-slate-500 mt-0.5 leading-relaxed">{hint}</p>}
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: ReactNode;
  hint?: ReactNode;
}) {
  return (
    <label className="flex items-start gap-2.5 cursor-pointer select-none">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5 w-4 h-4 accent-indigo-500 cursor-pointer"
      />
      <span>
        <span className="text-xs font-semibold text-slate-200 block">{label}</span>
        {hint && <span className="text-[11px] text-slate-500 block leading-relaxed">{hint}</span>}
      </span>
    </label>
  );
}

/* ------------------------------------------------------------------ feedback */
export function Spinner({ label }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 text-xs text-slate-400">
      <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
      {label}
    </div>
  );
}

export function ErrorBanner({ message, onRetry, retryLabel }: { message: string; onRetry?: () => void; retryLabel?: string }) {
  return (
    <div role="alert" className="flex flex-wrap items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-950/30 px-3.5 py-3 text-xs text-rose-200">
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
      <div dir="auto" className="flex-1 min-w-0 leading-relaxed whitespace-pre-wrap break-words">{message}</div>
      {onRetry && (
        <button onClick={onRetry} className="shrink-0 underline hover:text-white cursor-pointer">
          {retryLabel}
        </button>
      )}
    </div>
  );
}

export function InfoNote({ children, tone = 'info' }: { children: ReactNode; tone?: 'info' | 'success' | 'warn' }) {
  const cls =
    tone === 'success'
      ? 'border-emerald-500/25 bg-emerald-950/25 text-emerald-200'
      : tone === 'warn'
        ? 'border-amber-500/25 bg-amber-950/25 text-amber-200'
        : 'border-sky-500/25 bg-sky-950/25 text-sky-200';
  const Icon = tone === 'success' ? CheckCircle2 : tone === 'warn' ? AlertTriangle : Info;
  return (
    <div className={cx('flex items-start gap-2 rounded-xl border px-3 py-2.5 text-[11px] leading-relaxed', cls)}>
      <Icon className="w-3.5 h-3.5 shrink-0 mt-0.5" />
      <div>{children}</div>
    </div>
  );
}

export function EmptyState({ icon, title, text }: { icon?: ReactNode; title: string; text?: string }) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-12 px-4 gap-2 text-slate-400">
      {icon && <div className="text-slate-600">{icon}</div>}
      <p className="text-sm font-semibold text-slate-300">{title}</p>
      {text && <p className="text-xs max-w-md leading-relaxed">{text}</p>}
    </div>
  );
}

export function StatCard({
  label,
  value,
  hint,
  icon,
  accent,
}: {
  label: ReactNode;
  value: ReactNode;
  hint?: ReactNode;
  icon?: ReactNode;
  accent?: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/50 px-3.5 py-3">
      <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
        <span>{label}</span>
        <span style={{ color: accent }}>{icon}</span>
      </div>
      <div className="ltr-nums mt-1 text-lg font-extrabold text-slate-100 break-words">{value}</div>
      {hint && <div className="text-[10px] text-slate-500 mt-1 leading-relaxed">{hint}</div>}
    </div>
  );
}

export function ProgressBar({ value, label, indeterminate }: { value: number; label?: ReactNode; indeterminate?: boolean }) {
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  return (
    <div className="space-y-1">
      {label && (
        <div className="flex items-center justify-between text-[11px] text-slate-300">
          <span>{label}</span>
          <span className="ltr-nums text-indigo-300 font-bold">{indeterminate ? '…' : `${pct}%`}</span>
        </div>
      )}
      <div role="progressbar" aria-label={typeof label === 'string' ? label : undefined} aria-valuenow={indeterminate ? undefined : pct} className="h-2 rounded-full bg-slate-800 overflow-hidden">
        <div
          className={cx('h-full rounded-full bg-gradient-to-l from-indigo-500 to-violet-500 transition-[width] duration-300', indeterminate && 'animate-pulse w-1/3')}
          style={indeterminate ? undefined : { width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function Modal({
  open,
  onClose,
  title,
  children,
  wide,
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  children: ReactNode;
  wide?: boolean;
}) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-[80] flex items-center justify-center p-4 bg-slate-950/75 backdrop-blur-sm" role="dialog" aria-modal="true">
      <div className={cx('w-full max-h-[88vh] overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl flex flex-col', wide ? 'max-w-4xl' : 'max-w-lg')}>
        <header className="flex items-center justify-between gap-3 px-4 py-3 border-b border-slate-800">
          <h3 className="text-sm font-bold text-slate-100">{title}</h3>
          <button onClick={onClose} aria-label="close" className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </header>
        <div className="p-4 overflow-y-auto">{children}</div>
      </div>
    </div>
  );
}

export function fmtNum(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits).replace(/^-/, '−');
}

export function fmtInt(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return Math.round(v).toLocaleString('en-US').replace(/-/g, '−');
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtTime(epoch: number | null | undefined, lang: 'fa' | 'en'): string {
  if (!epoch) return '—';
  try {
    return new Intl.DateTimeFormat(lang === 'fa' ? 'fa-IR' : 'en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }).format(new Date(epoch * 1000));
  } catch {
    return new Date(epoch * 1000).toLocaleString();
  }
}
