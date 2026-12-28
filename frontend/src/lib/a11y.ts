import type { CSSProperties } from 'react';
import type { A11ySettings, PaletteMode, SimulationFilter } from '../types';

export interface Palette {
  name: string;
  accent: string;
  accent2: string;
  kept: string;
  removed: string;
  sink: string;
  warn: string;
  good: string;
  heat: string[];
  series: string[];
  chipInk: string;
}

export const PALETTES: Record<PaletteMode, Palette> = {
  standard: {
    name: 'standard',
    accent: '#6366f1',
    accent2: '#8b5cf6',
    kept: '#10b981',
    removed: '#64748b',
    sink: '#38bdf8',
    warn: '#f59e0b',
    good: '#34d399',
    heat: ['#0f172a', '#1e1b4b', '#3730a3', '#6366f1', '#a78bfa', '#f59e0b'],
    series: ['#6366f1', '#10b981', '#f59e0b', '#f43f5e', '#38bdf8', '#a78bfa', '#14b8a6', '#e879f9'],
    chipInk: '#f8fafc',
  },
  deuteranopia: {
    name: 'deuteranopia',
    accent: '#0072b2',
    accent2: '#56b4e9',
    kept: '#009e73',
    removed: '#64748b',
    sink: '#56b4e9',
    warn: '#e69f00',
    good: '#009e73',
    heat: ['#0f172a', '#0c2a43', '#075985', '#0072b2', '#56b4e9', '#e69f00'],
    series: ['#0072b2', '#009e73', '#e69f00', '#d55e00', '#56b4e9', '#cc79a7', '#f0e442', '#94a3b8'],
    chipInk: '#f8fafc',
  },
  tritanopia: {
    name: 'tritanopia',
    accent: '#009e73',
    accent2: '#cc79a7',
    kept: '#009e73',
    removed: '#64748b',
    sink: '#56b4e9',
    warn: '#e69f00',
    good: '#009e73',
    heat: ['#0f172a', '#083344', '#0e7490', '#009e73', '#cc79a7', '#f472b6'],
    series: ['#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#f472b6', '#14b8a6', '#facc15', '#94a3b8'],
    chipInk: '#f8fafc',
  },
  monochrome: {
    name: 'monochrome',
    accent: '#facc15',
    accent2: '#ffffff',
    kept: '#ffffff',
    removed: '#71717a',
    sink: '#e4e4e7',
    warn: '#facc15',
    good: '#ffffff',
    heat: ['#09090b', '#27272a', '#52525b', '#a1a1aa', '#e4e4e7', '#facc15'],
    series: ['#facc15', '#ffffff', '#a1a1aa', '#71717a', '#e4e4e7', '#fde68a', '#d4d4d8', '#52525b'],
    chipInk: '#09090b',
  },
};

export const DEFAULT_A11Y: A11ySettings = {
  palette: 'standard',
  symbols: true,
  highContrast: false,
  reducedMotion: false,
  simulationFilter: 'none',
};

export const COLORBLIND_SVG_FILTERS: Record<Exclude<SimulationFilter, 'none'>, string> = {
  protanopia: '0.567 0.433 0 0 0  0.558 0.442 0 0 0  0 0.242 0.758 0 0  0 0 0 1 0',
  deuteranopia: '0.625 0.375 0 0 0  0.700 0.300 0 0 0  0 0.300 0.700 0  0 0 0 1 0',
  tritanopia: '0.950 0.050 0 0 0  0 0.433 0.567 0 0  0 0.475 0.525 0 0  0 0 0 1 0',
  achromatopsia: '0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  0 0 0 1 0',
};

export function hexToRgba(hex: string, alpha: number): string {
  const h = hex.replace('#', '');
  const full = h.length === 3 ? h.split('').map((c) => c + c).join('') : h;
  const num = Number.parseInt(full, 16);
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha))})`;
}

export function heatColor(palette: Palette, t: number): string {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const idx = clamped * (palette.heat.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(palette.heat.length - 1, lo + 1);
  if (lo === hi) return palette.heat[lo];
  // mix the two hex colours
  const mix = (a: string, b: string, w: number) => {
    const pa = Number.parseInt(a.replace('#', ''), 16);
    const pb = Number.parseInt(b.replace('#', ''), 16);
    const ch = (shift: number) => {
      const va = (pa >> shift) & 255;
      const vb = (pb >> shift) & 255;
      return Math.round(va + (vb - va) * w);
    };
    return `rgb(${ch(16)}, ${ch(8)}, ${ch(0)})`;
  };
  return mix(palette.heat[lo], palette.heat[hi], idx - lo);
}

export function tokenChipStyle(
  palette: Palette,
  score: number,
  opts: { sink?: boolean; mismatch?: boolean; selected?: boolean; keep?: boolean },
): CSSProperties {
  const s = Math.max(0, Math.min(1, Number.isFinite(score) ? score : 0));
  const base = opts.sink ? palette.sink : palette.accent;
  const alpha = 0.14 + 0.62 * Math.pow(s, 0.75);
  return {
    backgroundColor: hexToRgba(base, alpha),
    borderColor: opts.mismatch ? palette.warn : hexToRgba(base, 0.45 + 0.5 * s),
    color: palette.chipInk,
    boxShadow: opts.selected ? `0 0 0 2px ${palette.accent2}` : undefined,
  };
}

export function statusTone(status: string): 'green' | 'amber' | 'red' | 'slate' | 'violet' {
  if (status === 'done') return 'green';
  if (status === 'running' || status === 'queued') return 'amber';
  if (status === 'error') return 'red';
  if (status === 'cancelled') return 'slate';
  return 'violet';
}
