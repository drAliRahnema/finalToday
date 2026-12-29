import {
  Activity,
  BarChart3,
  BookOpen,
  Clock3,
  Cpu,
  FileText,
  FlaskConical,
  HardDrive,
  Library,
  Lightbulb,
  Presentation,
  Sparkles,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import type { TabId } from '../types';

export interface NavItem {
  id: TabId;
  labelKey: string;
  subKey: string;
  icon: LucideIcon;
  badge?: string;
}

export interface NavGroup {
  id: string;
  labelKey: string;
  items: NavItem[];
}

export const NAV_GROUPS: NavGroup[] = [
  {
    id: 'lab',
    labelKey: 'nav_group_lab',
    items: [
      { id: 'playground', labelKey: 'nav_playground', subKey: 'nav_sub_playground', icon: FlaskConical },
      { id: 'benchmark', labelKey: 'nav_benchmark', subKey: 'nav_sub_benchmark', icon: BarChart3, badge: '25' },
      { id: 'generation', labelKey: 'nav_generation', subKey: 'nav_sub_generation', icon: FileText },
    ],
  },
  {
    id: 'arch',
    labelKey: 'nav_group_arch',
    items: [
      { id: 'architecture', labelKey: 'nav_architecture', subKey: 'nav_sub_architecture', icon: Cpu },
      { id: 'stress', labelKey: 'nav_stress', subKey: 'nav_sub_stress', icon: HardDrive },
    ],
  },
  {
    id: 'research',
    labelKey: 'nav_group_research',
    items: [
      { id: 'findings', labelKey: 'nav_findings', subKey: 'nav_sub_findings', icon: Activity },
      { id: 'insights', labelKey: 'nav_insights', subKey: 'nav_sub_insights', icon: Lightbulb },
      { id: 'imozuru', labelKey: 'nav_imozuru', subKey: 'nav_sub_imozuru', icon: Library },
      { id: 'proposal', labelKey: 'nav_proposal', subKey: 'nav_sub_proposal', icon: Presentation },
    ],
  },
  {
    id: 'archive',
    labelKey: 'nav_group_archive',
    items: [
      { id: 'history', labelKey: 'nav_history', subKey: 'nav_sub_history', icon: Clock3 },
      { id: 'guide', labelKey: 'nav_guide', subKey: 'nav_sub_guide', icon: BookOpen },
    ],
  },
];

export const ALL_TABS: TabId[] = NAV_GROUPS.flatMap((group) => group.items.map((item) => item.id));

export const STUDIO_BADGE_ICON = Sparkles;
