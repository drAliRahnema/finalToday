export type Lang = 'fa' | 'en';
export type PaletteMode = 'standard' | 'deuteranopia' | 'tritanopia' | 'monochrome';
export type SimulationFilter = 'none' | 'protanopia' | 'deuteranopia' | 'tritanopia' | 'achromatopsia';

export interface A11ySettings {
  palette: PaletteMode;
  symbols: boolean;
  highContrast: boolean;
  reducedMotion: boolean;
  simulationFilter: SimulationFilter;
}

export interface HealthInfo {
  status: string;
  app: string;
  version: string;
  engine: {
    protocol: string;
    divergence: string;
    methods: number;
    clean_room_models: string[];
  };
  device: string;
  models_cached: string[];
  models_loaded: string[];
  jobs: number;
}

export interface ProtocolInfo {
  intervention: string;
  intervention_label_fa: string;
  intervention_label_en: string;
  divergence: string;
  importance: string;
  sink_default: number;
  frac_default: number;
  truncation: string;
  eos_rule: string;
  methods: number;
}

export interface ConfigInfo {
  app_name: string;
  version: string;
  protocol: ProtocolInfo;
  limits: {
    m: [number, number];
    frac: [number, number];
    sink: [number, number];
    max_tokens: [number, number];
    min_prompt_tokens: number;
    batch_units: [number, number];
  };
  device: string;
  models: string[];
  tasks: string[];
}

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  family_label_en: string;
  family_label_fa: string;
  params: string;
  params_num: number;
  hidden_size: number;
  intermediate_size: number;
  num_layers: number;
  num_heads: number;
  num_kv_heads: number;
  head_dim: number;
  global_head_dim?: number | null;
  num_kv_shared_layers?: number;
  vocab_size: number;
  context_length: number;
  rope_base: number;
  rope_local_base: number | null;
  sliding_window: number | null;
  query_pre_attn_scalar: number | null;
  tie_embeddings: boolean;
  norm: string;
  activation: string;
  layer_types: string[];
  description_en: string;
  description_fa: string;
  kv_ratio: number;
  group_size: number;
  cached: boolean;
  loaded: boolean;
}

export interface DatasetItemSummary {
  id: number;
  idx: number;
  category: string;
  language: string;
  prompt_chars: number;
  preview: string;
  gold_preview: string;
}

export interface DatasetItem extends DatasetItemSummary {
  prompt: string;
  gold: string | null;
}

export interface DatasetList {
  items: DatasetItemSummary[];
  categories: { name: string; count: number }[];
  count: number;
  source: string;
}

export interface MethodInfo {
  name: string;
  label_fa: string;
  group: string;
  group_label_fa: string;
  group_label_en: string;
  group_color: string;
  source: string;
  description: string;
}

export interface RunRequest {
  task: 'oracle' | 'methods';
  model_id: string;
  dataset_idx?: number;
  text?: string;
  m: number;
  frac: number;
  sink: number;
  max_tokens: number;
  batch_units: number;
  observation_window: number;
  apply_chat_template: boolean;
}

export interface RunCreated {
  id: string;
  status: string;
  reused: boolean;
  poll_url: string;
  events_url: string;
}

export interface JobSummary {
  id: string;
  task: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  progress: number;
  stage: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  model_id: string | null;
  prompt_preview: string | null;
  prompt_kind: string | null;
  config: Record<string, unknown>;
  runtime_s: number | null;
  result_available: boolean;
}

export interface TokenRow {
  i: number;
  id: number;
  text: string;
  is_sink: boolean;
  importance: number;
  normalized: number;
  rank: number;
  kept_by_oracle: boolean;
}

export interface ContinuationToken {
  id: number;
  text: string;
  step: number;
  prob_ref: number;
}

export interface MethodRow {
  name: string;
  label_fa: string;
  group: string;
  group_label_fa: string;
  group_label_en: string;
  group_color: string;
  spearman: number | null;
  kendall: number | null;
  recall_at_k: number | null;
  jaccard: number;
  delta_nll: number;
  kl_remove: number;
  kept_count: number;
  budget: number;
  has_scores: boolean;
  note: string;
  scores: number[];
  keep: boolean[];
  per_layer_kept: number[];
}

export interface RunResult {
  schema: number;
  task: 'oracle' | 'methods';
  protocol: {
    intervention: string;
    label: string;
    divergence: string;
    horizon_requested: number;
    horizon_used: number;
    m_eff: number;
    frac: number;
    sink: number;
    budget: number;
    oracle_kept_count: number;
    max_tokens: number;
    batch_units: number;
    apply_chat_template: boolean;
  };
  model: {
    id: string;
    name: string;
    family: string;
    params: string;
    num_layers: number;
    num_heads: number;
    num_kv_heads: number;
    head_dim: number;
    vocab_size: number;
    context_length: number;
    dtype: string;
    device: string;
  };
  prompt: {
    source: { kind: string; dataset_idx?: number; category?: string; language?: string; chat_template?: boolean };
    text: string;
    raw_length_tokens: number;
    truncated: boolean;
  };
  tokens: TokenRow[];
  continuation: {
    ids: number[];
    tokens: ContinuationToken[];
    text: string;
  };
  oracle: {
    importance: number[];
    total: number;
    mean: number;
    max: number;
    diffs: number[][];
    kept_indices: number[];
  };
  methods?: MethodRow[];
  methods_meta?: {
    count: number;
    observation_window: number;
    criterion_rho_rho_vs_damage: number | null;
    damage_protocol: string;
    aggregation: string;
  };
  runtime_s: number;
}

export interface JobDetail extends JobSummary {
  result: RunResult | null;
  reused?: boolean;
}

export interface Evidence {
  runs: Array<{
    id: string;
    model: string;
    task: string;
    dataset_idx: number | null;
    m_eff: number;
    methods: number;
    runtime_s: number;
    profile: string;
  }>;
  references: Array<{ name: string; status: string; error?: string | null }>;
}

export interface Findings {
  available: boolean;
  overview: Record<string, string>[];
  method_matrix: Record<string, string>[];
  method_matrix_columns: string[];
  report_markdown: string;
  summaries: Record<string, unknown>;
  source_dir: string;
}

export type TabId =
  | 'playground'
  | 'benchmark'
  | 'generation'
  | 'architecture'
  | 'stress'
  | 'findings'
  | 'insights'
  | 'imozuru'
  | 'proposal'
  | 'history'
  | 'guide';

export interface JumpTarget {
  tab: TabId;
  run: JobDetail;
}
