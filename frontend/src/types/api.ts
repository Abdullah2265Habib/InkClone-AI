/**
 * Shapes returned by the InkClone HTTP API.
 *
 * The backend keeps these records as plain JSON on disk, so the types stay
 * intentionally close to the wire format.
 */

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export type ProfileStatus =
  | "draft"
  | "uploading"
  | "processing"
  | "review"
  | "ready"
  | "failed";
export type ModelStatus = "untrained" | "baseline" | "trained" | "insufficient" | "unavailable";
export type DocumentStatus = "queued" | "generating" | "ready" | "failed";
export type PaperStyle = "plain" | "ruled" | "grid" | "dotted";

export interface Warning {
  code: string;
  severity: "info" | "warning" | "error";
  message: string;
}

export interface Job {
  id: string;
  kind: "preprocess" | "build" | "generate" | string;
  status: JobStatus;
  progress: number;
  stage: string;
  error: string | null;
  result: Record<string, unknown> | null;
  profile_id: string | null;
  document_id: string | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface Limits {
  max_upload_mb: number;
  max_pages_per_document: number;
  max_profile_pages: number;
  max_documents_per_profile: number;
  max_document_chars: number;
  max_document_pages: number;
  render_dpi: number;
  ocr_max_lines_per_job: number;
  generation_timeout_seconds: number;
}

export interface StorageUsage {
  total_bytes?: number;
  profiles_bytes?: number;
  documents_bytes?: number;
  models_bytes?: number;
  free_bytes?: number;
  [key: string]: number | boolean | undefined;
}

export interface OcrStatus {
  engine: string;
  available: boolean;
  model?: string | null;
  detail?: string | null;
  [key: string]: unknown;
}

export interface Health {
  status: string;
  version: string;
  storage: StorageUsage & { writable?: boolean };
  ocr: OcrStatus;
  compute?: { kind: string; name: string; threads: number };
  limits: Limits;
  disclosure: string;
}

export interface StyleMetrics {
  slant_deg?: number;
  stroke_width_xh?: number;
  x_height_px?: number;
  line_spacing_xh?: number;
  char_spacing_xh?: number;
  word_spacing_xh?: number;
  baseline_jitter_xh?: number;
  size_variation?: number;
  aspect_ratio?: number;
  ascender_xh?: number;
  descender_xh?: number;
  ink_color?: string;
  ink_darkness?: number;
  analyzed_lines?: number;
  analyzed_words?: number;
  source_pages?: number;
  [key: string]: number | string | undefined;
}

export interface ProfileSummary {
  id: string;
  name: string;
  status: ProfileStatus;
  model_status: ModelStatus;
  page_count: number;
  sample_count: number;
  char_sample_count: number;
  word_sample_count: number;
  coverage_percent: number;
  style: StyleMetrics | null;
  warnings: Warning[];
  error: string | null;
  ocr_engine: string | null;
  dataset_folder?: string | null;
  model?: ModelInfo | null;
  needs_retrain?: boolean;
  created_at: string | null;
  updated_at: string | null;
}

export interface EvalMetrics {
  count: number;
  word_accuracy?: number;
  word_accuracy_case_insensitive?: number;
  character_accuracy?: number;
}

export interface ModelMetrics {
  preset?: string;
  trained_seconds?: number;
  parameters?: number;
  words_total?: number;
  verified_words?: number;
  verified_test_words?: number;
  confident_words?: number;
  confident_ratio?: number;
  test?: EvalMetrics;
  train_verified?: EvalMetrics;
  synthetic_accuracy?: number;
  palace_script?: boolean;
  pseudo_labels_per_round?: number[];
  alphabet_letters?: number;
  alphabet_characters?: number;
  composed_words?: number;
  letters_seen?: Record<string, number>;
  fonts_used?: string[];
}

export interface ModelInfo {
  version: string;
  trained_at: string | null;
  preset?: string;
  replaced?: string[];
  previous?: string | null;
  metrics?: ModelMetrics;
}

export interface ModelOverview {
  version: string;
  trained_at: string | null;
  metrics: ModelMetrics;
  counts: {
    words: number;
    confident: number;
    uncertain: number;
    verified: number;
    verified_correct: number;
    verified_wrong: number;
  };
  needs_retrain: boolean;
}

export interface PredictedChar {
  char: string;
  confidence: number | null;
  image_url: string;
}

export interface WordPrediction {
  key: string;
  page_id: string;
  wid: number;
  page_index: number | null;
  line_index: number | null;
  prediction: string;
  raw: string;
  confidence: number;
  confident: boolean;
  in_lexicon: boolean;
  label: string;
  correct: boolean | null;
  split: string | null;
  image_url: string;
  chars: PredictedChar[];
}

export type PredictionView = "all" | "confident" | "uncertain" | "verified" | "wrong" | "test";

export interface PredictionPage {
  total: number;
  stale?: number;
  offset: number;
  limit: number;
  items: WordPrediction[];
}

export interface LetterSample {
  id: string;
  quality: number | null;
  verified: boolean;
  svg_url: string;
}

export interface LettersOverview {
  letters: Array<{ char: string; count: number; samples: LetterSample[] }>;
  model_version: string | null;
}

export interface CoverageInfo {
  percent?: number;
  present?: string[];
  missing?: string[];
  required?: string[];
  [key: string]: unknown;
}

export interface SampleGroup {
  count?: number;
  variants?: number;
  [key: string]: unknown;
}

export interface WordBox {
  bbox: [number, number, number, number];
  text: string;
  confidence: number;
  source: string;
  wid?: number;
  excluded?: boolean;
  model_text?: string;
  model_confidence?: number;
}

export interface LineBox {
  index: number;
  bbox: [number, number, number, number];
  baseline: number;
  x_height: number;
  text: string;
  confidence: number;
  source: string;
  words: WordBox[];
  excluded?: boolean;
  user_box?: boolean;
}

export type LayoutEdit =
  | { op: "set_line_box"; index: number; bbox: [number, number, number, number] }
  | { op: "add_line"; bbox: [number, number, number, number] }
  | { op: "reset_line"; index: number }
  | { op: "reset_all" }
  | { op: "exclude_line"; index: number; value: boolean }
  | { op: "exclude_word"; line: number; word: number; value: boolean };

export interface PageQuality {
  ink_ratio?: number;
  contrast?: number;
  sharpness?: number;
  noise?: number;
  skew_degrees?: number;
  [key: string]: number | undefined;
}

export interface PageSummary {
  id: string;
  document_id: string | null;
  page_index: number;
  status: string | null;
  include: boolean;
  width_px: number;
  height_px: number;
  line_count: number;
  labelled_line_count: number;
  quality: PageQuality;
  error: string | null;
  preview_url: string | null;
  created_at?: string | null;
}

export interface PageDetail extends PageSummary {
  lines: LineBox[];
  image_url: string | null;
  line_crop_url_template?: string;
  transcription?: string | null;
}

export interface ReferenceDocument {
  id: string;
  original_filename: string;
  page_count: number;
  size_bytes: number;
  status: string;
  error: string | null;
  created_at: string | null;
  pages: PageSummary[];
}

export interface AlphabetSample {
  id: string;
  char: string;
  auto_char: string;
  expected_char: string;
  confirmed: boolean;
  confidence: number;
  reason: string;
  group: string;
  suspicious: boolean;
  page_index: number;
  line_index: number;
  row_index: number | null;
  bbox: number[];
  image_url: string;
}

export interface AlphabetLetter {
  char: string;
  sample: AlphabetSample | null;
  samples: AlphabetSample[];
  count: number;
  confirmed: number;
  rows: number[];
  duplicates: number;
}

export interface AlphabetGroup {
  key: string;
  label: string;
  letters: AlphabetLetter[];
}

export type AlphabetStatus = "empty" | "review" | "ready";

export interface AlphabetSource {
  filename: string;
  dataset_relpath?: string;
  page_count: number;
  size_bytes: number;
  uploaded_at: string;
}

export type AlphabetLayout = "rows" | "legacy";

export interface AlphabetOverview {
  status: AlphabetStatus;
  layout: AlphabetLayout;
  expected: string;
  samples_per_char: number;
  source: AlphabetSource | null;
  groups: AlphabetGroup[];
  extras: AlphabetSample[];
  missing: string[];
  counts: {
    detected: number;
    confirmed: number;
    confirmed_chars: number;
    missing: number;
    extras: number;
    total: number;
    samples: number;
    rows: number;
    expected_rows: number;
  };
  used_line_groups: boolean;
  updated_at: string | null;
}

export interface AlphabetSummary {
  status: AlphabetStatus;
  detected: number;
  confirmed: number;
  missing: number;
  total: number;
  samples?: number;
  has_source: boolean;
}

export interface ProfileDetail extends ProfileSummary {
  coverage: CoverageInfo | null;
  sample_groups: Record<string, SampleGroup>;
  alphabet?: AlphabetSummary;
  documents: ReferenceDocument[];
  active_job: Job | null;
  disclosure: string | null;
  limits: Limits;
}

export interface DocumentSettings {
  page_size?: string;
  margin_mm?: number;
  line_spacing?: number;
  handwriting_scale?: number;
  ink_color?: string;
  paper_style?: PaperStyle;
  seed?: number;
  max_pages?: number;
  timeout_seconds?: number;
}

export interface DocumentStats {
  glyphs?: number;
  observed_words?: number;
  composed_words?: number;
  fallback_glyphs?: number;
  placeholders?: number;
  coverage_percent?: number;
  svg_validation?: Array<{ page: number; valid: boolean; [key: string]: unknown }>;
  pdf_validation?: { valid: boolean; pages: number; [key: string]: unknown };
  [key: string]: unknown;
}

export interface GeneratedDocument {
  id: string;
  profile_id: string;
  profile_name: string | null;
  name: string;
  status: DocumentStatus;
  page_count: number;
  settings: DocumentSettings;
  seed: number;
  warnings: Warning[];
  stats: DocumentStats | null;
  validation: Record<string, unknown> | null;
  error: string | null;
  created_at: string | null;
  updated_at: string | null;
  text?: string;
  text_preview: string;
  preview_urls: string[];
  svg_url: string | null;
  pdf_url: string | null;
  zip_url: string | null;
}

export interface AppSettings {
  default_page_size: string;
  default_margin_mm: number;
  default_line_spacing: number;
  default_handwriting_scale: number;
  default_ink_color: string;
  default_paper_style: PaperStyle;
  default_seed: number;
  disclosure_acknowledged?: boolean;
  [key: string]: unknown;
}

export interface SettingsPayload {
  settings: AppSettings;
  limits: Limits;
  storage: StorageUsage;
  ocr: OcrStatus;
  page_sizes: Record<string, { width_mm: number; height_mm: number }>;
  disclosure: string;
  version: string;
}
