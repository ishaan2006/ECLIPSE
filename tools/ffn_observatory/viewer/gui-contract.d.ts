// Type contract for the GUI shell and page modules (leader-owned; see agent_state/ffn_gui/INTERFACES.md).
export type JobState = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled' | 'interrupted';

export interface ParameterSchema {
  name: string; label: string; kind: string; cli_flag: string | null; required: boolean; default: unknown;
  help_text: string; advanced: boolean; choices: string[]; minimum: number | null; maximum: number | null;
  repeatable: boolean; allowed_extensions: string[]; subcommand_scope: string;
}
export interface ActionSchema {
  action_id: string; title: string; category: string; group: string; description: string;
  side_effect_class: string; runtime_class: string; requires_confirmation: boolean; confirmation_text: string | null;
  guard_ids: string[]; satisfies_capability_ids: string[]; parameters: ParameterSchema[];
  result: { renderer: string; parser: string; result_file_parameter_name: string | null;
            run_directory_parameter_name: string | null; download_parameter_names: string[] };
}
export interface JobRecord {
  job_id: string; action_id: string; title: string; state: JobState; argv_display: string[];
  parameters: Record<string, unknown>; created_at_utc: string; started_at_utc: string | null;
  finished_at_utc: string | null; elapsed_seconds: number; exit_code: number | null; last_log_line: string;
  stdout_line_count: number; stderr_line_count: number; error_message: string | null; side_effect_class: string;
  result: null | { renderer: string; parsed: unknown; artifacts: { label: string; path: string; kind: string }[] };
  rerun_of: string | null;
}
export interface LogLine { line_number: number; stream: 'stdout' | 'stderr'; text: string }
export interface ApiClient {
  fetchJson(path: string): Promise<any>;
  postJson(path: string, body: unknown): Promise<any>;
  listActions(): Promise<ActionSchema[]>;
  submitJob(actionId: string, parameters: Record<string, unknown>, confirmed: boolean): Promise<JobRecord>;
  fetchJob(jobId: string): Promise<JobRecord>;
  listJobs(filter?: { state?: JobState; actionId?: string; limit?: number }): Promise<JobRecord[]>;
  cancelJob(jobId: string): Promise<JobRecord>;
  subscribeToJobEvents(jobId: string, onLog: (line: LogLine) => void, onState: (job: JobRecord) => void): () => void;
  listDirectory(path: string): Promise<any>;
  createDirectory(path: string): Promise<{ status: string; path: string }>;
  readTextFile(path: string): Promise<string>;
}
export interface PageContext {
  api: ApiClient;
  router: { navigate(hash: string): void };
  toast(message: string, kind?: 'info' | 'success' | 'error'): void;
  confirmAction(options: { title: string; bodyText: string; confirmLabel: string }): Promise<boolean>;
  renderJobConsole(container: HTMLElement, jobId: string): () => void;
  buildFormFromSchema(action: ActionSchema, options: { onSubmit(values: Record<string, unknown>): void; initialValues?: Record<string, unknown> }): HTMLElement;
  renderActionPanel(container: HTMLElement, actionId: string, options?: { initialValues?: Record<string, unknown> }): Promise<() => void>;
  routeParameters: Record<string, string>;
  activeRunState: { get(): string | null; subscribe(listener: (runPath: string | null) => void): () => void };
}
export type MountPage = (pageRoot: HTMLElement, context: PageContext) => Promise<() => void>;
