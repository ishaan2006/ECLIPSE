// Plain-text helpers shared by the shell and the pages. Nothing here touches the DOM.

/** @type {Record<string, string>} */
export const JOB_STATE_LABELS = {
  queued: 'Queued',
  running: 'Running',
  succeeded: 'Succeeded',
  failed: 'Failed',
  cancelled: 'Cancelled',
  interrupted: 'Interrupted',
};

/** @type {string[]} */
export const TERMINAL_JOB_STATES = ['succeeded', 'failed', 'cancelled', 'interrupted'];

/** @param {string} jobState @returns {string} */
export function jobStateLabel(jobState) {
  return JOB_STATE_LABELS[jobState] ?? `Unknown state (${jobState})`;
}

/** @param {string} jobState @returns {boolean} */
export function isTerminalJobState(jobState) {
  return TERMINAL_JOB_STATES.includes(jobState);
}

/**
 * Human-readable elapsed time. Whole seconds under a minute; the unit is always written out.
 * @param {number} elapsed_seconds
 * @returns {string}
 */
export function formatElapsedSeconds(elapsed_seconds) {
  if (!Number.isFinite(elapsed_seconds) || elapsed_seconds < 0) return 'unknown time';
  const wholeSeconds = Math.floor(elapsed_seconds);
  if (wholeSeconds < 60) return `${wholeSeconds} s`;
  const wholeMinutes = Math.floor(wholeSeconds / 60);
  if (wholeMinutes < 60) return `${wholeMinutes} min ${wholeSeconds % 60} s`;
  return `${Math.floor(wholeMinutes / 60)} h ${wholeMinutes % 60} min`;
}

/** @param {string} pathText @returns {string} */
export function baseNameOfPath(pathText) {
  const segments = String(pathText).split('/').filter((segment) => segment.length > 0);
  return segments.length ? segments[segments.length - 1] : String(pathText);
}
