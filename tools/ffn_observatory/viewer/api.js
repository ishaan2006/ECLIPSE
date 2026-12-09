// Typed client for the FFN Observatory HTTP API (agent_state/ffn_gui/INTERFACES.md section 2).
// Every request sends the per-launch session token from the <meta> tag. Errors are thrown as
// ObservatoryRequestError with the server's envelope text: what failed, why, and what to do.
import { isTerminalJobState } from './components/display_text.js';

export const SESSION_TOKEN_HEADER_NAME = 'X-Observatory-Token';
export const SESSION_TOKEN_META_NAME = 'observatory-session-token';
const POLLING_INTERVAL_MILLISECONDS = 1000;

export class ObservatoryRequestError extends Error {
  /**
   * @param {string} message
   * @param {{status: number, code: string | null, parameter: string | null, body: any}} details
   */
  constructor(message, details) {
    super(message);
    this.name = 'ObservatoryRequestError';
    this.status = details.status;
    this.code = details.code;
    this.parameter = details.parameter;
    this.body = details.body;
  }
}

/**
 * Text for a failed request. Server envelopes already say what failed and what to do; a network failure
 * (fetch itself rejected) gets the same treatment here.
 * @param {unknown} error
 * @returns {string}
 */
export function describeRequestFailure(error) {
  if (error instanceof ObservatoryRequestError) return error.message;
  const reason = error instanceof Error ? error.message : String(error);
  return `Could not reach the observatory server (${reason}). Check that observatory.sh is still running, then retry.`;
}

/**
 * @param {Document} documentReference
 * @returns {string} the session token, or '' when the page was not served by the observatory server
 */
export function readSessionTokenFromDocument(documentReference) {
  const meta = documentReference.querySelector(`meta[name="${SESSION_TOKEN_META_NAME}"]`);
  return meta ? meta.getAttribute('content') || '' : '';
}

const sessionToken = readSessionTokenFromDocument(document);

/** @param {string} path @param {Response} response */
async function errorFromFailedResponse(path, response) {
  let body = null;
  const bodyText = await response.text();
  if (bodyText.length > 0) {
    try {
      body = JSON.parse(bodyText);
    } catch (parseError) {
      body = { error: `Response was not JSON (${parseError.message}).` };
    }
  }
  const envelopeMessage = body && typeof body.error === 'string' ? body.error : null;
  const message = envelopeMessage
    || `Request to ${path} failed with HTTP ${response.status}. Check the terminal that runs observatory.sh for the server log.`;
  return new ObservatoryRequestError(message, {
    status: response.status,
    code: body && typeof body.code === 'string' ? body.code : null,
    parameter: body && typeof body.parameter === 'string' ? body.parameter : null,
    body,
  });
}

/** @param {string} path @param {RequestInit} [init] */
async function requestWithToken(path, init = {}) {
  const headers = new Headers(init.headers || {});
  if (sessionToken) headers.set(SESSION_TOKEN_HEADER_NAME, sessionToken);
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) throw await errorFromFailedResponse(path, response);
  return response;
}

/** @param {string} path */
async function fetchJsonWithToken(path) {
  const response = await requestWithToken(path);
  return response.json();
}

/** @param {string} path @param {unknown} body */
async function postJsonWithToken(path, body) {
  const response = await requestWithToken(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return response.json();
}

/** @type {Promise<any[]> | null} */
let actionsRequestCache = null;

/**
 * Parses one server-sent-events block (lines separated by "\n") into its fields.
 * @param {string} blockText
 * @returns {{eventName: string, eventIdentifier: string | null, dataText: string}}
 */
export function parseServerSentEventBlock(blockText) {
  let eventName = 'message';
  let eventIdentifier = null;
  /** @type {string[]} */
  const dataLines = [];
  for (const line of blockText.split('\n')) {
    if (line.startsWith(':') || line.length === 0) continue;
    const separatorIndex = line.indexOf(':');
    const fieldName = separatorIndex === -1 ? line : line.slice(0, separatorIndex);
    const fieldValue = separatorIndex === -1 ? '' : line.slice(separatorIndex + 1).replace(/^ /, '');
    if (fieldName === 'event') eventName = fieldValue;
    else if (fieldName === 'id') eventIdentifier = fieldValue;
    else if (fieldName === 'data') dataLines.push(fieldValue);
  }
  return { eventName, eventIdentifier, dataText: dataLines.join('\n') };
}

/**
 * Subscribes to one job. Uses server-sent events through fetch (EventSource cannot send the token header),
 * and falls back to polling the log and state routes when the stream fails. Reattaching after a page reload
 * receives the full log again because the stream starts from the first event.
 * @param {string} jobId
 * @param {(line: {line_number: number, stream: string, text: string}) => void} onLog
 * @param {(job: any) => void} onState
 * @param {(messageText: string) => void} [onConnectionProblem]
 * @returns {() => void} unsubscribe
 */
function subscribeToJobEvents(jobId, onLog, onState, onConnectionProblem = () => {}) {
  const abortController = new AbortController();
  const jobPath = `/api/jobs/${encodeURIComponent(jobId)}`;
  let lastEventIdentifier = null;
  let lastLineNumberSeen = 0;
  let jobHasFinished = false;
  let pollingTimer = null;
  let pollingRequestIsRunning = false;

  /** @param {any} job */
  const handleStateRecord = (job) => {
    onState(job);
    if (isTerminalJobState(job.state)) {
      jobHasFinished = true;
      stopPolling();
    }
  };

  /** @param {string} blockText @returns {boolean} true when the block is the terminal state */
  const dispatchServerSentEventBlock = (blockText) => {
    const { eventName, eventIdentifier, dataText } = parseServerSentEventBlock(blockText);
    if (eventIdentifier !== null) lastEventIdentifier = eventIdentifier;
    if (eventName === 'log') {
      const line = JSON.parse(dataText);
      lastLineNumberSeen = Math.max(lastLineNumberSeen, line.line_number);
      onLog(line);
    } else if (eventName === 'state') {
      const job = JSON.parse(dataText);
      handleStateRecord(job);
      return isTerminalJobState(job.state);
    }
    return false;
  };

  const readEventStreamUntilEnd = async () => {
    const headers = new Headers({ Accept: 'text/event-stream' });
    if (sessionToken) headers.set(SESSION_TOKEN_HEADER_NAME, sessionToken);
    if (lastEventIdentifier !== null) headers.set('Last-Event-ID', lastEventIdentifier);
    const response = await fetch(`${jobPath}/events`, { headers, signal: abortController.signal });
    if (!response.ok || response.body === null) {
      throw await errorFromFailedResponse(`${jobPath}/events`, response);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let bufferedText = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      bufferedText += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
      let separatorIndex = bufferedText.indexOf('\n\n');
      while (separatorIndex !== -1) {
        const blockText = bufferedText.slice(0, separatorIndex);
        bufferedText = bufferedText.slice(separatorIndex + 2);
        if (dispatchServerSentEventBlock(blockText)) {
          await reader.cancel();
          return;
        }
        separatorIndex = bufferedText.indexOf('\n\n');
      }
    }
  };

  const pollOnce = async () => {
    if (pollingRequestIsRunning || jobHasFinished) return;
    pollingRequestIsRunning = true;
    try {
      const logPayload = await fetchJsonWithToken(`${jobPath}/log?after_line=${lastLineNumberSeen}&stream=both`);
      for (const line of logPayload.lines) {
        lastLineNumberSeen = Math.max(lastLineNumberSeen, line.line_number);
        onLog(line);
      }
      handleStateRecord(await fetchJsonWithToken(jobPath));
    } catch (error) {
      if (!abortController.signal.aborted) {
        onConnectionProblem(`Lost contact with the job (${error.message}). Retrying every second.`);
      }
    } finally {
      pollingRequestIsRunning = false;
    }
  };

  const startPolling = () => {
    if (pollingTimer === null && !jobHasFinished) {
      pollingTimer = setInterval(pollOnce, POLLING_INTERVAL_MILLISECONDS);
      pollOnce();
    }
  };

  function stopPolling() {
    if (pollingTimer !== null) clearInterval(pollingTimer);
    pollingTimer = null;
  }

  readEventStreamUntilEnd()
    .then(() => {
      if (!jobHasFinished && !abortController.signal.aborted) startPolling();
    })
    .catch((error) => {
      if (abortController.signal.aborted) return;
      onConnectionProblem(`Live updates stopped (${error.message}). Switching to polling.`);
      startPolling();
    });

  return () => {
    abortController.abort();
    stopPolling();
  };
}

/** Typed API client. Pages receive it through PageContext.api. */
export const apiClient = {
  /** @param {string} path */
  fetchJson: (path) => fetchJsonWithToken(path),
  /** @param {string} path @param {unknown} body */
  postJson: (path, body) => postJsonWithToken(path, body),

  /** @returns {Promise<any[]>} */
  listActions() {
    if (actionsRequestCache === null) {
      actionsRequestCache = fetchJsonWithToken('/api/actions').then((payload) => payload.actions).catch((error) => {
        actionsRequestCache = null;
        throw error;
      });
    }
    return actionsRequestCache;
  },

  /**
   * @param {string} actionId
   * @param {Record<string, unknown>} parameters
   * @param {boolean} confirmed
   */
  submitJob: (actionId, parameters, confirmed) => postJsonWithToken('/api/jobs', {
    action_id: actionId, parameters, confirmed,
  }),

  /** @param {string} jobId */
  fetchJob: (jobId) => fetchJsonWithToken(`/api/jobs/${encodeURIComponent(jobId)}`),

  /** @param {{state?: string, actionId?: string, limit?: number}} [filter] */
  async listJobs(filter = {}) {
    const query = new URLSearchParams();
    if (filter.state) query.set('state', filter.state);
    if (filter.actionId) query.set('action_id', filter.actionId);
    if (filter.limit) query.set('limit', String(filter.limit));
    const payload = await fetchJsonWithToken(`/api/jobs${query.toString() ? `?${query}` : ''}`);
    return payload.jobs;
  },

  /** @param {string} jobId */
  cancelJob: (jobId) => postJsonWithToken(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {}),

  subscribeToJobEvents,

  /** @param {string} path */
  listDirectory: (path) => fetchJsonWithToken(`/api/fs/list?path=${encodeURIComponent(path)}`),

  /** Makes one new folder strictly inside build/. The server refuses every other location. @param {string} path */
  createDirectory: (path) => postJsonWithToken('/api/fs/mkdir', { path }),

  /** @param {string} path */
  async readTextFile(path) {
    const response = await requestWithToken(`/api/fs/read?path=${encodeURIComponent(path)}`);
    return response.text();
  },

  /** @param {string} path @returns {Promise<Blob>} */
  async readBinaryFile(path) {
    const response = await requestWithToken(`/api/fs/read?path=${encodeURIComponent(path)}`);
    return response.blob();
  },

  listRuns: () => fetchJsonWithToken('/api/runs'),
  getServerState: () => fetchJsonWithToken('/api/server/state'),
  /** @param {string} runPath */
  switchRun: (runPath) => postJsonWithToken('/api/server/switch-run', { run_path: runPath }),
  shutdownServer: () => postJsonWithToken('/api/server/shutdown', {}),
};
