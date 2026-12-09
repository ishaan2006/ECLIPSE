// Live console for one job: state (as text), elapsed time, last log line, Cancel, log pane and result.
// Reattaches on every call, so reopening the browser shows a running job's full log from the start.
import { apiClient, describeRequestFailure } from '../api.js';
import { showToast } from './toast.js';
import { renderJobResult } from './result_renderers.js';
import { formatElapsedSeconds, isTerminalJobState, jobStateLabel } from './display_text.js';

const MAXIMUM_LOG_LINES_KEPT_IN_PANE = 2000;
const ELAPSED_TIME_REFRESH_MILLISECONDS = 1000;

/** @param {string} tagName @param {string} [className] @param {string} [text] @returns {any} */
function createElementWithText(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

/**
 * Explains a terminal state in words, so the outcome never depends on colour.
 * @param {any} job
 * @returns {string}
 */
export function describeTerminalOutcome(job) {
  if (job.state === 'succeeded') return 'Finished successfully.';
  if (job.state === 'cancelled') return 'Stopped before it finished. Rerun it from this page or Jobs when you are ready.';
  if (job.state === 'interrupted') {
    return 'Interrupted: the server stopped while this job was running, so the process is gone. Rerun it to get a complete result.';
  }
  const errorText = job.error_message ? ` ${job.error_message}` : '';
  return `Failed with exit code ${job.exit_code ?? 'unknown'}.${errorText} Read the log above, fix the cause, then rerun.`;
}

/**
 * @param {HTMLElement} container
 * @param {string} jobId
 * @returns {() => void} unmount: stops the live updates and the elapsed-time timer
 */
export function renderJobConsoleForJob(container, jobId) {
  container.replaceChildren();
  const consoleRoot = createElementWithText('section', 'job-console');
  consoleRoot.setAttribute('aria-label', 'Job console');
  consoleRoot.dataset.jobId = jobId;

  const headerRow = createElementWithText('div', 'job-console-header');
  const stateBadge = createElementWithText('span', 'state-badge', 'loading');
  stateBadge.dataset.jobState = 'loading';
  const elapsedText = createElementWithText('span', 'job-elapsed', '');
  const cancelButton = createElementWithText('button', 'secondary-button', 'Cancel job');
  cancelButton.type = 'button';
  cancelButton.dataset.jobCancel = '';
  cancelButton.disabled = true;
  const jobLink = createElementWithText('a', '', 'Open job page');
  jobLink.href = `#/jobs/${encodeURIComponent(jobId)}`;
  headerRow.append(stateBadge, elapsedText, cancelButton, jobLink);

  const stateAnnouncement = createElementWithText('p', 'job-state-announcement');
  stateAnnouncement.setAttribute('role', 'status');
  const lastLineText = createElementWithText('p', 'job-last-line', '');
  const connectionNotice = createElementWithText('p', 'field-error');
  connectionNotice.hidden = true;
  const logPane = createElementWithText('pre', 'job-log');
  logPane.tabIndex = 0;
  logPane.setAttribute('aria-label', 'Job log');
  logPane.dataset.jobLog = '';
  const resultContainer = createElementWithText('div', 'job-result');
  resultContainer.dataset.jobResult = '';
  consoleRoot.append(headerRow, stateAnnouncement, lastLineText, connectionNotice, logPane, resultContainer);
  container.append(consoleRoot);

  /** @type {any} */
  let latestJobRecord = null;
  let renderedResultForJobState = null;
  let isUnmounted = false;
  let stopLiveUpdates = () => {};

  const renderElapsedText = () => {
    if (latestJobRecord === null) return;
    const elapsedSeconds = latestJobRecord.state === 'running' && latestJobRecord.started_at_utc
      ? (Date.now() - Date.parse(latestJobRecord.started_at_utc)) / 1000
      : latestJobRecord.elapsed_seconds;
    elapsedText.textContent = `Elapsed ${formatElapsedSeconds(elapsedSeconds)}`;
  };
  const elapsedTimer = setInterval(renderElapsedText, ELAPSED_TIME_REFRESH_MILLISECONDS);

  /** @param {string} line */
  const appendLogLine = (line) => {
    logPane.append(document.createTextNode(`${line}\n`));
    while (logPane.childNodes.length > MAXIMUM_LOG_LINES_KEPT_IN_PANE) {
      logPane.firstChild.remove();
    }
    logPane.scrollTop = logPane.scrollHeight;
  };

  /** @param {{stream: string, text: string}} logLine */
  const onLogLine = (logLine) => {
    const streamPrefix = logLine.stream === 'stderr' ? '[stderr] ' : '';
    appendLogLine(`${streamPrefix}${logLine.text}`);
    lastLineText.textContent = `Last line: ${logLine.text}`;
  };

  /** @param {any} job */
  const onJobRecord = (job) => {
    if (isUnmounted) return;
    const previousState = latestJobRecord?.state;
    latestJobRecord = job;
    stateBadge.textContent = job.state;
    stateBadge.dataset.jobState = job.state;
    renderElapsedText();
    cancelButton.disabled = isTerminalJobState(job.state);
    if (job.last_log_line) lastLineText.textContent = `Last line: ${job.last_log_line}`;
    if (job.state !== previousState) {
      stateAnnouncement.textContent = isTerminalJobState(job.state)
        ? `${jobStateLabel(job.state)}. ${describeTerminalOutcome(job)}`
        : `${jobStateLabel(job.state)}.`;
    }
    if (isTerminalJobState(job.state) && renderedResultForJobState !== job.state) {
      renderedResultForJobState = job.state;
      renderJobResult(resultContainer, job);
      stopLiveUpdates();
    }
  };

  /** @param {string} messageText */
  const onConnectionProblem = (messageText) => {
    connectionNotice.textContent = messageText;
    connectionNotice.hidden = false;
  };

  cancelButton.addEventListener('click', async () => {
    cancelButton.disabled = true;
    try {
      onJobRecord(await apiClient.cancelJob(jobId));
    } catch (error) {
      cancelButton.disabled = false;
      showToast(`Could not cancel the job. ${describeRequestFailure(error)}`, 'error');
    }
  });

  apiClient.fetchJob(jobId)
    .then((job) => {
      if (isUnmounted) return;
      onJobRecord(job);
      if (!isTerminalJobState(job.state)) {
        stopLiveUpdates = apiClient.subscribeToJobEvents(jobId, onLogLine, onJobRecord, onConnectionProblem);
      }
    })
    .catch((error) => {
      if (isUnmounted) return;
      stateBadge.textContent = 'unavailable';
      stateBadge.dataset.jobState = 'unavailable';
      stateAnnouncement.textContent = `Could not load job ${jobId}. ${describeRequestFailure(error)} Open Jobs to pick another job.`;
    });

  return () => {
    isUnmounted = true;
    clearInterval(elapsedTimer);
    stopLiveUpdates();
  };
}
