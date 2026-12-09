// Top bar: active-run chip, running-jobs badge, theme toggle and the Quit button (confirm, then POST /api/server/shutdown).
import { apiClient, describeRequestFailure } from '../api.js';
import { activeRunState } from './active_run_state.js';
import { baseNameOfPath } from './display_text.js';
import { confirmAction } from './confirm_dialog.js';
import { showToast } from './toast.js';

const THEME_STORAGE_KEY = 'observatory-theme';
const THEME_CHOICES = ['system', 'light', 'dark'];
const JOBS_BADGE_REFRESH_MILLISECONDS = 4000;

/** @returns {'system' | 'light' | 'dark'} the saved choice, or 'system' when storage is blocked or empty */
export function readStoredThemeChoice() {
  try {
    const storedValue = window.localStorage.getItem(THEME_STORAGE_KEY);
    return THEME_CHOICES.includes(storedValue) ? /** @type {'system' | 'light' | 'dark'} */ (storedValue) : 'system';
  } catch (storageError) {
    // Private windows and blocked site data throw here; the page still works with the system theme.
    return 'system';
  }
}

/** @param {'system' | 'light' | 'dark'} themeChoice */
export function applyThemeChoice(themeChoice) {
  if (themeChoice === 'system') {
    document.documentElement.removeAttribute('data-theme');
  } else {
    document.documentElement.dataset.theme = themeChoice;
  }
}

/** @param {'system' | 'light' | 'dark'} themeChoice */
function saveThemeChoice(themeChoice) {
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, themeChoice);
  } catch (storageError) {
    // The choice still applies for this page view; it is only not remembered after a reload.
  }
}

/** Reads GET /api/server/state into activeRunState. Failure is returned as text, never thrown. */
export async function refreshActiveRunStateFromServer() {
  try {
    const serverState = await apiClient.getServerState();
    activeRunState.set(serverState.active_run_path ?? null);
    return null;
  } catch (error) {
    return describeRequestFailure(error);
  }
}

/**
 * @param {{pageRootElement: HTMLElement}} options
 */
export function initializeTopBar(options) {
  const runChip = /** @type {HTMLElement} */ (document.getElementById('active-run-chip'));
  const jobsBadge = /** @type {HTMLAnchorElement} */ (document.getElementById('running-jobs-badge'));
  const themeButton = /** @type {HTMLButtonElement} */ (document.getElementById('theme-toggle-btn'));
  const quitButton = /** @type {HTMLButtonElement} */ (document.getElementById('quit-button'));

  /** @param {string | null} runPath */
  const renderRunChip = (runPath) => {
    runChip.textContent = runPath ? `Run: ${baseNameOfPath(runPath)}` : 'No active run';
    runChip.title = runPath ?? 'No active run is set. Open Runs to choose or create one.';
  };
  activeRunState.subscribe(renderRunChip);
  renderRunChip(activeRunState.get());
  refreshActiveRunStateFromServer().then((failureText) => {
    if (failureText !== null) {
      runChip.textContent = 'Active run unknown';
      runChip.title = failureText;
    }
  });

  let themeChoice = readStoredThemeChoice();
  const renderThemeButton = () => {
    themeButton.textContent = `Theme: ${themeChoice[0].toUpperCase()}${themeChoice.slice(1)}`;
  };
  applyThemeChoice(themeChoice);
  renderThemeButton();
  themeButton.addEventListener('click', () => {
    themeChoice = /** @type {'system' | 'light' | 'dark'} */ (THEME_CHOICES[(THEME_CHOICES.indexOf(themeChoice) + 1) % THEME_CHOICES.length]);
    applyThemeChoice(themeChoice);
    saveThemeChoice(themeChoice);
    renderThemeButton();
  });

  let serverHasStopped = false;
  const refreshJobsBadge = async () => {
    if (document.hidden || serverHasStopped) return;
    try {
      const [runningJobs, queuedJobs] = await Promise.all([
        apiClient.listJobs({ state: 'running' }),
        apiClient.listJobs({ state: 'queued' }),
      ]);
      const activeJobCount = runningJobs.length + queuedJobs.length;
      jobsBadge.hidden = activeJobCount === 0;
      jobsBadge.textContent = `${activeJobCount} active job${activeJobCount === 1 ? '' : 's'}`;
      jobsBadge.title = 'Open Jobs to follow live logs or cancel';
    } catch (error) {
      jobsBadge.hidden = false;
      jobsBadge.textContent = 'Jobs unavailable';
      jobsBadge.title = describeRequestFailure(error);
    }
  };
  refreshJobsBadge();
  const jobsBadgeTimer = setInterval(refreshJobsBadge, JOBS_BADGE_REFRESH_MILLISECONDS);

  quitButton.addEventListener('click', async () => {
    const userConfirmed = await confirmAction({
      title: 'Quit FFN Observatory?',
      bodyText: 'This stops the local server on 127.0.0.1. Running jobs get SIGTERM and become cancelled. '
        + 'Start the server again with ./observatory.sh.',
      confirmLabel: 'Quit server',
    });
    if (!userConfirmed) return;
    try {
      await apiClient.shutdownServer();
      serverHasStopped = true;
      clearInterval(jobsBadgeTimer);
      jobsBadge.hidden = true;
      runChip.textContent = 'Server stopped';
      options.pageRootElement.replaceChildren();
      const stoppedNotice = document.createElement('section');
      stoppedNotice.className = 'placeholder-page';
      stoppedNotice.dataset.serverStopped = '';
      const stoppedHeading = document.createElement('h1');
      stoppedHeading.tabIndex = -1;
      stoppedHeading.textContent = 'Server stopped';
      const stoppedText = document.createElement('p');
      stoppedText.className = 'empty-state';
      stoppedText.setAttribute('role', 'status');
      stoppedText.textContent = 'The FFN Observatory server has stopped. You can close this tab. Start it again with ./observatory.sh.';
      stoppedNotice.append(stoppedHeading, stoppedText);
      options.pageRootElement.append(stoppedNotice);
      stoppedHeading.focus();
    } catch (error) {
      showToast(`Quit failed. ${describeRequestFailure(error)}`, 'error');
    }
  });
}
