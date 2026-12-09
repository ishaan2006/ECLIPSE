// Saved-run selector backed by GET /api/runs. Shows loading, empty and failed states as text.
// onChange fires only when the user picks a run; read the initial choice with getSelectedRun().
import { apiClient, describeRequestFailure } from '../api.js';

let runPickerSequence = 0;

/**
 * @param {HTMLElement} container
 * @param {{onChange?: (run: any) => void}} options
 * @returns {{refresh: () => Promise<void>, getSelectedRun: () => any}}
 */
export function createRunPicker(container, options = {}) {
  runPickerSequence += 1;
  const selectId = `run-picker-select-${runPickerSequence}`;
  container.replaceChildren();
  container.className = 'run-picker';

  const label = document.createElement('label');
  label.htmlFor = selectId;
  label.textContent = 'Saved run';
  const select = document.createElement('select');
  select.id = selectId;
  select.dataset.runPicker = '';
  const refreshButton = document.createElement('button');
  refreshButton.type = 'button';
  refreshButton.className = 'secondary-button';
  refreshButton.textContent = 'Refresh runs';
  const statusText = document.createElement('p');
  statusText.className = 'field-help';
  statusText.setAttribute('role', 'status');
  container.append(label, select, refreshButton, statusText);

  /** @type {Map<string, any>} */
  const runRecordsByRunId = new Map();
  let selectedRunRecord = null;

  async function refresh() {
    select.disabled = true;
    select.replaceChildren(new Option('Loading runs…', '', true, true));
    statusText.className = 'field-help';
    statusText.textContent = 'Loading saved runs…';
    try {
      const runs = await apiClient.listRuns();
      runRecordsByRunId.clear();
      if (runs.length === 0) {
        select.replaceChildren(new Option('No saved runs', '', true, true));
        selectedRunRecord = null;
        statusText.textContent = 'No saved runs yet. Create one from Runs, or build the offline demo fixture there.';
        return;
      }
      for (const run of runs) runRecordsByRunId.set(run.run_id, run);
      select.replaceChildren(...runs.map((run) => new Option(`${run.run_id} · ${run.result_label || 'unlabelled'}`, run.run_id)));
      selectedRunRecord = runs[0];
      select.value = runs[0].run_id;
      statusText.textContent = `${runs.length} saved run${runs.length === 1 ? '' : 's'}.`;
    } catch (error) {
      select.replaceChildren(new Option('Runs unavailable', '', true, true));
      selectedRunRecord = null;
      statusText.className = 'field-error';
      statusText.textContent = `Could not list saved runs. ${describeRequestFailure(error)} Then press Refresh runs.`;
    } finally {
      select.disabled = false;
    }
  }

  select.addEventListener('change', () => {
    selectedRunRecord = runRecordsByRunId.get(select.value) ?? null;
    if (options.onChange && selectedRunRecord) options.onChange(selectedRunRecord);
  });
  refreshButton.addEventListener('click', refresh);

  refresh();
  return {
    refresh,
    getSelectedRun: () => selectedRunRecord,
  };
}
