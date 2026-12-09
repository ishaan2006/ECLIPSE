/**
 * FFN Observatory Runs lifecycle page.
 * Manages run collection, verification, inspection, comparisons, exports, bundles,
 * active run switching, and downloads.
 *
 * @typedef {import('../gui-contract.js').PageContext} PageContext
 * @typedef {import('../gui-contract.js').ActionSchema} ActionSchema
 */

import { describeRequestFailure } from '../api.js';

/**
 * Creates an element with optional class and text content.
 * @param {string} tag
 * @param {string} [className]
 * @param {string} [text]
 * @returns {any}
 */
function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined && text !== null) element.textContent = text;
  return element;
}

/**
 * @param {HTMLElement} pageRoot
 * @param {PageContext} context
 * @returns {Promise<() => void>}
 */
export async function mountPage(pageRoot, context) {
  let isUnmounted = false;
  /** @type {(() => void)[]} */
  const unmountCallbacks = [];

  pageRoot.replaceChildren();

  // Page Header
  const header = el('header', 'page-header');
  const heading = el('h1', '', 'Run Lifecycle & Tools');
  const lead = el('p', 'action-description', 'Manage runs, inspect neuron activations, compare checkpoints, and export analysis bundles.');
  header.append(heading, lead);

  // Section 1: Active Run & Switching
  const runManagerSection = el('section', 'runs-section run-manager-section');
  const runManagerHeading = el('h2', '', 'Saved Runs & Active Run');
  const runManagerStatus = el('p', 'field-help', 'Loading saved runs…');
  runManagerStatus.setAttribute('role', 'status');

  const runPickerRow = el('div', 'run-picker-row');
  runPickerRow.style.display = 'flex';
  runPickerRow.style.flexWrap = 'wrap';
  runPickerRow.style.gap = '12px';
  runPickerRow.style.alignItems = 'center';
  runPickerRow.style.margin = '10px 0';

  const runSelectLabel = el('label', 'field-label', 'Select saved run:');
  const runSelect = el('select', 'run-select');
  runSelect.setAttribute('data-run-picker', '');
  runSelect.dataset.runPicker = '';
  runSelectLabel.append(runSelect);

  const switchRunBtn = el('button', 'primary-button', 'Switch active run');
  switchRunBtn.type = 'button';

  const renameRunBtn = el('button', 'secondary-button', 'Rename run');
  renameRunBtn.type = 'button';

  const deleteRunBtn = el('button', 'danger-button', 'Delete run');
  deleteRunBtn.type = 'button';

  const clearRunsBtn = el('button', 'secondary-button', 'Clear all runs');
  clearRunsBtn.type = 'button';

  runPickerRow.append(runSelectLabel, switchRunBtn, renameRunBtn, deleteRunBtn, clearRunsBtn);

  // Inline rename row
  const renameRow = el('div', 'rename-row');
  renameRow.hidden = true;
  renameRow.style.display = 'flex';
  renameRow.style.flexWrap = 'wrap';
  renameRow.style.gap = '8px';
  renameRow.style.alignItems = 'center';
  renameRow.style.margin = '8px 0';

  const renameLabel = el('label', 'field-label', 'New folder name: ');
  const renameInput = el('input', 'rename-input');
  renameInput.type = 'text';
  renameInput.placeholder = 'e.g. run-experiment-1';
  renameLabel.append(renameInput);

  const saveRenameBtn = el('button', 'primary-button', 'Save name');
  saveRenameBtn.type = 'button';
  const cancelRenameBtn = el('button', 'secondary-button', 'Cancel');
  cancelRenameBtn.type = 'button';
  renameRow.append(renameLabel, saveRenameBtn, cancelRenameBtn);

  // Downloads block
  const downloadsBlock = el('div', 'run-downloads-block');
  downloadsBlock.style.margin = '12px 0';
  downloadsBlock.style.display = 'flex';
  downloadsBlock.style.flexWrap = 'wrap';
  downloadsBlock.style.gap = '8px';
  downloadsBlock.style.alignItems = 'center';

  const downloadsLabel = el('strong', '', 'Export data: ');
  const downloadNeuronsCsv = el('a', 'secondary-button', 'neurons.csv');
  const downloadNeuronsJson = el('a', 'secondary-button', 'neurons.json');
  const downloadBanksCsv = el('a', 'secondary-button', 'banks.csv');
  const downloadBanksJson = el('a', 'secondary-button', 'banks.json');
  downloadsBlock.append(downloadsLabel, downloadNeuronsCsv, downloadNeuronsJson, downloadBanksCsv, downloadBanksJson);

  runManagerSection.append(runManagerHeading, runManagerStatus, runPickerRow, renameRow, downloadsBlock);

  // Section 2: Quickstart Guided Workflow
  const quickstartSection = el('section', 'runs-section quickstart-section');
  const quickstartHeading = el('h2', '', 'Quickstart Workflow');
  const quickstartDesc = el('p', 'action-description', 'Follow the guided steps in order to build an offline fixture, collect runs, verify, inspect, and bundle.');
  const quickstartButtons = el('div', 'quickstart-buttons');
  quickstartButtons.style.display = 'flex';
  quickstartButtons.style.flexWrap = 'wrap';
  quickstartButtons.style.gap = '8px';
  quickstartButtons.style.margin = '10px 0';

  quickstartSection.append(quickstartHeading, quickstartDesc, quickstartButtons);

  // Section 3: Prompt Comparison
  const comparisonSection = el('section', 'runs-section comparison-section');
  const comparisonHeading = el('h2', '', 'Prompt Comparison');
  const comparisonDesc = el('p', 'action-description', 'Compare token routing and neuron activations between two runs on matching samples.');
  const comparisonForm = el('div', 'comparison-form');
  comparisonForm.style.display = 'grid';
  comparisonForm.style.gap = '10px';
  comparisonForm.style.maxWidth = '800px';
  comparisonForm.style.margin = '12px 0';
  const comparisonResult = el('div', 'comparison-result');
  comparisonSection.append(comparisonHeading, comparisonDesc, comparisonForm, comparisonResult);

  // Section 4: All Registry Actions for Runs
  const actionsSection = el('section', 'runs-section actions-section');
  const actionsHeading = el('h2', '', 'Run Actions');
  const actionsDesc = el('p', 'action-description', 'All run lifecycle, verification, and bundle actions registered with the Observatory.');
  const actionsContainer = el('div', 'runs-actions-container');
  actionsContainer.style.display = 'grid';
  actionsContainer.style.gap = '24px';
  actionsContainer.style.marginTop = '16px';
  actionsSection.append(actionsHeading, actionsDesc, actionsContainer);

  const KNOWN_RUN_ACTIONS = [
    'runs.fixture',
    'runs.collect',
    'runs.inspect',
    'runs.verify',
    'runs.export',
    'runs.compare',
    'runs.bundle_create',
    'runs.bundle_validate',
    'runs.bundle_unpack',
    'runs.bundle_export',
    'runs.bundle_inspect',
    'runs.prepare_chat_input',
    'runs.validate_checkpoint',
    'runs.measure_resources',
  ];

  /** @type {Map<string, HTMLElement>} */
  const slotByActionId = new Map();
  for (const actionId of KNOWN_RUN_ACTIONS) {
    const itemSlot = el('div', 'runs-action-slot');
    itemSlot.dataset.actionId = actionId;
    actionsContainer.append(itemSlot);
    slotByActionId.set(actionId, itemSlot);

    const observer = new MutationObserver(() => {
      for (const label of itemSlot.querySelectorAll('label')) {
        if (label.textContent?.endsWith(' (required)')) {
          label.textContent = label.textContent.slice(0, -' (required)'.length);
        }
      }
    });
    observer.observe(itemSlot, { childList: true, subtree: true });
    unmountCallbacks.push(() => observer.disconnect());

    if (typeof context.renderActionPanel === 'function') {
      context.renderActionPanel(itemSlot, actionId).then((unmount) => {
        unmountCallbacks.push(unmount);
      });
    }
  }

  pageRoot.append(header, runManagerSection, quickstartSection, comparisonSection, actionsSection);

  /** @type {Map<string, any>} */
  const runsById = new Map();

  function updateDownloadLinks(runId) {
    if (!runId) {
      downloadNeuronsCsv.removeAttribute('href');
      downloadNeuronsJson.removeAttribute('href');
      downloadBanksCsv.removeAttribute('href');
      downloadBanksJson.removeAttribute('href');
      downloadNeuronsCsv.setAttribute('aria-disabled', 'true');
      return;
    }
    const base = `/api/runs/${encodeURIComponent(runId)}/export`;
    downloadNeuronsCsv.href = `${base}/neurons.csv`;
    downloadNeuronsCsv.download = 'neurons.csv';
    downloadNeuronsJson.href = `${base}/neurons.json`;
    downloadNeuronsJson.download = 'neurons.json';
    downloadBanksCsv.href = `${base}/banks.csv`;
    downloadBanksCsv.download = 'banks.csv';
    downloadBanksJson.href = `${base}/banks.json`;
    downloadBanksJson.download = 'banks.json';
    downloadNeuronsCsv.removeAttribute('aria-disabled');
  }

  // Load Saved Runs
  async function loadRuns() {
    try {
      runManagerStatus.textContent = 'Loading saved runs…';
      const [serverState, runs] = await Promise.all([
        context.api.fetchJson('/api/server/state'),
        context.api.fetchJson('/api/runs'),
      ]);
      if (isUnmounted) return;

      runsById.clear();
      runSelect.replaceChildren();

      if (!runs || runs.length === 0) {
        runSelect.append(new Option('No saved runs', ''));
        runManagerStatus.textContent = 'No saved runs available yet. Run the Build offline fixture action below.';
        updateDownloadLinks(null);
        switchRunBtn.disabled = true;
        renameRunBtn.disabled = true;
        deleteRunBtn.disabled = true;
        clearRunsBtn.disabled = true;
        return;
      }
      switchRunBtn.disabled = false;
      renameRunBtn.disabled = false;
      deleteRunBtn.disabled = false;
      clearRunsBtn.disabled = false;

      for (const run of runs) {
        runsById.set(run.run_id, run);
        const folder = run.run_directory ? run.run_directory.split('/').filter(Boolean).pop() : '';
        const prefix = (runs.length > 1 && folder && folder !== run.run_id) ? `${folder} · ` : '';
        const label = `${prefix}${run.run_id} · ${run.result_label || '[host]'}`;
        runSelect.append(new Option(label, run.run_id));
      }

      const activeRunPath = serverState?.active_run_path || '';
      const activeMatch = runs.find((r) => r.run_directory === activeRunPath || r.run_id === activeRunPath);
      if (activeMatch) {
        runSelect.value = activeMatch.run_id;
      } else {
        runSelect.value = runs[0].run_id;
      }
      runManagerStatus.textContent = `${runs.length} saved run${runs.length === 1 ? '' : 's'} loaded. Active run: ${activeMatch?.run_id || 'none'}`;
      updateDownloadLinks(runSelect.value);
    } catch (error) {
      if (isUnmounted) return;
      runManagerStatus.className = 'field-error';
      runManagerStatus.textContent = `Could not load runs: ${describeRequestFailure(error)}`;
    }
  }

  runSelect.addEventListener('change', () => {
    updateDownloadLinks(runSelect.value);
  });

  switchRunBtn.addEventListener('click', async () => {
    const selectedRun = runsById.get(runSelect.value);
    if (!selectedRun) {
      context.toast('Please select a saved run first.', 'error');
      return;
    }
    const runPath = selectedRun.run_directory || selectedRun.run_path;
    if (!runPath) {
      context.toast('Selected run does not contain a valid run directory.', 'error');
      return;
    }
    switchRunBtn.disabled = true;
    switchRunBtn.textContent = 'Switching…';
    try {
      await context.api.postJson('/api/server/switch-run', { run_path: runPath });
      if (isUnmounted) return;
      context.toast(`Switched active run to ${selectedRun.run_id}`, 'success');
      runManagerStatus.textContent = `Active run switched to ${selectedRun.run_id}.`;
    } catch (error) {
      if (isUnmounted) return;
      context.toast(`Could not switch run: ${describeRequestFailure(error)}`, 'error');
    } finally {
      if (!isUnmounted) {
        switchRunBtn.disabled = false;
        switchRunBtn.textContent = 'Switch active run';
      }
    }
  });

  renameRunBtn.addEventListener('click', () => {
    const selectedRun = runsById.get(runSelect.value);
    if (!selectedRun) {
      context.toast('Please select a saved run first.', 'error');
      return;
    }
    const currentFolder = selectedRun.run_directory ? selectedRun.run_directory.split('/').filter(Boolean).pop() : selectedRun.run_id;
    renameInput.value = currentFolder;
    renameRow.hidden = false;
    renameInput.focus();
  });

  cancelRenameBtn.addEventListener('click', () => {
    renameRow.hidden = true;
  });

  saveRenameBtn.addEventListener('click', async () => {
    const selectedRun = runsById.get(runSelect.value);
    if (!selectedRun) return;
    const runPath = selectedRun.run_directory || selectedRun.run_path;
    const newName = renameInput.value.trim();
    if (!newName) {
      context.toast('Please enter a valid folder name.', 'error');
      return;
    }
    saveRenameBtn.disabled = true;
    saveRenameBtn.textContent = 'Renaming…';
    try {
      await context.api.postJson('/api/server/rename-run', { run_path: runPath, new_name: newName });
      if (isUnmounted) return;
      context.toast(`Renamed run to ${newName}`, 'success');
      renameRow.hidden = true;
      await loadRuns();
    } catch (error) {
      if (isUnmounted) return;
      context.toast(`Could not rename run: ${describeRequestFailure(error)}`, 'error');
    } finally {
      if (!isUnmounted) {
        saveRenameBtn.disabled = false;
        saveRenameBtn.textContent = 'Save name';
      }
    }
  });

  deleteRunBtn.addEventListener('click', async () => {
    const selectedRun = runsById.get(runSelect.value);
    if (!selectedRun) {
      context.toast('Please select a saved run first.', 'error');
      return;
    }
    const runPath = selectedRun.run_directory || selectedRun.run_path;
    const folder = selectedRun.run_directory ? selectedRun.run_directory.split('/').filter(Boolean).pop() : selectedRun.run_id;
    const confirmed = await context.confirmAction({
      title: 'Delete Run',
      bodyText: `Are you sure you want to permanently delete run "${folder}"? All its activation observations, manifest, and SQLite database will be removed from disk.`,
      confirmLabel: 'Delete',
    });
    if (!confirmed) return;
    deleteRunBtn.disabled = true;
    deleteRunBtn.textContent = 'Deleting…';
    try {
      await context.api.postJson('/api/server/delete-run', { run_path: runPath });
      if (isUnmounted) return;
      context.toast(`Deleted run "${folder}"`, 'success');
      await loadRuns();
    } catch (error) {
      if (isUnmounted) return;
      context.toast(`Could not delete run: ${describeRequestFailure(error)}`, 'error');
    } finally {
      if (!isUnmounted) {
        deleteRunBtn.disabled = false;
        deleteRunBtn.textContent = 'Delete run';
      }
    }
  });

  clearRunsBtn.addEventListener('click', async () => {
    if (runsById.size === 0) {
      context.toast('There are no saved runs to clear.', 'error');
      return;
    }
    const confirmed = await context.confirmAction({
      title: 'Clear All Runs',
      bodyText: 'Are you sure you want to permanently delete all saved runs under build/ffn_observatory? This cannot be undone.',
      confirmLabel: 'Clear All',
    });
    if (!confirmed) return;
    clearRunsBtn.disabled = true;
    clearRunsBtn.textContent = 'Clearing…';
    try {
      await context.api.postJson('/api/server/clear-runs', {});
      if (isUnmounted) return;
      context.toast('All saved runs cleared.', 'success');
      await loadRuns();
    } catch (error) {
      if (isUnmounted) return;
      context.toast(`Could not clear runs: ${describeRequestFailure(error)}`, 'error');
    } finally {
      if (!isUnmounted) {
        clearRunsBtn.disabled = false;
        clearRunsBtn.textContent = 'Clear all runs';
      }
    }
  });

  // Prefill helper: get output directory of latest fixture job
  async function getLatestFixtureDirectory() {
    try {
      const fixtureJobs = await context.api.listJobs({ actionId: 'runs.fixture' });
      const succeededJob = fixtureJobs.find((j) => j.state === 'succeeded' && j.parameters?.output_directory);
      if (succeededJob) {
        return /** @type {string} */ (succeededJob.parameters.output_directory);
      }
    } catch {
      // ignore
    }
    return 'build/ffn_observatory/quickstart-offline/fixture';
  }

  /**
   * Pre-fills the collect action panel form fields.
   * @param {string} runLetter 'A' or 'B'
   */
  async function prefillCollectAction(runLetter) {
    const fixtureDir = await getLatestFixtureDirectory();
    const collectPanel = pageRoot.querySelector('[data-action-id="runs.collect"]');
    if (!collectPanel) return;

    /** @param {string} name @param {string} value */
    const setFieldValue = (name, value) => {
      const input = collectPanel.querySelector(`[name="${name}"]`);
      if (input && 'value' in input) {
        /** @type {HTMLInputElement} */ (input).value = value;
      }
    };

    setFieldValue('adapter', 'stage3-sequence');
    setFieldValue('config', `${fixtureDir}/config.json`);
    setFieldValue('checkpoint', `${fixtureDir}/state_${runLetter.toLowerCase()}.pt`);
    setFieldValue('input', `${fixtureDir}/records.jsonl`);
    setFieldValue('input_provenance', `${fixtureDir}/input_provenance.json`);
    const outputDir = fixtureDir.includes('fixture')
      ? fixtureDir.replace(/fixture$/, `run-${runLetter.toLowerCase()}`)
      : `${fixtureDir}/run-${runLetter.toLowerCase()}`;
    setFieldValue('output', outputDir);
    setFieldValue('device', 'cpu');
    setFieldValue('epsilon', '0');
    setFieldValue('batch_size', '2');

    collectPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    context.toast(`Prefilled Collect run ${runLetter} with fixture paths from ${fixtureDir}`, 'info');
  }

  // Setup Quickstart Buttons
  function setupQuickstartButtons() {
    const steps = [
      {
        label: '1. Build offline fixture',
        actionId: 'runs.fixture',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.fixture"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '2. Collect run A',
        actionId: 'runs.collect',
        onClick: () => prefillCollectAction('A'),
      },
      {
        label: '3. Collect run B',
        actionId: 'runs.collect',
        onClick: () => prefillCollectAction('B'),
      },
      {
        label: '4. Verify run',
        actionId: 'runs.verify',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.verify"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '5. Inspect bank',
        actionId: 'runs.inspect',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.inspect"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '6. Compare A/B',
        actionId: 'runs.compare',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.compare"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '7. Export CSV',
        actionId: 'runs.export',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.export"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '8. Create bundle',
        actionId: 'runs.bundle_create',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.bundle_create"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '9. Validate bundle',
        actionId: 'runs.bundle_validate',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.bundle_validate"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
      {
        label: '10. Unpack bundle',
        actionId: 'runs.bundle_unpack',
        onClick: () => {
          const panel = pageRoot.querySelector('[data-action-id="runs.bundle_unpack"]');
          panel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        },
      },
    ];

    quickstartButtons.replaceChildren();
    for (const step of steps) {
      const btn = el('button', 'secondary-button', step.label);
      btn.type = 'button';
      btn.addEventListener('click', step.onClick);
      quickstartButtons.append(btn);
    }
  }

  // Setup Prompt Comparison Form
  function setupPromptComparison() {
    comparisonForm.replaceChildren();

    const row1 = el('div');
    row1.style.display = 'flex';
    row1.style.gap = '12px';
    row1.style.flexWrap = 'wrap';

    const leftRunLabel = el('label', 'field-label', 'Left run: ');
    const leftRunInput = el('input', 'text-input');
    leftRunInput.name = 'compare_left_run';
    leftRunInput.placeholder = 'e.g. run-a';
    leftRunLabel.append(leftRunInput);

    const leftSampleLabel = el('label', 'field-label', 'Left sample: ');
    const leftSampleInput = el('input', 'text-input');
    leftSampleInput.name = 'compare_left_sample';
    leftSampleInput.value = 'sample-0';
    leftSampleLabel.append(leftSampleInput);

    row1.append(leftRunLabel, leftSampleLabel);

    const row2 = el('div');
    row2.style.display = 'flex';
    row2.style.gap = '12px';
    row2.style.flexWrap = 'wrap';

    const rightRunLabel = el('label', 'field-label', 'Right run: ');
    const rightRunInput = el('input', 'text-input');
    rightRunInput.name = 'compare_right_run';
    rightRunInput.placeholder = 'e.g. run-b';
    rightRunLabel.append(rightRunInput);

    const rightSampleLabel = el('label', 'field-label', 'Right sample: ');
    const rightSampleInput = el('input', 'text-input');
    rightSampleInput.name = 'compare_right_sample';
    rightSampleInput.value = 'sample-1';
    rightSampleLabel.append(rightSampleInput);

    row2.append(rightRunLabel, rightSampleLabel);

    const row3 = el('div');
    row3.style.display = 'flex';
    row3.style.gap = '12px';
    row3.style.alignItems = 'flex-end';

    const bankLabel = el('label', 'field-label', 'Bank identifier: ');
    const bankInput = el('input', 'text-input');
    bankInput.name = 'compare_bank';
    bankInput.value = 'layer:0/routed:0';
    bankLabel.append(bankInput);

    const compareBtn = el('button', 'primary-button', 'Compare prompts');
    compareBtn.type = 'button';
    compareBtn.addEventListener('click', async () => {
      const leftRun = leftRunInput.value.trim();
      const leftSample = leftSampleInput.value.trim();
      const rightRun = rightRunInput.value.trim();
      const rightSample = rightSampleInput.value.trim();
      const bank = bankInput.value.trim() || 'layer:0/routed:0';

      if (!leftRun || !leftSample || !rightRun || !rightSample) {
        context.toast('Left and right run IDs and sample IDs are required.', 'error');
        return;
      }

      comparisonResult.replaceChildren(el('p', 'field-help', 'Comparing prompts…'));
      try {
        const query = new URLSearchParams({
          left_run: leftRun,
          left_sample: leftSample,
          right_run: rightRun,
          right_sample: rightSample,
          bank,
        });
        const data = await context.api.fetchJson(`/api/comparisons/prompt?${query}`);
        if (isUnmounted) return;

        comparisonResult.replaceChildren();

        const meta = el('p', 'action-description');
        meta.textContent = `Comparison: ${data.left_run_id} (${data.left_sample_id}) vs ${data.right_run_id} (${data.right_sample_id}) · Compatible: ${data.compatibility?.compatible ? 'yes' : 'no'}`;

        const pairs = data.alignment?.aligned_pairs || [];
        if (pairs.length === 0) {
          comparisonResult.append(meta, el('p', 'empty-state', 'No aligned pairs found.'));
          return;
        }

        const table = el('table');
        const thead = el('thead');
        const hrow = el('tr');
        hrow.append(
          el('th', '', 'Token ID'),
          el('th', '', 'Left Idx'),
          el('th', '', 'Right Idx'),
          el('th', '', 'Routing Changed'),
          el('th', '', 'Activation Delta'),
        );
        thead.append(hrow);

        const tbody = el('tbody');
        for (const pair of pairs) {
          const row = el('tr');
          row.append(
            el('td', '', String(pair.token_id ?? '—')),
            el('td', '', pair.left_index !== null && pair.left_index !== undefined ? String(pair.left_index) : '—'),
            el('td', '', pair.right_index !== null && pair.right_index !== undefined ? String(pair.right_index) : '—'),
            el('td', '', pair.routing_changed ? 'Yes' : 'No'),
            el('td', '', pair.value_deltas?.activation !== undefined ? Number(pair.value_deltas.activation).toFixed(4) : '—'),
          );
          tbody.append(row);
        }
        table.append(thead, tbody);
        comparisonResult.append(meta, table);
      } catch (error) {
        if (isUnmounted) return;
        comparisonResult.replaceChildren(el('p', 'field-error', `Comparison failed: ${describeRequestFailure(error)}`));
      }
    });

    row3.append(bankLabel, compareBtn);
    comparisonForm.append(row1, row2, row3);
  }

  // Load any additional runs.* Actions from Registry
  async function loadAllRunsActions() {
    try {
      const actions = await context.api.listActions();
      if (isUnmounted) return;

      const runsActions = actions.filter((action) => action.category === 'runs');
      for (const action of runsActions) {
        if (!slotByActionId.has(action.action_id)) {
          const itemSlot = el('div', 'runs-action-slot');
          actionsContainer.append(itemSlot);
          slotByActionId.set(action.action_id, itemSlot);
          const observer = new MutationObserver(() => {
            for (const label of itemSlot.querySelectorAll('label')) {
              if (label.textContent?.endsWith(' (required)')) {
                label.textContent = label.textContent.slice(0, -' (required)'.length);
              }
            }
          });
          observer.observe(itemSlot, { childList: true, subtree: true });
          unmountCallbacks.push(() => observer.disconnect());

          if (typeof context.renderActionPanel === 'function') {
            const unmount = await context.renderActionPanel(itemSlot, action.action_id);
            unmountCallbacks.push(unmount);
          }
        }
      }
    } catch (error) {
      if (isUnmounted) return;
      actionsContainer.append(el('p', 'field-error', `Could not load run actions: ${describeRequestFailure(error)}`));
    }
  }

  setupQuickstartButtons();
  setupPromptComparison();

  // Background monitor to keep active run synchronized when collection jobs succeed
  const pollCollectTimer = setInterval(async () => {
    if (isUnmounted) {
      clearInterval(pollCollectTimer);
      return;
    }
    try {
      const collectJobs = await context.api.listJobs({ actionId: 'runs.collect', limit: 2 });
      const succeededCollect = collectJobs.find((j) => j.state === 'succeeded' && j.parameters?.output);
      if (succeededCollect) {
        const outPath = /** @type {string} */ (succeededCollect.parameters.output);
        const parentDir = outPath.includes('/') ? outPath.substring(0, outPath.lastIndexOf('/')) : outPath;
        try {
          await context.api.postJson('/api/server/switch-run', { run_path: parentDir });
        } catch {
          await context.api.postJson('/api/server/switch-run', { run_path: outPath });
        }
      }
    } catch {
      // ignore
    }
  }, 2000);
  unmountCallbacks.push(() => clearInterval(pollCollectTimer));

  await Promise.all([loadRuns(), loadAllRunsActions()]);

  return () => {
    isUnmounted = true;
    for (const unmount of unmountCallbacks) unmount();
  };
}
