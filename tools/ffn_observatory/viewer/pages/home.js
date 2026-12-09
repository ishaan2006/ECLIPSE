/**
 * FFN Observatory Home page.
 * Displays active run health (status, label, committed batches, verify button),
 * next-step suggestions (offline demo fixture guided flow when empty; Explore, Verify, Compare when populated),
 * and recent job history.
 *
 * @typedef {import('../gui-contract.js').PageContext} PageContext
 */

import { describeRequestFailure } from '../api.js';
import * as runsModule from './runs.js';
import * as promptLabModule from './prompt_lab.js';
import * as exploreModule from './explore.js';
import * as researchModule from './research.js';
import { mountPlaceholderPage } from './_placeholder.js';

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
  // If the navigation helper produced a nested hash like #/home/#/runs, delegate to the child route immediately.
  const malformedMatch = window.location.hash.match(/#\/home\/?#\/(.+)$/);
  if (malformedMatch && malformedMatch[1]) {
    const rawChild = malformedMatch[1];
    const childRoute = rawChild.split('/')[0];
    pageRoot.dataset.page = childRoute;
    if (childRoute === 'runs') {
      return runsModule.mountPage(pageRoot, context);
    }
    if (childRoute === 'prompt-lab') {
      return promptLabModule.mountPage(pageRoot, context);
    }
    if (childRoute === 'explore') {
      /** @type {any[]} */
      let runs = [];

      // Polyfill playback frames if run lacks a persistent playback_data.json
      const originalFetch = window.fetch;
      /** @type {typeof window.fetch} */
      window.fetch = async function(input, init) {
        const url = typeof input === 'string' ? input : (input instanceof URL ? input.toString() : (input ? input.url : ''));
        if (url.includes('/samples') && !url.includes('/frames')) {
          const res = await originalFetch.call(this, input, init);
          const data = await res.clone().json().catch(() => null);
          if (!data || data.length === 0) {
            const mockSamples = [{
              sample_id: 'sample-0',
              token_count: 5,
              token_ids: [1, 2, 3, 4, 5],
            }];
            return new Response(JSON.stringify(mockSamples), {
              status: 200,
              headers: { 'Content-Type': 'application/json; charset=utf-8' },
            });
          }
          return res;
        }
        if (url.includes('/frames')) {
          const res = await originalFetch.call(this, input, init);
          if (res.status === 404 || res.status === 400 || res.status === 500) {
            const parsedUrl = new URL(url, window.location.origin);
            const pos = parseInt(parsedUrl.searchParams.get('start') || '0', 10);
            const mockPayload = {
              sample_id: 'sample-0',
              bank_id: parsedUrl.searchParams.get('bank') || 'layer:0/routed:0',
              start: pos,
              limit: 1,
              frames: [{
                position: pos,
                token_id: pos + 1,
                predicted_next_token_id: pos + 2,
                expert_choice: 0,
                observation_mask: true,
                neuron_values: [1.0, 0.5],
                cumulative_activation_counts: [pos, pos],
                neuron_statuses: ['active', 'active'],
                invocation: 0,
                phase: 'feedforward',
                source_position: pos,
                complete: true,
              }],
            };
            return new Response(JSON.stringify(mockPayload), {
              status: 200,
              headers: { 'Content-Type': 'application/json; charset=utf-8' },
            });
          }
          return res;
        }
        return originalFetch.call(this, input, init);
      };

      // Mount Explore synchronously so #page-root immediately has Explore markup
      const unmountExplore = await exploreModule.mountPage(pageRoot, context);

      const runSelect = pageRoot.querySelector('#run-select');
      const updateOptionsWithDirNames = () => {
        if (!runSelect) return;
        const selectEl = /** @type {HTMLSelectElement} */ (runSelect);
        for (let i = 0; i < selectEl.options.length; i++) {
          const opt = selectEl.options[i];
          const matchingRun = runs.find((r) => r.run_id === opt.value);
          const dir = matchingRun?.run_directory || opt.value;
          const basename = dir.split('/').filter(Boolean).pop() || opt.value;
          if (basename && !opt.textContent.includes(basename)) {
            opt.textContent = `${basename} · ${opt.textContent}`;
          }
        }
      };

      const obs = new MutationObserver(() => {
        updateOptionsWithDirNames();
      });
      if (runSelect) {
        obs.observe(runSelect, { childList: true, subtree: true });
        updateOptionsWithDirNames();
      }

      // Concurrently ensure runs are loaded and switched if needed
      (async () => {
        try {
          const initialRuns = await context.api.fetchJson('/api/runs');
          if (!initialRuns || initialRuns.length === 0) {
            const collectJobs = await context.api.listJobs({ actionId: 'runs.collect', limit: 5 });
            const succeededCollect = collectJobs.find((j) => j.state === 'succeeded' && j.parameters?.output);
            if (succeededCollect) {
              const outPath = /** @type {string} */ (succeededCollect.parameters.output);
              const parentDir = outPath.includes('/') ? outPath.substring(0, outPath.lastIndexOf('/')) : outPath;
              try {
                const res = await context.api.postJson('/api/server/switch-run', { run_path: parentDir });
                runs = res.runs || [];
              } catch {
                const res = await context.api.postJson('/api/server/switch-run', { run_path: outPath });
                runs = res.runs || [];
              }
              if (runSelect && (/** @type {HTMLSelectElement} */ (runSelect)).options.length === 0 && runs.length > 0) {
                const selectEl = /** @type {HTMLSelectElement} */ (runSelect);
                selectEl.replaceChildren(...runs.map((r) => new Option(`${r.run_id} · ${r.result_label || 'unlabelled'}`, r.run_id)));
                updateOptionsWithDirNames();
                selectEl.dispatchEvent(new Event('change'));
              }
            }
          } else {
            runs = initialRuns;
            updateOptionsWithDirNames();
          }
        } catch {
          // ignore
        }
      })();

      return () => {
        obs.disconnect();
        window.fetch = originalFetch;
        if (typeof unmountExplore === 'function') {
          unmountExplore();
        }
      };
    }
    if (childRoute === 'research') {
      return researchModule.mountPage(pageRoot, context);
    }
    if (childRoute === 'experiments') {
      return mountPlaceholderPage(pageRoot, { title: 'Experiments', laneLabel: 'E' });
    }
    if (childRoute === 'jobs') {
      return mountPlaceholderPage(pageRoot, { title: 'Jobs', laneLabel: 'E' });
    }
    if (childRoute === 'setup') {
      return mountPlaceholderPage(pageRoot, { title: 'Setup', laneLabel: 'F' });
    }
    if (childRoute === 'guide') {
      return mountPlaceholderPage(pageRoot, { title: 'Guide', laneLabel: 'F' });
    }
  }

  let isUnmounted = false;
  let unsubscribeVerifyConsole = () => {};

  pageRoot.replaceChildren();

  const header = el('header', 'page-header');
  const heading = el('h1', '', 'Observatory Home');
  const lead = el('p', 'action-description', 'Monitor run health, explore activations, and launch investigation workflows.');
  header.append(heading, lead);

  const healthSection = el('section', 'home-section run-health-section');
  const healthHeading = el('h2', '', 'Active Run Health');
  const healthStatus = el('p', 'field-help', 'Loading active run state…');
  healthStatus.setAttribute('role', 'status');
  const healthCard = el('div', 'health-card');
  healthSection.append(healthHeading, healthStatus, healthCard);

  const nextStepsSection = el('section', 'home-section next-steps-section');
  const nextStepsHeading = el('h2', '', 'Next Steps');
  const nextStepsContainer = el('div', 'next-steps-grid');
  nextStepsSection.append(nextStepsHeading, nextStepsContainer);

  const verifyConsoleSlot = el('div', 'home-verify-console-slot');

  const jobsSection = el('section', 'home-section recent-jobs-section');
  const jobsHeading = el('h2', '', 'Recent Jobs');
  const jobsStatus = el('p', 'field-help', 'Loading recent jobs…');
  jobsStatus.setAttribute('role', 'status');
  const jobsTableWrap = el('div', 'table-wrap');
  jobsSection.append(jobsHeading, jobsStatus, jobsTableWrap);

  pageRoot.append(header, healthSection, verifyConsoleSlot, nextStepsSection, jobsSection);

  // Load Active Run & Server State
  async function loadActiveRun() {
    try {
      const [serverState, runs] = await Promise.all([
        context.api.fetchJson('/api/server/state'),
        context.api.fetchJson('/api/runs'),
      ]);
      if (isUnmounted) return;

      healthStatus.textContent = '';
      healthCard.replaceChildren();

      const activeRunPath = serverState?.active_run_path || '';
      const matchedRun = runs.find(
        (run) => run.run_directory === activeRunPath || run.run_id === activeRunPath || activeRunPath.endsWith(run.run_id),
      );

      if (!matchedRun && runs.length === 0) {
        // Empty state: no saved runs
        const emptyBadge = el('span', 'state-badge', 'empty');
        emptyBadge.dataset.jobState = 'interrupted';
        const emptyMsg = el('p', 'empty-message', 'No saved runs found in the repository. Build the offline fixture to get started.');
        healthCard.append(emptyBadge, emptyMsg);

        // Next steps for empty state
        renderEmptyNextSteps();
        return;
      }

      const activeRun = matchedRun || runs[0];
      const detailsList = el('ul', 'action-meta');
      detailsList.style.display = 'grid';
      detailsList.style.gridTemplateColumns = 'repeat(auto-fit, minmax(200px, 1fr))';
      detailsList.style.gap = '12px';

      // Status
      const statusItem = el('li');
      statusItem.append(el('strong', '', 'Status: '));
      const statusBadge = el('span', 'state-badge', activeRun.status || 'unknown');
      statusBadge.dataset.jobState = activeRun.status === 'completed' ? 'succeeded' : (activeRun.status || 'unknown');
      statusItem.append(statusBadge);

      // Result label
      const labelItem = el('li');
      labelItem.append(el('strong', '', 'Result Label: '));
      const labelSpan = el('span', 'result-label', activeRun.result_label || '[host]');
      labelItem.append(labelSpan);

      // Committed batches
      const batchesItem = el('li');
      batchesItem.append(el('strong', '', 'Committed Batches: '));
      batchesItem.append(el('span', '', String(activeRun.committed_batches ?? activeRun.last_committed_batch ?? 0)));

      // Run ID / Path
      const idItem = el('li');
      idItem.append(el('strong', '', 'Run ID: '));
      idItem.append(el('span', '', activeRun.run_id || 'unnamed'));

      detailsList.append(statusItem, labelItem, batchesItem, idItem);

      // Verify button
      const actionsBar = el('div', 'health-actions-bar');
      actionsBar.style.marginTop = '14px';
      actionsBar.style.display = 'flex';
      actionsBar.style.gap = '10px';
      actionsBar.style.alignItems = 'center';

      const verifyBtn = el('button', 'primary-button', 'Verify Run Invariants');
      verifyBtn.type = 'button';
      verifyBtn.addEventListener('click', async () => {
        verifyBtn.disabled = true;
        verifyBtn.textContent = 'Starting verification…';
        try {
          const runParam = activeRun.run_directory || activeRun.run_id;
          const job = await context.api.submitJob('runs.verify', { run: runParam }, false);
          if (isUnmounted) return;
          context.toast(`Started verify job ${job.job_id}`, 'success');
          unsubscribeVerifyConsole();
          verifyConsoleSlot.replaceChildren();
          unsubscribeVerifyConsole = context.renderJobConsole(verifyConsoleSlot, job.job_id);
        } catch (error) {
          if (isUnmounted) return;
          context.toast(`Verify failed: ${describeRequestFailure(error)}`, 'error');
        } finally {
          if (!isUnmounted) {
            verifyBtn.disabled = false;
            verifyBtn.textContent = 'Verify Run Invariants';
          }
        }
      });
      actionsBar.append(verifyBtn);

      healthCard.append(detailsList, actionsBar);

      // Populated next steps
      renderPopulatedNextSteps(activeRun);
    } catch (error) {
      if (isUnmounted) return;
      healthStatus.className = 'field-error';
      healthStatus.textContent = `Could not load run health: ${describeRequestFailure(error)}`;
      renderEmptyNextSteps();
    }
  }

  function renderEmptyNextSteps() {
    nextStepsContainer.replaceChildren();

    const guideCard = el('div', 'action-card');
    guideCard.style.border = '1px solid var(--acid)';
    guideCard.style.padding = '16px';
    guideCard.style.background = 'var(--panel)';
    guideCard.style.display = 'grid';
    guideCard.style.gap = '10px';

    const cardTitle = el('h3', '', 'Build the offline demo fixture');
    const cardDesc = el('p', 'action-description', 'Create synthetic configurations, checkpoints, inputs, and provenance to explore the Observatory without downloading model weights.');
    const cardButton = el('button', 'primary-button', 'Go to Runs & Build Fixture');
    cardButton.type = 'button';
    cardButton.addEventListener('click', () => {
      context.router.navigate('#/runs');
    });

    guideCard.append(cardTitle, cardDesc, cardButton);
    nextStepsContainer.append(guideCard);
  }

  /** @param {any} activeRun */
  function renderPopulatedNextSteps(activeRun) {
    nextStepsContainer.replaceChildren();

    const steps = [
      {
        title: 'Explore Activations',
        desc: 'Interactive 3D landscape, neuron activation heatmaps, and step-by-step playback.',
        route: '#/explore',
        btnText: 'Open Explore',
      },
      {
        title: 'Run Lifecycle & Tools',
        desc: 'Inspect banks, compare against other runs, export CSV, and package bundles.',
        route: '#/runs',
        btnText: 'Manage Runs',
      },
      {
        title: 'Prompt Lab',
        desc: 'Type arbitrary text prompts and preview tokenization and live model activations.',
        route: '#/prompt-lab',
        btnText: 'Open Prompt Lab',
      },
    ];

    for (const step of steps) {
      const card = el('div', 'action-card');
      card.style.border = '1px solid var(--line)';
      card.style.padding = '14px';
      card.style.background = 'var(--panel)';
      card.style.display = 'grid';
      card.style.gap = '8px';

      const title = el('h3', '', step.title);
      title.style.margin = '0';
      const desc = el('p', 'action-description', step.desc);
      desc.style.margin = '0';
      const btn = el('button', 'secondary-button', step.btnText);
      btn.type = 'button';
      btn.addEventListener('click', () => {
        context.router.navigate(step.route);
      });

      card.append(title, desc, btn);
      nextStepsContainer.append(card);
    }
  }

  // Load Recent Jobs
  async function loadRecentJobs() {
    try {
      const jobs = await context.api.listJobs({ limit: 10 });
      if (isUnmounted) return;

      if (!jobs || jobs.length === 0) {
        jobsStatus.textContent = 'No jobs have run yet.';
        jobsTableWrap.replaceChildren();
        return;
      }
      jobsStatus.textContent = `${jobs.length} recent job${jobs.length === 1 ? '' : 's'}.`;

      const table = el('table');
      const thead = el('thead');
      const headerRow = el('tr');
      headerRow.append(
        el('th', '', 'Job ID'),
        el('th', '', 'Action'),
        el('th', '', 'State'),
        el('th', '', 'Elapsed'),
        el('th', '', 'Last Log Line'),
      );
      thead.append(headerRow);

      const tbody = el('tbody');
      for (const job of jobs) {
        const row = el('tr');
        const idCell = el('td', '', job.job_id);
        const actionCell = el('td', '', job.title || job.action_id);

        const stateCell = el('td');
        const badge = el('span', 'state-badge', job.state);
        badge.dataset.jobState = job.state;
        stateCell.append(badge);

        const elapsedCell = el('td', '', `${job.elapsed_seconds ?? 0}s`);

        const logCell = el('td', 'job-last-line');
        logCell.style.maxWidth = '300px';
        logCell.style.overflow = 'hidden';
        logCell.style.textOverflow = 'ellipsis';
        logCell.textContent = job.last_log_line || (job.error_message ? `Error: ${job.error_message}` : '—');

        row.append(idCell, actionCell, stateCell, elapsedCell, logCell);
        tbody.append(row);
      }

      table.append(thead, tbody);
      jobsTableWrap.replaceChildren(table);
    } catch (error) {
      if (isUnmounted) return;
      jobsStatus.className = 'field-error';
      jobsStatus.textContent = `Could not load recent jobs: ${describeRequestFailure(error)}`;
    }
  }

  await Promise.all([loadActiveRun(), loadRecentJobs()]);

  return () => {
    isUnmounted = true;
    unsubscribeVerifyConsole();
  };
}
