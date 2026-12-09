/** Jobs page: inspect persisted jobs and reattach a live log console. */

function createElement(tagName, text) {
  const element = document.createElement(tagName);
  if (text !== undefined) element.textContent = text;
  return element;
}

export async function mountPage(pageRoot, context) {
  pageRoot.replaceChildren();
  const heading = createElement('h1', 'Jobs');
  const filterLabel = createElement('label', 'State ');
  const filter = document.createElement('select');
  for (const state of ['', 'queued', 'running', 'succeeded', 'failed', 'cancelled', 'interrupted']) {
    const option = createElement('option', state || 'All states');
    option.value = state;
    filter.append(option);
  }
  filterLabel.append(filter);
  const status = createElement('p', 'Loading jobs…');
  status.setAttribute('role', 'status');
  const jobsRoot = createElement('div');
  pageRoot.append(heading, filterLabel, status, jobsRoot);
  let consoleCleanups = [];
  let cancelled = false;

  async function refreshJobs() {
    status.textContent = 'Loading jobs…';
    jobsRoot.replaceChildren();
    consoleCleanups.forEach((cleanup) => cleanup());
    consoleCleanups = [];
    try {
      const jobs = await context.api.listJobs(filter.value ? { state: filter.value } : {});
      if (cancelled) return;
      if (!jobs.length) {
        status.textContent = 'No jobs match this state. Jobs appear here after you submit an action.';
        return;
      }
      status.textContent = `${jobs.length} job${jobs.length === 1 ? '' : 's'} found.`;
      for (const job of jobs) {
        const article = createElement('section');
        article.className = 'heatmap-panel';
        article.append(createElement('h2', job.title), createElement('p', `${job.state} · ${job.created_at_utc}`));
        const consoleRoot = createElement('div');
        article.append(consoleRoot);
        if (job.state === 'queued' || job.state === 'running') {
          const cleanup = context.renderJobConsole(consoleRoot, job.job_id);
          consoleCleanups.push(cleanup);
        } else {
          const details = createElement('details');
          details.append(createElement('summary', 'Command and result'));
          const argv = createElement('pre', job.argv_display.join(' '));
          const result = createElement('pre', job.result ? JSON.stringify(job.result.parsed, null, 2) : job.error_message || 'No result data');
          details.append(argv, result);
          article.append(details);
        }
        const rerunButton = createElement('button', 'Rerun job');
        rerunButton.type = 'button';
        rerunButton.addEventListener('click', async () => {
          rerunButton.disabled = true;
          try {
            const actionResponse = await context.api.listActions();
            const actions = Array.isArray(actionResponse) ? actionResponse : actionResponse.actions;
            const action = actions.find((candidate) => candidate.action_id === job.action_id);
            if (!action) throw new Error(`Action ${job.action_id} is no longer registered`);
            const confirmed = !action.requires_confirmation || await context.confirmAction({
              title: `Rerun ${job.title}`,
              bodyText: `${action.confirmation_text || action.description}\nRerun of job ${job.job_id}.`,
              confirmLabel: 'Rerun job',
            });
            if (!confirmed) return;
            await context.api.postJson('/api/jobs', {
              action_id: job.action_id,
              parameters: job.parameters,
              confirmed,
              rerun_of: job.job_id,
            });
            context.toast(`Queued a rerun of ${job.title}.`, 'success');
            await refreshJobs();
          } catch (error) {
            context.toast(`Could not rerun ${job.title}: ${error.message}. Check the action inputs and local server.`, 'error');
          } finally {
            rerunButton.disabled = false;
          }
        });
        article.append(rerunButton);
        jobsRoot.append(article);
      }
    } catch (error) {
      status.textContent = `Could not load jobs: ${error.message}. Refresh the page or check the local server.`;
    }
  }

  filter.addEventListener('change', refreshJobs);
  await refreshJobs();
  return () => {
    cancelled = true;
    consoleCleanups.forEach((cleanup) => cleanup());
    filter.removeEventListener('change', refreshJobs);
  };
}
