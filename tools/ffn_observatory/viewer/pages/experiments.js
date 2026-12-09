/** Experiments page: safe hypothesis checks, gate verdicts, and experiment hygiene. */

function createElement(tagName, text) {
  const element = document.createElement(tagName);
  if (text !== undefined) element.textContent = text;
  return element;
}

export async function mountPage(pageRoot, context) {
  const cleanups = [];
  pageRoot.replaceChildren();
  const heading = createElement('h1', 'Experiments');
  const intro = createElement('p', 'Check committed hypotheses, review paired gate verdicts, and inspect experiment hygiene.');
  const status = createElement('p', 'Loading experiment actions…');
  status.setAttribute('role', 'status');
  const actionsRoot = createElement('section');
  pageRoot.append(heading, intro, status, actionsRoot);

  try {
    const actionResponse = await context.api.listActions();
    const actions = Array.isArray(actionResponse) ? actionResponse : actionResponse.actions;
    const experimentActions = actions.filter((action) => action.category === 'experiments' ||
      (action.category === 'research' && ['Hypotheses', 'Gates', 'Ledgers'].includes(action.group)));
    if (experimentActions.length === 0) {
      status.textContent = 'No experiment actions are registered yet. Refresh after the research tools are installed.';
      return () => {};
    }
    status.textContent = `${experimentActions.length} experiment actions available.`;
    for (const action of experimentActions) {
      const section = createElement('section');
      section.className = 'heatmap-panel';
      const title = createElement('h2', action.title);
      const description = createElement('p', action.description);
      const panel = createElement('div');
      section.append(title, description, panel);
      actionsRoot.append(section);
      const cleanup = await context.renderActionPanel(panel, action.action_id);
      if (typeof cleanup === 'function') cleanups.push(cleanup);
    }
  } catch (error) {
    status.textContent = `Could not load experiment actions: ${error.message}. Refresh the page or check the local server.`;
  }
  return () => cleanups.forEach((cleanup) => cleanup());
}

