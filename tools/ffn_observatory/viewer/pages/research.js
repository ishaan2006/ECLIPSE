/** @typedef {import('../gui-contract.js').PageContext} PageContext */

/** @param {HTMLElement} pageRoot @param {PageContext} context */
export async function mountPage(pageRoot, context) {
  const heading = document.createElement('h1');
  heading.textContent = 'Research tools';
  const description = document.createElement('p');
  description.textContent = 'Choose a research tool, enter its inputs, and review the job output.';
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  status.textContent = 'Loading research actions…';
  const groupContainer = document.createElement('div');
  groupContainer.className = 'research-groups';
  pageRoot.replaceChildren(heading, description, status, groupContainer);

  let actions;
  try {
    actions = await context.api.listActions();
  } catch (error) {
    status.textContent = `Research actions could not be loaded: ${String(error)}. Refresh the page after checking that the local server is running.`;
    return () => pageRoot.replaceChildren();
  }
  const researchActions = actions.filter((action) => action.category === 'research');
  if (researchActions.length === 0) {
    status.textContent = 'No research actions are registered yet. Reload after research action modules are installed.';
    return () => pageRoot.replaceChildren();
  }
  status.textContent = `${researchActions.length} research actions available.`;

  const groups = new Map();
  for (const action of researchActions) {
    const groupName = action.group || 'Research tools';
    if (!groups.has(groupName)) groups.set(groupName, []);
    groups.get(groupName).push(action);
  }
  for (const [groupName, groupActions] of groups) {
    const section = document.createElement('section');
    const groupHeading = document.createElement('h2');
    groupHeading.textContent = groupName;
    section.append(groupHeading);
    for (const action of groupActions) {
      const actionSection = document.createElement('details');
      actionSection.open = true;
      const summary = document.createElement('summary');
      summary.textContent = action.title;
      const actionDescription = document.createElement('p');
      actionDescription.textContent = action.description;
      const panel = document.createElement('div');
      panel.className = 'research-action-panel';
      actionSection.append(summary, actionDescription, panel);
      section.append(actionSection);
      if (typeof context.renderActionPanel === 'function') {
        await context.renderActionPanel(panel, action.action_id);
      }
    }
    groupContainer.append(section);
  }
  return () => pageRoot.replaceChildren();
}
