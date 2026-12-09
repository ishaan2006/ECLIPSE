// Generic panel for one registry action: description, guards, a schema-driven form, and the live job console.
// Used by every lane's pages for actions that need no bespoke UI. Confirmation is asked before submitting when the
// action is destructive or long-compute, and again if the server still answers 409 needs_confirmation.
import { apiClient, describeRequestFailure } from '../api.js';
import { applyServerErrorToForm, buildFormFromSchema, clearFormErrors } from './form_from_schema.js';
import { renderJobConsoleForJob } from './job_console.js';
import { confirmAction } from './confirm_dialog.js';
import { showToast } from './toast.js';

/** @type {Record<string, string>} */
const SIDE_EFFECT_TEXT = {
  read_only: 'Reads only: changes nothing.',
  writes_build_dir: 'Writes new output under build/.',
  writes_repo_state: 'Changes repository state. Read the description before running.',
  long_compute: 'Long compute: asks for confirmation first.',
  destructive: 'Destructive: asks for confirmation first.',
};

/** @param {string} tagName @param {string} [className] @param {string} [text] @returns {any} */
function createElementWithText(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

/**
 * @param {HTMLElement} container
 * @param {string} actionId
 * @param {{initialValues?: Record<string, unknown>, submitLabel?: string}} [options]
 * @returns {Promise<() => void>} unmount: stops the job console's live updates
 */
export async function renderActionPanel(container, actionId, options = {}) {
  container.replaceChildren();
  const statusLine = createElementWithText('p', 'field-help', 'Loading action…');
  statusLine.setAttribute('role', 'status');
  container.append(statusLine);

  /** @type {any} */
  let actionSchema = null;
  try {
    const actions = await apiClient.listActions();
    actionSchema = actions.find((candidate) => candidate.action_id === actionId) ?? null;
  } catch (error) {
    statusLine.className = 'field-error';
    statusLine.textContent = `Could not load the action list. ${describeRequestFailure(error)}`;
    return () => {};
  }
  if (actionSchema === null) {
    statusLine.className = 'field-error';
    statusLine.textContent = `Unknown action "${actionId}": the action registry has no entry with this id. Pick another action.`;
    return () => {};
  }
  statusLine.remove();

  const header = createElementWithText('header', 'action-header');
  header.append(createElementWithText('h3', '', actionSchema.title));
  header.append(createElementWithText('p', 'action-description', actionSchema.description));
  const metaList = createElementWithText('ul', 'action-meta');
  metaList.append(createElementWithText('li', '', SIDE_EFFECT_TEXT[actionSchema.side_effect_class] ?? actionSchema.side_effect_class));
  metaList.append(createElementWithText('li', '', `Typical runtime: ${actionSchema.runtime_class.replaceAll('_', ' ')}`));
  if (actionSchema.guard_ids.length > 0) {
    metaList.append(createElementWithText('li', '', `Guards enforced by the CLI: ${actionSchema.guard_ids.join(', ')}`));
  }
  header.append(metaList);

  const consoleSlot = createElementWithText('div', 'action-console-slot');
  let unsubscribeFromJobConsole = () => {};
  let isUnmounted = false;

  /** @param {Record<string, unknown>} values @param {boolean} hasConfirmed */
  async function submitAction(values, hasConfirmed) {
    if (actionSchema.requires_confirmation && !hasConfirmed) {
      const userConfirmed = await confirmAction({
        title: `Run ${actionSchema.title}?`,
        bodyText: actionSchema.confirmation_text ?? 'This action writes or deletes files. Confirm to continue.',
        confirmLabel: 'Run',
      });
      if (!userConfirmed) return;
      await submitAction(values, true);
      return;
    }
    const submitButton = /** @type {HTMLButtonElement} */ (form.querySelector('button[type="submit"]'));
    submitButton.disabled = true;
    submitButton.textContent = 'Starting…';
    try {
      const job = await apiClient.submitJob(actionSchema.action_id, values, hasConfirmed);
      if (isUnmounted) return;
      clearFormErrors(form);
      unsubscribeFromJobConsole();
      unsubscribeFromJobConsole = renderJobConsoleForJob(consoleSlot, job.job_id);
      showToast(`Started ${actionSchema.title} as job ${job.job_id}.`, 'success');
    } catch (error) {
      if (isUnmounted) return;
      if (error.status === 409 && error.code === 'needs_confirmation' && !hasConfirmed) {
        const serverConfirmationText = error.body?.confirmation_text || actionSchema.confirmation_text || error.message;
        const serverConfirmed = await confirmAction({ title: `Run ${actionSchema.title}?`, bodyText: serverConfirmationText, confirmLabel: 'Run' });
        if (serverConfirmed) await submitAction(values, true);
        return;
      }
      applyServerErrorToForm(form, { message: describeRequestFailure(error), parameter: error.parameter ?? null });
    } finally {
      if (!isUnmounted) {
        submitButton.disabled = false;
        submitButton.textContent = options.submitLabel ?? 'Run';
      }
    }
  }

  const form = buildFormFromSchema(actionSchema, {
    initialValues: options.initialValues,
    submitLabel: options.submitLabel ?? 'Run',
    onSubmit: (values) => submitAction(values, false),
  });
  const panelRoot = createElementWithText('section', 'action-panel');
  panelRoot.dataset.actionId = actionSchema.action_id;
  panelRoot.append(header, form, consoleSlot);
  container.append(panelRoot);

  return () => {
    isUnmounted = true;
    unsubscribeFromJobConsole();
  };
}
