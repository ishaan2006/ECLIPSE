// Builds a labelled form from one ActionSchema (gui-contract.d.ts). One control per parameter kind.
// Client-side checks only convert text to numbers; the server validates everything else and its 400 errors
// are shown next to the field named in the error envelope (applyServerErrorToForm).

import { apiClient, describeRequestFailure } from '../api.js';
import { showToast } from './toast.js';

/** @typedef {import('../gui-contract').ActionSchema} ActionSchema */
/** @typedef {import('../gui-contract').ParameterSchema} ParameterSchema */

/** Parameters whose text is a path: they get folder suggestions while typing. */
const PATH_PARAMETER_KINDS = new Set(['existing_path_in_repo', 'new_output_path_in_build', 'run_directory']);
/** Pause after the last keystroke before suggestions are fetched, so typing does not send one request per letter. */
const SUGGESTION_DELAY_MILLISECONDS = 150;

/** Thrown when text typed into a field cannot become the parameter's value. Names the field and says what to type. */
export class ParameterInputError extends Error {
  /** @param {string} parameterName @param {string} message */
  constructor(parameterName, message) {
    super(message);
    this.name = 'ParameterInputError';
    this.parameterName = parameterName;
  }
}

/** Field controls per form, so error messages and values can be found without ids in the markup. */
const formFieldRegistry = new WeakMap();
let fieldSequence = 0;

/**
 * @param {ParameterSchema} parameter
 * @param {string} text
 * @returns {unknown}
 */
function convertSingleTextToParameterValue(parameter, text) {
  const trimmedText = text.trim();
  if (parameter.kind === 'integer') {
    if (!/^[-+]?\d+$/.test(trimmedText)) {
      throw new ParameterInputError(parameter.name, `"${trimmedText}" is not a whole number. Type digits only, for example 12.`);
    }
    return Number(trimmedText);
  }
  if (parameter.kind === 'number') {
    const numericValue = Number(trimmedText);
    if (!Number.isFinite(numericValue)) {
      throw new ParameterInputError(parameter.name, `"${trimmedText}" is not a number. Type a decimal number, for example 0.5.`);
    }
    return numericValue;
  }
  return trimmedText;
}

/**
 * Reads one control. Returns undefined when the field is empty, so the server applies the registry default.
 * @param {ParameterSchema} parameter
 * @param {any} control
 * @returns {unknown}
 */
function readParameterValueFromControl(parameter, control) {
  if (parameter.kind === 'boolean') return Boolean(control.checked);
  const text = String(control.value ?? '');
  if (parameter.repeatable) {
    const lines = text.split('\n').map((line) => line.trim()).filter((line) => line.length > 0);
    if (lines.length === 0) return undefined;
    return lines.map((line) => convertSingleTextToParameterValue(parameter, line));
  }
  if (text.trim() === '') return undefined;
  return convertSingleTextToParameterValue(parameter, text);
}

/**
 * @param {ParameterSchema} parameter
 * @param {unknown} initialValue
 * @returns {string | boolean}
 */
function textForInitialValue(parameter, initialValue) {
  if (parameter.kind === 'boolean') return Boolean(initialValue);
  if (initialValue === null || initialValue === undefined) return '';
  if (Array.isArray(initialValue)) return initialValue.join('\n');
  return String(initialValue);
}

/**
 * @param {ParameterSchema} parameter
 * @param {unknown} initialValue
 * @param {string} controlId
 */
function buildControlForParameter(parameter, initialValue, controlId) {
  const initialText = textForInitialValue(parameter, initialValue);
  if (parameter.kind === 'boolean') {
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = initialText === true;
    return checkbox;
  }
  if (parameter.kind === 'enum') {
    const select = document.createElement('select');
    if (!parameter.required) {
      select.append(new Option('(default)', ''));
    }
    for (const choice of parameter.choices) {
      select.append(new Option(choice, choice));
    }
    select.value = String(initialText);
    return select;
  }
  if (parameter.repeatable || parameter.kind === 'multiline_text') {
    const textarea = document.createElement('textarea');
    textarea.rows = parameter.kind === 'multiline_text' ? 6 : 3;
    textarea.value = String(initialText);
    if (parameter.repeatable) textarea.placeholder = 'One value per line';
    textarea.spellcheck = parameter.kind === 'multiline_text';
    return textarea;
  }
  // Text inputs for every scalar: numbers are checked by convertSingleTextToParameterValue, with a message that says what to type.
  const input = document.createElement('input');
  input.type = 'text';
  input.inputMode = parameter.kind === 'integer' ? 'numeric' : parameter.kind === 'number' ? 'decimal' : 'text';
  input.value = String(initialText);
  input.autocomplete = 'off';
  input.spellcheck = false;
  input.id = controlId;
  return input;
}

/**
 * @param {ParameterSchema} parameter
 * @param {unknown} initialValue
 */
function buildFieldForParameter(parameter, initialValue) {
  fieldSequence += 1;
  const controlId = `form-field-${fieldSequence}`;
  const helpId = `${controlId}-help`;
  const errorId = `${controlId}-error`;

  const wrapper = document.createElement('div');
  wrapper.className = parameter.kind === 'boolean' ? 'form-field form-field-checkbox' : 'form-field';
  wrapper.dataset.parameterName = parameter.name;

  const control = buildControlForParameter(parameter, initialValue, controlId);
  control.id = controlId;
  control.name = parameter.name;
  const describedByIds = [];
  if (parameter.help_text) {
    const helpElement = document.createElement('p');
    helpElement.className = 'field-help';
    helpElement.id = helpId;
    helpElement.textContent = parameter.help_text;
    describedByIds.push(helpId);
    wrapper.append(helpElement);
  }
  const errorElement = document.createElement('p');
  errorElement.className = 'field-error';
  errorElement.id = errorId;
  errorElement.hidden = true;
  describedByIds.push(errorId);
  if (parameter.required) control.setAttribute('aria-required', 'true');
  control.setAttribute('aria-describedby', describedByIds.join(' '));

  const labelElement = document.createElement('label');
  labelElement.htmlFor = controlId;
  labelElement.textContent = parameter.required ? `${parameter.label} (required)` : parameter.label;

  // Path and bank fields get a suggestion list drawn by this viewer (ARIA combobox pattern), not the browser's datalist.
  const offersSuggestions = PATH_PARAMETER_KINDS.has(parameter.kind) || parameter.kind === 'bank_identifier';
  const suggestionList = document.createElement('ul');
  suggestionList.id = `${controlId}-suggestions`;
  suggestionList.className = 'suggestion-list';
  suggestionList.setAttribute('role', 'listbox');
  suggestionList.hidden = true;
  if (offersSuggestions) {
    control.setAttribute('role', 'combobox');
    control.setAttribute('aria-autocomplete', 'list');
    control.setAttribute('aria-controls', suggestionList.id);
    control.setAttribute('aria-expanded', 'false');
  }

  if (parameter.kind === 'boolean') {
    wrapper.append(control, labelElement);
  } else {
    wrapper.append(labelElement);
    if (offersSuggestions) {
      const anchor = document.createElement('div');
      anchor.className = 'suggestion-anchor';
      anchor.append(control, suggestionList);
      wrapper.append(anchor);
    } else {
      wrapper.append(control);
    }
  }
  wrapper.append(errorElement);
  return { wrapper, control, errorElement, parameter, suggestionList };
}

/**
 * Splits typed path text into the folder to list and the partial name being typed.
 * "build/ex" gives {folder: "build", prefix: "ex"}; "bu" gives {folder: "", prefix: "bu"}.
 * @param {string} typedText
 * @returns {{folder: string, prefix: string}}
 */
export function splitTypedPathIntoFolderAndPrefix(typedText) {
  const trimmedText = typedText.trim();
  const lastSlashIndex = trimmedText.lastIndexOf('/');
  if (lastSlashIndex < 0) return { folder: '', prefix: trimmedText };
  return { folder: trimmedText.slice(0, lastSlashIndex), prefix: trimmedText.slice(lastSlashIndex + 1) };
}

/**
 * Folder entries that continue the typed text. Folders end with "/" so typing can go on inside them.
 * New outputs and run directories offer folders only: an output must not exist yet, and a run is a folder.
 * A folder that does not exist yet offers nothing; the field then stays plain text.
 * @param {string} parameterKind
 * @param {string} typedText
 * @returns {Promise<string[]>}
 */
export async function pathSuggestionsForTypedText(parameterKind, typedText) {
  const { folder, prefix } = splitTypedPathIntoFolderAndPrefix(typedText);
  let listing;
  try {
    listing = await apiClient.listDirectory(folder);
  } catch (listingError) {
    // Expected while the text is still being typed (the folder may not exist yet), so no suggestions is the right answer.
    return [];
  }
  const foldersOnly = parameterKind !== 'existing_path_in_repo';
  const lowerCasePrefix = prefix.toLowerCase();
  return listing.entries
    .filter((entry) => !foldersOnly || entry.kind === 'directory')
    .filter((entry) => entry.name.toLowerCase().startsWith(lowerCasePrefix))
    .map((entry) => {
      const pathText = folder ? `${folder}/${entry.name}` : entry.name;
      return entry.kind === 'directory' ? `${pathText}/` : pathText;
    });
}

/**
 * Bank identifiers of the saved run whose folder is typed in the run field. Empty when no saved run matches,
 * so the bank field stays free text.
 * @param {string} typedRunPath
 * @returns {Promise<string[]>}
 */
export async function bankSuggestionsForRunPath(typedRunPath) {
  const normalizedRunPath = typedRunPath.trim().replace(/^\.\//, '').replace(/\/+$/, '');
  if (normalizedRunPath === '') return [];
  let runs;
  try {
    runs = await apiClient.listRuns();
  } catch (listingError) {
    return [];
  }
  const matchingRun = runs.find((run) => {
    const runDirectory = run.run_directory ?? '';
    return runDirectory === normalizedRunPath || runDirectory.endsWith(`/${normalizedRunPath}`);
  });
  if (!matchingRun) return [];
  const runDetails = await apiClient.fetchJson(`/api/runs/${encodeURIComponent(matchingRun.run_id)}`);
  return (runDetails.banks ?? []).map((bank) => bank.bank_identifier);
}

/**
 * Returns a refresher to call on every keystroke. It waits for a pause, then loads suggestions and applies only the
 * newest answer, so a slow response for old text never overwrites the suggestions for the text now typed.
 * @param {() => string} readTypedText
 * @param {(typedText: string) => Promise<string[]>} loadSuggestionTexts
 * @param {(suggestionTexts: string[]) => void} applySuggestionTexts
 * @returns {() => void}
 */
function refreshSuggestionsAfterPause(readTypedText, loadSuggestionTexts, applySuggestionTexts) {
  let delayTimer = null;
  let latestRequestNumber = 0;
  return () => {
    clearTimeout(delayTimer);
    delayTimer = setTimeout(async () => {
      latestRequestNumber += 1;
      const requestNumber = latestRequestNumber;
      const suggestionTexts = await loadSuggestionTexts(readTypedText());
      if (requestNumber === latestRequestNumber) applySuggestionTexts(suggestionTexts);
    }, SUGGESTION_DELAY_MILLISECONDS);
  };
}

/**
 * The viewer's own dropdown for one field. Mouse: click an entry. Keyboard: Up/Down move, Enter takes the highlighted
 * entry (and does not submit the form), Escape closes. Choosing an entry fires an input event so folder suggestions
 * refresh for the folder just chosen.
 * @param {{control: any, suggestionList: HTMLElement}} field
 * @returns {{render: (suggestionTexts: string[]) => void}}
 */
function createSuggestionDropdown(field) {
  const { control, suggestionList } = field;
  let shownTexts = [];
  let highlightedIndex = -1;

  const close = () => {
    suggestionList.hidden = true;
    highlightedIndex = -1;
    control.setAttribute('aria-expanded', 'false');
    control.removeAttribute('aria-activedescendant');
  };
  const highlight = (nextIndex) => {
    highlightedIndex = nextIndex;
    [...suggestionList.children].forEach((item, index) => {
      const isHighlighted = index === highlightedIndex;
      item.setAttribute('aria-selected', String(isHighlighted));
      item.classList.toggle('is-highlighted', isHighlighted);
    });
    if (highlightedIndex < 0) {
      control.removeAttribute('aria-activedescendant');
      return;
    }
    const highlightedItem = suggestionList.children[highlightedIndex];
    control.setAttribute('aria-activedescendant', highlightedItem.id);
    highlightedItem.scrollIntoView({ block: 'nearest' });
  };
  const choose = (suggestionText) => {
    control.value = suggestionText;
    close();
    control.dispatchEvent(new Event('input', { bubbles: true }));
  };

  control.addEventListener('keydown', (event) => {
    if (suggestionList.hidden || shownTexts.length === 0) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const count = shownTexts.length;
      if (highlightedIndex < 0) highlight(event.key === 'ArrowDown' ? 0 : count - 1);
      else highlight((highlightedIndex + (event.key === 'ArrowDown' ? 1 : count - 1)) % count);
    } else if (event.key === 'Enter' && highlightedIndex >= 0) {
      event.preventDefault();
      choose(shownTexts[highlightedIndex]);
    } else if (event.key === 'Escape') {
      close();
    }
  });
  control.addEventListener('blur', close);
  // Focusing the field reveals suggestions already loaded (a bank list is loaded while the run field is typed in).
  control.addEventListener('focus', () => {
    if (shownTexts.length === 0) return;
    suggestionList.hidden = false;
    control.setAttribute('aria-expanded', 'true');
  });

  return {
    /** @param {string[]} suggestionTexts */
    render(suggestionTexts) {
      shownTexts = suggestionTexts;
      suggestionList.replaceChildren(...suggestionTexts.map((suggestionText, index) => {
        const item = document.createElement('li');
        item.id = `${suggestionList.id}-option-${index}`;
        item.setAttribute('role', 'option');
        item.setAttribute('aria-selected', 'false');
        item.textContent = suggestionText;
        // mousedown (not click) keeps focus in the input; a click would blur it first and close the list.
        item.addEventListener('mousedown', (event) => {
          event.preventDefault();
          choose(suggestionText);
        });
        return item;
      }));
      highlightedIndex = -1;
      // A late answer for a field that is not focused stays closed until the field is focused.
      const shouldOpen = suggestionTexts.length > 0 && document.activeElement === control;
      suggestionList.hidden = !shouldOpen;
      control.setAttribute('aria-expanded', String(shouldOpen));
    },
  };
}

/**
 * Suggestions for a path field, refreshed when the field gets focus or is typed in.
 * @param {{control: any, suggestionList: HTMLElement, parameter: ParameterSchema}} field
 */
function wirePathSuggestions(field) {
  const dropdown = createSuggestionDropdown(field);
  const refresh = refreshSuggestionsAfterPause(
    () => field.control.value,
    (typedText) => pathSuggestionsForTypedText(field.parameter.kind, typedText),
    (suggestionTexts) => dropdown.render(suggestionTexts),
  );
  field.control.addEventListener('input', refresh);
  field.control.addEventListener('focus', refresh);
}

/**
 * Bank suggestions follow the run field: the banks of the saved run whose folder is typed there.
 * @param {{control: any}} runField
 * @param {{control: any, suggestionList: HTMLElement}} bankField
 */
function wireBankSuggestions(runField, bankField) {
  const dropdown = createSuggestionDropdown(bankField);
  const refresh = refreshSuggestionsAfterPause(
    () => runField.control.value,
    (typedRunPath) => bankSuggestionsForRunPath(typedRunPath).catch(() => []),
    (suggestionTexts) => dropdown.render(suggestionTexts),
  );
  runField.control.addEventListener('input', refresh);
  runField.control.addEventListener('change', refresh);
  refresh();
}

/** @param {string} folderName @returns {string | null} what is wrong with the name, or null when it is usable */
function describeFolderNameProblem(folderName) {
  if (folderName === '') return 'Type a folder name, such as run_2026_11_13.';
  if (/[\\/]/.test(folderName)) return 'A folder name cannot contain / or \\. Type one name; the parent is taken from the path above.';
  if (folderName.startsWith('.')) return 'A folder name cannot start with a dot, because the folder browser hides those folders.';
  return null;
}

/**
 * "New folder" for an output field. Outputs go inside build/, so the new folder is made there, and the field is
 * set to the new folder so the output name can be typed inside it.
 * @param {{wrapper: HTMLElement, control: any, errorElement: HTMLElement}} field
 */
function attachNewFolderPanel(field) {
  const panelId = `${field.control.id}-new-folder`;
  const openButton = document.createElement('button');
  openButton.type = 'button';
  openButton.className = 'secondary-button';
  openButton.textContent = 'New folder…';
  openButton.setAttribute('aria-controls', panelId);
  openButton.setAttribute('aria-expanded', 'false');

  const panel = document.createElement('div');
  panel.id = panelId;
  panel.className = 'new-folder-panel';
  panel.hidden = true;
  const nameLabel = document.createElement('label');
  nameLabel.htmlFor = `${panelId}-name`;
  nameLabel.textContent = 'New folder name';
  const nameInput = document.createElement('input');
  nameInput.type = 'text';
  nameInput.id = `${panelId}-name`;
  nameInput.autocomplete = 'off';
  nameInput.spellcheck = false;
  const createButton = document.createElement('button');
  createButton.type = 'button';
  createButton.className = 'primary-button';
  createButton.textContent = 'Create folder';
  panel.append(nameLabel, nameInput, createButton);

  /** @param {string} messageText */
  const showError = (messageText) => {
    field.errorElement.textContent = messageText;
    field.errorElement.hidden = false;
    field.control.setAttribute('aria-invalid', 'true');
  };

  const createFolder = async () => {
    const folderName = nameInput.value.trim();
    const folderNameProblem = describeFolderNameProblem(folderName);
    if (folderNameProblem !== null) {
      showError(folderNameProblem);
      nameInput.focus();
      return;
    }
    const { folder } = splitTypedPathIntoFolderAndPrefix(field.control.value);
    const parentFolder = folder === '' ? 'build' : folder;
    createButton.disabled = true;
    try {
      const created = await apiClient.createDirectory(`${parentFolder}/${folderName}`);
      field.control.value = `${created.path}/`;
      field.errorElement.textContent = '';
      field.errorElement.hidden = true;
      field.control.removeAttribute('aria-invalid');
      nameInput.value = '';
      panel.hidden = true;
      openButton.setAttribute('aria-expanded', 'false');
      showToast(`Created folder ${created.path}. Type the output name after the slash.`, 'success');
      field.control.focus();
    } catch (error) {
      showError(describeRequestFailure(error));
    } finally {
      createButton.disabled = false;
    }
  };

  openButton.addEventListener('click', () => {
    panel.hidden = !panel.hidden;
    openButton.setAttribute('aria-expanded', String(!panel.hidden));
    if (!panel.hidden) nameInput.focus();
  });
  createButton.addEventListener('click', createFolder);
  nameInput.addEventListener('keydown', (event) => {
    // Enter creates the folder here; without this it would submit the whole action form.
    if (event.key !== 'Enter') return;
    event.preventDefault();
    createFolder();
  });
  field.errorElement.before(openButton, panel);
}

/**
 * Adds folder suggestions, the New folder control, and bank suggestions to the fields of one form.
 * @param {Map<string, {wrapper: HTMLElement, control: any, errorElement: HTMLElement, parameter: ParameterSchema, suggestionList: HTMLElement}>} fieldsByParameterName
 */
function wireSuggestionsAndNewFolders(fieldsByParameterName) {
  const fields = [...fieldsByParameterName.values()];
  for (const field of fields) {
    if (PATH_PARAMETER_KINDS.has(field.parameter.kind)) wirePathSuggestions(field);
    if (field.parameter.kind === 'new_output_path_in_build') attachNewFolderPanel(field);
  }
  const runField = fields.find((field) => field.parameter.kind === 'run_directory');
  const bankField = fields.find((field) => field.parameter.kind === 'bank_identifier');
  if (runField && bankField) wireBankSuggestions(runField, bankField);
}

/**
 * @param {ActionSchema} action
 * @param {{onSubmit: (values: Record<string, unknown>) => void, initialValues?: Record<string, unknown>, submitLabel?: string}} options
 * @returns {HTMLFormElement}
 */
export function buildFormFromSchema(action, options) {
  const form = document.createElement('form');
  form.className = 'action-form';
  form.noValidate = true;
  form.setAttribute('aria-label', `${action.title} parameters`);

  const formLevelErrorElement = document.createElement('div');
  formLevelErrorElement.className = 'form-level-error';
  formLevelErrorElement.setAttribute('role', 'alert');
  formLevelErrorElement.hidden = true;
  form.append(formLevelErrorElement);

  /** @type {Map<string, {wrapper: HTMLElement, control: any, errorElement: HTMLElement, parameter: ParameterSchema, suggestionList: HTMLElement}>} */
  const fieldsByParameterName = new Map();
  const primaryContainer = document.createElement('div');
  primaryContainer.className = 'form-fields';
  const advancedContainer = document.createElement('div');
  advancedContainer.className = 'form-fields';

  for (const parameter of action.parameters) {
    const initialValue = options.initialValues && options.initialValues[parameter.name] !== undefined
      ? options.initialValues[parameter.name]
      : parameter.default;
    const field = buildFieldForParameter(parameter, initialValue);
    fieldsByParameterName.set(parameter.name, field);
    (parameter.advanced ? advancedContainer : primaryContainer).append(field.wrapper);
  }
  wireSuggestionsAndNewFolders(fieldsByParameterName);
  form.append(primaryContainer);

  const advancedParameterCount = action.parameters.filter((parameter) => parameter.advanced).length;
  if (advancedParameterCount > 0) {
    const advancedDetails = document.createElement('details');
    advancedDetails.className = 'advanced-fields';
    const advancedSummary = document.createElement('summary');
    advancedSummary.textContent = `Advanced options (${advancedParameterCount})`;
    advancedDetails.append(advancedSummary, advancedContainer);
    form.append(advancedDetails);
  }

  const submitButton = document.createElement('button');
  submitButton.type = 'submit';
  submitButton.className = 'primary-button';
  submitButton.textContent = options.submitLabel ?? 'Run';
  form.append(submitButton);

  formFieldRegistry.set(form, { fieldsByParameterName, formLevelErrorElement });

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    clearFormErrors(form);
    /** @type {Record<string, unknown>} */
    const values = {};
    try {
      for (const parameter of action.parameters) {
        const field = fieldsByParameterName.get(parameter.name);
        const value = readParameterValueFromControl(parameter, field.control);
        if (value !== undefined) values[parameter.name] = value;
      }
    } catch (error) {
      if (!(error instanceof ParameterInputError)) throw error;
      applyParameterErrorToForm(form, error.parameterName, error.message);
      return;
    }
    options.onSubmit(values);
  });

  return form;
}

/**
 * Shows a message under the named field and focuses it. A null or unknown name shows the message at the top of the form.
 * @param {HTMLFormElement} form
 * @param {string | null} parameterName
 * @param {string} messageText
 */
export function applyParameterErrorToForm(form, parameterName, messageText) {
  const registry = formFieldRegistry.get(form);
  if (!registry) throw new Error('applyParameterErrorToForm was called with a form that buildFormFromSchema did not create.');
  const field = parameterName === null ? undefined : registry.fieldsByParameterName.get(parameterName);
  if (field === undefined) {
    registry.formLevelErrorElement.textContent = messageText;
    registry.formLevelErrorElement.hidden = false;
    return;
  }
  field.errorElement.textContent = messageText;
  field.errorElement.hidden = false;
  field.control.setAttribute('aria-invalid', 'true');
  const enclosingAdvancedDetails = field.wrapper.closest('details');
  if (enclosingAdvancedDetails) enclosingAdvancedDetails.open = true;
  field.control.focus();
}

/**
 * Shows an ApiClient error on the form: the named field when the envelope names one, otherwise the form top.
 * @param {HTMLFormElement} form
 * @param {{message: string, parameter: string | null}} error
 */
export function applyServerErrorToForm(form, error) {
  applyParameterErrorToForm(form, error.parameter, error.message);
}

/** @param {HTMLFormElement} form */
export function clearFormErrors(form) {
  const registry = formFieldRegistry.get(form);
  if (!registry) return;
  registry.formLevelErrorElement.hidden = true;
  registry.formLevelErrorElement.textContent = '';
  for (const field of registry.fieldsByParameterName.values()) {
    field.errorElement.hidden = true;
    field.errorElement.textContent = '';
    field.control.removeAttribute('aria-invalid');
  }
}
