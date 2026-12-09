// Shows a finished job's result. The renderer name comes from the action registry (table, json, markdown, image,
// download, run_link, text). Text from logs, prompts and model output is always inserted with textContent.
import { apiClient, describeRequestFailure } from '../api.js';
import { showToast } from './toast.js';
import { normalizeParsedResultToTable, renderResultTable } from './result_table.js';
import { baseNameOfPath } from './display_text.js';

const DOWNLOAD_URL_RELEASE_DELAY_MILLISECONDS = 60000;

/** @param {string} tagName @param {string} [className] @param {string} [text] @returns {any} */
function createElementWithText(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

/** @param {unknown} parsedResult @param {HTMLElement} container */
function renderJsonResult(container, parsedResult) {
  container.append(createElementWithText('pre', 'result-pre', JSON.stringify(parsedResult, null, 2) ?? 'null'));
}

/** @param {unknown} parsedResult @param {string} jobTitle @param {HTMLElement} container */
function renderTableResult(container, parsedResult, jobTitle) {
  const table = normalizeParsedResultToTable(parsedResult);
  if (table === null) {
    container.append(createElementWithText('p', 'field-help',
      'The result is not in a table shape, so the JSON is shown instead.'));
    renderJsonResult(container, parsedResult);
    return;
  }
  renderResultTable(container, { ...table, caption: `${jobTitle}: ${table.rows.length} row(s)` });
}

/** @param {{label: string, path: string, kind: string}} artifact @param {HTMLElement} container */
async function renderImageArtifact(artifact, container) {
  const figure = createElementWithText('figure', 'result-image');
  const caption = createElementWithText('figcaption', '', `${artifact.label}: ${artifact.path}`);
  figure.append(caption);
  container.append(figure);
  try {
    const imageBlob = await apiClient.readBinaryFile(artifact.path);
    const image = document.createElement('img');
    image.alt = artifact.label;
    image.src = URL.createObjectURL(imageBlob);
    figure.prepend(image);
  } catch (error) {
    figure.append(createElementWithText('p', 'field-error',
      `Could not load this image. ${describeRequestFailure(error)} Check that the file still exists under the repository.`));
  }
}

/**
 * Downloads one artifact through the API (the token header cannot be sent by a plain link).
 * @param {{label: string, path: string}} artifact
 */
async function downloadArtifactFile(artifact) {
  try {
    const fileBlob = await apiClient.readBinaryFile(artifact.path);
    const objectUrl = URL.createObjectURL(fileBlob);
    const link = document.createElement('a');
    link.href = objectUrl;
    link.download = baseNameOfPath(artifact.path);
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(objectUrl), DOWNLOAD_URL_RELEASE_DELAY_MILLISECONDS);
  } catch (error) {
    showToast(`Download failed for ${artifact.path}. ${describeRequestFailure(error)}`, 'error');
  }
}

/** @param {{label: string, path: string, kind: string}[]} artifacts @param {HTMLElement} container */
function renderArtifactList(artifacts, container) {
  if (artifacts.length === 0) return;
  const list = createElementWithText('ul', 'artifact-list');
  for (const artifact of artifacts) {
    const item = createElementWithText('li');
    item.append(createElementWithText('strong', '', artifact.label), document.createTextNode(' '));
    item.append(createElementWithText('code', '', artifact.path));
    item.append(document.createTextNode(` (${artifact.kind}) `));
    if (artifact.kind === 'run') {
      const openLink = createElementWithText('a', '', 'Open in Explore');
      openLink.href = '#/explore';
      item.append(openLink);
    } else {
      const downloadButton = createElementWithText('button', 'secondary-button', 'Download');
      downloadButton.type = 'button';
      downloadButton.addEventListener('click', () => downloadArtifactFile(artifact));
      item.append(downloadButton);
    }
    list.append(item);
  }
  container.append(list);
}

/**
 * @param {import('../gui-contract').JobRecord} job
 * @param {HTMLElement} container
 */
export function renderJobResult(container, job) {
  container.replaceChildren();
  const result = job.result;
  if (result === null || result === undefined) {
    container.append(createElementWithText('p', 'field-help',
      job.state === 'succeeded'
        ? 'The job finished without a result to show. Its log above has the full output.'
        : 'No result: the job did not finish successfully. Read the log above and the error message.'));
    return;
  }
  const bodyElement = createElementWithText('div', 'result-body');
  container.append(bodyElement);
  switch (result.renderer) {
    case 'table':
      renderTableResult(bodyElement, result.parsed, job.title);
      break;
    case 'json':
      renderJsonResult(bodyElement, result.parsed);
      break;
    case 'markdown':
      bodyElement.append(createElementWithText('pre', 'result-pre markdown-text',
        typeof result.parsed === 'string' ? result.parsed : JSON.stringify(result.parsed, null, 2)));
      break;
    case 'image':
      for (const artifact of result.artifacts.filter((item) => item.kind === 'image')) {
        renderImageArtifact(artifact, bodyElement);
      }
      break;
    case 'run_link':
    case 'download':
      break;
    default:
      bodyElement.append(createElementWithText('pre', 'result-pre',
        result.parsed === null || result.parsed === undefined ? 'No text result was parsed.' : String(result.parsed)));
  }
  renderArtifactList(result.artifacts, container);
}
