// Short status messages in the #toast-region live region (index.html). Kind is also written as text, not only colour.

const TOAST_KIND_PREFIXES = { info: 'Note:', success: 'Done:', error: 'Error:' };
const TOAST_LIFETIME_MILLISECONDS = { info: 5000, success: 5000, error: 15000 };

/**
 * @param {string} message
 * @param {'info' | 'success' | 'error'} [kind]
 */
export function showToast(message, kind = 'info') {
  const region = document.getElementById('toast-region');
  if (region === null) {
    throw new Error('The toast region is missing from index.html; the page shell is incomplete.');
  }
  const toastItem = document.createElement('div');
  toastItem.className = `toast toast-${kind}`;
  toastItem.dataset.toast = kind;
  const prefixElement = document.createElement('strong');
  prefixElement.textContent = TOAST_KIND_PREFIXES[kind] ?? 'Note:';
  const messageElement = document.createElement('span');
  messageElement.textContent = ` ${message}`;
  const dismissButton = document.createElement('button');
  dismissButton.type = 'button';
  dismissButton.className = 'toast-dismiss';
  dismissButton.textContent = 'Dismiss';
  dismissButton.addEventListener('click', () => toastItem.remove());
  toastItem.append(prefixElement, messageElement, dismissButton);
  region.append(toastItem);
  setTimeout(() => toastItem.remove(), TOAST_LIFETIME_MILLISECONDS[kind] ?? TOAST_LIFETIME_MILLISECONDS.info);
}
