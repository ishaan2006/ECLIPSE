// Modal confirmation for destructive and long-compute actions. Uses a native <dialog> opened with showModal(),
// which makes the rest of the page inert and keeps Tab focus inside the dialog until it closes.

let dialogSequence = 0;

/**
 * @param {{title: string, bodyText: string, confirmLabel: string}} options
 * @returns {Promise<boolean>} true only when the user pressed the confirm button
 */
export function confirmAction({ title, bodyText, confirmLabel }) {
  dialogSequence += 1;
  const titleId = `confirm-dialog-title-${dialogSequence}`;
  const bodyId = `confirm-dialog-body-${dialogSequence}`;
  const focusBeforeDialog = /** @type {HTMLElement | null} */ (document.activeElement);

  return new Promise((resolve) => {
    const dialog = document.createElement('dialog');
    dialog.className = 'confirm-dialog';
    dialog.dataset.confirmDialog = '';
    dialog.setAttribute('aria-labelledby', titleId);
    dialog.setAttribute('aria-describedby', bodyId);

    const titleElement = document.createElement('h2');
    titleElement.id = titleId;
    titleElement.textContent = title;
    const bodyElement = document.createElement('p');
    bodyElement.id = bodyId;
    bodyElement.textContent = bodyText;

    const buttonRow = document.createElement('div');
    buttonRow.className = 'confirm-dialog-buttons';
    const cancelButton = document.createElement('button');
    cancelButton.type = 'button';
    cancelButton.textContent = 'Cancel';
    cancelButton.dataset.confirmCancel = '';
    const confirmButton = document.createElement('button');
    confirmButton.type = 'button';
    confirmButton.className = 'danger-button';
    confirmButton.textContent = confirmLabel;
    confirmButton.dataset.confirmAccept = '';
    buttonRow.append(cancelButton, confirmButton);
    dialog.append(titleElement, bodyElement, buttonRow);

    let hasSettled = false;
    /** @param {boolean} confirmed */
    const settle = (confirmed) => {
      if (hasSettled) return;
      hasSettled = true;
      if (dialog.open) dialog.close();
      dialog.remove();
      if (focusBeforeDialog && focusBeforeDialog.isConnected) focusBeforeDialog.focus();
      resolve(confirmed);
    };

    cancelButton.addEventListener('click', () => settle(false));
    confirmButton.addEventListener('click', () => settle(true));
    dialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      settle(false);
    });
    dialog.addEventListener('close', () => settle(false));

    document.body.append(dialog);
    dialog.showModal();
    cancelButton.focus();
  });
}
