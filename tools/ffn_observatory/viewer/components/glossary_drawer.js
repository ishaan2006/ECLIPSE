// Field Guide & Glossary slide-over. The markup lives in index.html (shell, shared by every page).
// Opened from the top bar button or with "?"; closed with Escape, the close button or the backdrop.

/** @returns {void} */
export function initializeGlossaryDrawer() {
  const glossaryDrawer = document.getElementById('glossary-drawer');
  const glossaryToggleButton = document.getElementById('glossary-toggle-btn');
  const glossaryCloseButton = document.getElementById('glossary-close-btn');
  const glossaryBackdrop = document.getElementById('glossary-backdrop');
  const glossarySearchInput = /** @type {HTMLInputElement | null} */ (document.getElementById('glossary-search'));
  const glossaryEmptyMessage = document.getElementById('glossary-empty-msg');
  const glossaryPills = document.querySelectorAll('.glossary-pill');
  if (glossaryDrawer === null || glossaryToggleButton === null) {
    throw new Error('The Field Guide drawer is missing from index.html; the page shell is incomplete.');
  }

  const isGlossaryOpen = () => !glossaryDrawer.hidden;

  const openGlossary = () => {
    glossaryDrawer.hidden = false;
    if (glossaryBackdrop) glossaryBackdrop.hidden = false;
    glossaryToggleButton.setAttribute('aria-expanded', 'true');
    glossaryDrawer.focus();
  };

  const closeGlossary = () => {
    glossaryDrawer.hidden = true;
    if (glossaryBackdrop) glossaryBackdrop.hidden = true;
    glossaryToggleButton.setAttribute('aria-expanded', 'false');
    glossaryToggleButton.focus();
  };

  glossaryToggleButton.addEventListener('click', () => (isGlossaryOpen() ? closeGlossary() : openGlossary()));
  if (glossaryCloseButton) glossaryCloseButton.addEventListener('click', closeGlossary);
  if (glossaryBackdrop) glossaryBackdrop.addEventListener('click', closeGlossary);

  window.addEventListener('keydown', (event) => {
    const targetTagName = (/** @type {any} */ (event.target))?.tagName;
    const isTextEntryTarget = ['INPUT', 'SELECT', 'TEXTAREA'].includes(targetTagName);
    if (event.key === '?' && !isTextEntryTarget) {
      event.preventDefault();
      if (isGlossaryOpen()) closeGlossary();
      else openGlossary();
    } else if (event.key === 'Escape' && isGlossaryOpen()) {
      event.preventDefault();
      closeGlossary();
    }
  });

  if (glossarySearchInput) {
    glossarySearchInput.addEventListener('input', () => {
      const query = glossarySearchInput.value.trim().toLowerCase();
      let visibleCardCount = 0;
      document.querySelectorAll('.glossary-card').forEach((card) => {
        const matches = !query || (card.textContent || '').toLowerCase().includes(query);
        /** @type {HTMLElement} */ (card).style.display = matches ? 'flex' : 'none';
        if (matches) visibleCardCount += 1;
      });
      document.querySelectorAll('.glossary-section').forEach((section) => {
        const anyCardVisible = Array.from(section.querySelectorAll('.glossary-card'))
          .some((card) => /** @type {HTMLElement} */ (card).style.display !== 'none');
        /** @type {HTMLElement} */ (section).style.display = anyCardVisible ? 'flex' : 'none';
      });
      if (glossaryEmptyMessage) glossaryEmptyMessage.hidden = visibleCardCount > 0;
    });
  }

  glossaryPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      glossaryPills.forEach((otherPill) => otherPill.classList.remove('active'));
      pill.classList.add('active');
      const targetSectionId = pill.getAttribute('data-target');
      const targetSection = targetSectionId ? document.getElementById(targetSectionId) : null;
      if (targetSection) targetSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });
}
