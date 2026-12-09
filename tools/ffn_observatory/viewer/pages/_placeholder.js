// Shown for a route whose page has not landed yet. It names the owning lane and gives a way forward.
// Removed from the shell once every route has a real page (router.js modulePath set for each one).

/**
 * @param {HTMLElement} pageRoot
 * @param {{title: string, laneLabel: string}} placeholderOptions
 * @returns {() => void} unmount
 */
export function mountPlaceholderPage(pageRoot, placeholderOptions) {
  const section = document.createElement('section');
  section.className = 'placeholder-page';
  section.setAttribute('aria-labelledby', 'placeholder-page-title');

  const heading = document.createElement('h1');
  heading.id = 'placeholder-page-title';
  heading.tabIndex = -1;
  heading.textContent = placeholderOptions.title;

  const explanation = document.createElement('p');
  explanation.className = 'empty-state';
  explanation.setAttribute('role', 'status');
  explanation.textContent = `This page is built by lane ${placeholderOptions.laneLabel} of the FFN GUI swarm and has not `
    + 'landed yet. Its actions and results appear here once it does. Explore already works: open it from the left navigation.';

  const exploreLink = document.createElement('a');
  exploreLink.href = '#/explore';
  exploreLink.textContent = 'Open Explore';

  section.append(heading, explanation, exploreLink);
  pageRoot.replaceChildren(section);
  return () => section.remove();
}
