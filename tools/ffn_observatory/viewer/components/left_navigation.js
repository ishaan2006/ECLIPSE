// Left navigation built from ROUTE_DEFINITIONS. Arrow keys, Home and End move focus between links (roving focus).
import { ROUTE_DEFINITIONS } from '../router.js';

/**
 * @param {HTMLElement} navigationRoot
 * @returns {{highlightRoute: (routeName: string) => void}}
 */
export function renderLeftNavigation(navigationRoot) {
  navigationRoot.replaceChildren();
  const list = document.createElement('ul');
  list.className = 'left-nav-list';
  for (const definition of ROUTE_DEFINITIONS) {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = `#/${definition.routeName}`;
    link.dataset.routeName = definition.routeName;
    link.textContent = definition.title;
    item.append(link);
    list.append(item);
  }
  navigationRoot.append(list);

  /** @returns {HTMLAnchorElement[]} */
  const linkElements = () => Array.from(navigationRoot.querySelectorAll('a[data-route-name]'));
  navigationRoot.addEventListener('keydown', (event) => {
    const links = linkElements();
    const currentIndex = links.indexOf(/** @type {HTMLAnchorElement} */ (document.activeElement));
    if (currentIndex === -1) return;
    let nextIndex = null;
    if (event.key === 'ArrowDown' || event.key === 'ArrowRight') nextIndex = (currentIndex + 1) % links.length;
    else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + links.length) % links.length;
    else if (event.key === 'Home') nextIndex = 0;
    else if (event.key === 'End') nextIndex = links.length - 1;
    if (nextIndex === null) return;
    event.preventDefault();
    links[nextIndex].focus();
  });

  return {
    /** @param {string} routeName */
    highlightRoute(routeName) {
      for (const link of linkElements()) {
        if (link.dataset.routeName === routeName) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
      }
    },
  };
}
