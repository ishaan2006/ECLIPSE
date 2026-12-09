// Shell entry point (index.html loads this module). Wires the top bar, left navigation, Field Guide drawer and the
// hash router. Each page is a module under pages/ that exports mountPage(pageRoot, context) -> unmount.
import { apiClient, describeRequestFailure } from './api.js';
import { navigateTo, startRouter } from './router.js';
import { renderLeftNavigation } from './components/left_navigation.js';
import { initializeTopBar } from './components/top_bar.js';
import { initializeGlossaryDrawer } from './components/glossary_drawer.js';
import { showToast } from './components/toast.js';
import { confirmAction } from './components/confirm_dialog.js';
import { renderJobConsoleForJob } from './components/job_console.js';
import { buildFormFromSchema } from './components/form_from_schema.js';
import { renderActionPanel } from './components/action_panel.js';
import { activeRunState } from './components/active_run_state.js';
import { mountPlaceholderPage } from './pages/_placeholder.js';
// Loads the Explore module now: it keeps a pristine copy of the Explore markup, taken before any route can clear #page-root.
import './pages/explore.js';

const pageRoot = /** @type {HTMLElement} */ (document.getElementById('page-root'));
const navigation = renderLeftNavigation(/** @type {HTMLElement} */ (document.getElementById('left-nav')));

/** The services every page receives (gui-contract.d.ts PageContext). routeParameters is added per route. */
const sharedPageContext = {
  api: apiClient,
  router: { navigate: navigateTo },
  toast: showToast,
  confirmAction,
  renderJobConsole: renderJobConsoleForJob,
  buildFormFromSchema,
  renderActionPanel,
  activeRunState,
};

let unmountCurrentPage = () => {};
let routeRenderSequence = 0;

/** @param {string} hashText */
function renderRouteNotFound(hashText) {
  const section = document.createElement('section');
  section.className = 'placeholder-page';
  const heading = document.createElement('h1');
  heading.tabIndex = -1;
  heading.textContent = 'Page not found';
  const explanation = document.createElement('p');
  explanation.className = 'empty-state';
  explanation.textContent = `No page matches "${hashText || '(empty)'}". Pick a page from the left navigation.`;
  section.append(heading, explanation);
  pageRoot.replaceChildren(section);
}

/**
 * @param {{title: string, modulePath: string | null}} definition
 * @param {unknown} error
 */
function renderPageLoadFailure(definition, error) {
  const section = document.createElement('section');
  section.className = 'placeholder-page';
  const heading = document.createElement('h1');
  heading.tabIndex = -1;
  heading.textContent = `${definition.title} could not load`;
  const explanation = document.createElement('p');
  explanation.className = 'field-error';
  explanation.setAttribute('role', 'alert');
  explanation.textContent = `The page module ${definition.modulePath} failed: ${describeRequestFailure(error)} `
    + 'Reload the page. If it still fails, the terminal running observatory.sh prints the server log.';
  section.append(heading, explanation);
  pageRoot.replaceChildren(section);
}

/** @param {import('./router.js').ParsedRoute} parsedRoute */
async function renderRoute(parsedRoute) {
  routeRenderSequence += 1;
  const renderSequence = routeRenderSequence;
  navigation.highlightRoute(parsedRoute.routeName);

  if (parsedRoute.definition === null) {
    unmountCurrentPage();
    unmountCurrentPage = () => {};
    pageRoot.dataset.page = parsedRoute.routeName;
    renderRouteNotFound(parsedRoute.hashText);
    return;
  }
  const definition = parsedRoute.definition;
  document.title = `${definition.title} · FFN Observatory`;
  pageRoot.setAttribute('aria-busy', 'true');
  try {
    // Load the module before touching the page root, so the previous page stays visible until the new one can mount.
    const pageModule = definition.modulePath === null ? null : await import(definition.modulePath);
    if (renderSequence !== routeRenderSequence) return;
    unmountCurrentPage();
    unmountCurrentPage = () => {};
    pageRoot.replaceChildren();
    pageRoot.dataset.page = parsedRoute.routeName;
    // Mounting happens in the same synchronous step as the clear above; pages insert their markup before awaiting anything.
    const unmountNewPage = pageModule === null
      ? mountPlaceholderPage(pageRoot, { title: definition.title, laneLabel: definition.laneLabel })
      : await pageModule.mountPage(pageRoot, { ...sharedPageContext, routeParameters: parsedRoute.parameters });
    if (renderSequence !== routeRenderSequence) {
      unmountNewPage();
      return;
    }
    unmountCurrentPage = unmountNewPage;
  } catch (error) {
    if (renderSequence === routeRenderSequence) renderPageLoadFailure(definition, error);
  } finally {
    if (renderSequence === routeRenderSequence) pageRoot.setAttribute('aria-busy', 'false');
  }
  if (renderSequence === routeRenderSequence && document.activeElement?.closest('.left-nav')) {
    pageRoot.querySelector('h1')?.focus();
  }
}

initializeGlossaryDrawer();
initializeTopBar({ pageRootElement: pageRoot });
startRouter(renderRoute);
