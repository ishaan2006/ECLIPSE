// Hash router. Routes look like "#/jobs" or "#/jobs/<id>" or "#/research/<group>".
// An empty hash renders Explore: the existing browser tests open "/" and expect the activation viewer.
//
// modulePath: the page module that exports mountPage(pageRoot, context). null means the owning lane has not
// landed its page yet, and the shell shows a placeholder naming that lane. A lane that lands its page sets modulePath.

/**
 * @typedef {{
 *   routeName: string,
 *   title: string,
 *   laneLabel: string,
 *   modulePath: string | null,
 *   parameterNames: string[],
 * }} RouteDefinition
 */

/** @type {RouteDefinition[]} */
export const ROUTE_DEFINITIONS = [
  { routeName: 'home', title: 'Home', laneLabel: 'C', modulePath: './pages/home.js', parameterNames: [] },
  { routeName: 'explore', title: 'Explore', laneLabel: 'B', modulePath: './pages/explore.js', parameterNames: [] },
  { routeName: 'runs', title: 'Runs', laneLabel: 'C', modulePath: './pages/runs.js', parameterNames: [] },
  { routeName: 'prompt-lab', title: 'Prompt Lab', laneLabel: 'C', modulePath: './pages/prompt_lab.js', parameterNames: [] },
  { routeName: 'research', title: 'Research', laneLabel: 'D and E', modulePath: './pages/research.js', parameterNames: ['group'] },
  { routeName: 'experiments', title: 'Experiments', laneLabel: 'E', modulePath: './pages/experiments.js', parameterNames: [] },
  { routeName: 'jobs', title: 'Jobs', laneLabel: 'E', modulePath: './pages/jobs.js', parameterNames: ['jobId'] },
  { routeName: 'setup', title: 'Setup', laneLabel: 'F', modulePath: './pages/setup.js', parameterNames: [] },
  { routeName: 'guide', title: 'Guide', laneLabel: 'F', modulePath: './pages/guide.js', parameterNames: [] },
];

export const DEFAULT_ROUTE_NAME = 'explore';

/**
 * @typedef {{
 *   definition: RouteDefinition | null,
 *   routeName: string,
 *   parameters: Record<string, string>,
 *   hashText: string,
 * }} ParsedRoute
 */

/**
 * Decodes one path segment. A malformed escape is reported as null so the caller can show a not-found page.
 * @param {string} segment
 * @returns {string | null}
 */
function decodePathSegment(segment) {
  try {
    return decodeURIComponent(segment);
  } catch (decodeError) {
    return null;
  }
}

/**
 * @param {string} hashText e.g. "#/jobs/abc" (or "" for the default route)
 * @returns {ParsedRoute}
 */
export function parseHashIntoRoute(hashText) {
  const pathText = hashText.replace(/^#\/?/, '');
  const rawSegments = pathText.length === 0 ? [] : pathText.split('/');
  if (rawSegments.length === 0) {
    const definition = ROUTE_DEFINITIONS.find((candidate) => candidate.routeName === DEFAULT_ROUTE_NAME) ?? null;
    return { definition, routeName: DEFAULT_ROUTE_NAME, parameters: {}, hashText };
  }
  const segments = rawSegments.map(decodePathSegment);
  const definition = ROUTE_DEFINITIONS.find((candidate) => candidate.routeName === segments[0]) ?? null;
  const routeName = segments[0] ?? '';
  if (definition === null || segments.includes(null)) {
    return { definition: null, routeName, parameters: {}, hashText };
  }
  /** @type {Record<string, string>} */
  const parameters = {};
  definition.parameterNames.forEach((parameterName, index) => {
    const value = segments[index + 1];
    if (value !== undefined && value !== '') parameters[parameterName] = value;
  });
  return { definition, routeName, parameters, hashText };
}

/**
 * Calls onRouteChanged now and after every hash change.
 * @param {(parsedRoute: ParsedRoute) => void} onRouteChanged
 */
export function startRouter(onRouteChanged) {
  const handleHashChange = () => onRouteChanged(parseHashIntoRoute(window.location.hash));
  window.addEventListener('hashchange', handleHashChange);
  handleHashChange();
}

/** @param {string} hashText e.g. "#/runs" */
export function navigateTo(hashText) {
  window.location.hash = hashText;
}
