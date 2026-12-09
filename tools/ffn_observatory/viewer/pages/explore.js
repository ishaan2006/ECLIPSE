// Explore is the existing activation viewer (viewer.js). The shell mounts it through mountPage.
export { mountExplorePage } from '../viewer.js';
import { mountExplorePage } from '../viewer.js';

/**
 * @param {HTMLElement} pageRoot
 * @param {import('../gui-contract').PageContext} context
 * @returns {Promise<() => void>} unmount
 */
export async function mountPage(pageRoot, context) {
  return mountExplorePage(pageRoot, context);
}
