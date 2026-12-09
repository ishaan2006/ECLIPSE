// The server's active run path (GET /api/server/state), shared by the top bar and pages through PageContext.activeRunState.

/** @type {Set<(runPath: string | null) => void>} */
const listeners = new Set();
let activeRunPathValue = null;

export const activeRunState = {
  /** @returns {string | null} */
  get() {
    return activeRunPathValue;
  },
  /**
   * @param {(runPath: string | null) => void} listener
   * @returns {() => void} unsubscribe
   */
  subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
  /** @param {string | null} runPath */
  set(runPath) {
    if (runPath === activeRunPathValue) return;
    activeRunPathValue = runPath;
    for (const listener of listeners) listener(runPath);
  },
};
