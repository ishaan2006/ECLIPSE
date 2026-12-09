export async function mountPage(pageRoot, context) {
  const heading = document.createElement('h1');
  heading.textContent = 'Setup';
  const refresh = document.createElement('button');
  refresh.type = 'button';
  refresh.textContent = 'Refresh checks';
  const checks = document.createElement('section');
  checks.setAttribute('aria-live', 'polite');
  const storage = document.createElement('section');
  const storageHeading = document.createElement('h2');
  storageHeading.textContent = 'Storage';
  storage.append(storageHeading);
  const storageDetails = document.createElement('ul');
  storage.append(storageDetails);
  const actionPanels = document.createElement('section');
  const actionsHeading = document.createElement('h2');
  actionsHeading.textContent = 'Setup jobs';
  actionPanels.append(actionsHeading);
  pageRoot.replaceChildren(heading, refresh, checks, storage, actionPanels);

  async function loadEnvironment() {
    checks.replaceChildren(document.createTextNode('Loading setup checks…'));
    try {
      const report = await context.api.fetchJson('/api/environment');
      const list = document.createElement('ul');
      for (const check of report.checks) {
        const item = document.createElement('li');
        const title = document.createElement('strong');
        title.textContent = `${check.status.toUpperCase()}: ${check.title}`;
        const detail = document.createElement('p');
        detail.textContent = check.detail;
        item.append(title, detail);
        if (check.fix_text) {
          const fix = document.createElement('p');
          fix.textContent = `Fix: ${check.fix_text}`;
          item.append(fix);
        }
        list.append(item);
      }
      checks.replaceChildren(list);
    } catch (error) {
      checks.textContent = `Setup checks failed: ${error.message}. Restart the server and refresh.`;
    }
  }
  async function loadStorageUsage() {
    storageDetails.replaceChildren();
    async function directoryUsage(directoryPath, depth = 0) {
      if (depth > 8) return 0;
      const listing = await context.api.listDirectory(directoryPath);
      let totalBytes = 0;
      for (const entry of listing.entries ?? []) {
        if (entry.kind === 'file') totalBytes += entry.size_bytes ?? 0;
        if (entry.kind === 'directory') totalBytes += await directoryUsage(`${directoryPath}/${entry.name}`, depth + 1);
      }
      return totalBytes;
    }
    for (const rootPath of ['build', 'datasets']) {
      try {
        const listing = await context.api.listDirectory(rootPath);
        for (const entry of listing.entries ?? []) {
          if (entry.kind !== 'directory') continue;
          const directoryPath = `${rootPath}/${entry.name}`;
          const item = document.createElement('li');
          const bytes = await directoryUsage(directoryPath);
          item.textContent = `${directoryPath}: ${bytes} bytes`;
          storageDetails.append(item);
        }
      } catch (error) {
        const item = document.createElement('li');
        item.textContent = `${rootPath}: usage could not be read (${error.message}); check filesystem access.`;
        storageDetails.append(item);
      }
    }
  }
  refresh.addEventListener('click', loadEnvironment);
  const panelCleanupFunctions = [];
  for (const actionId of [
    'setup.tests_fast', 'setup.tests_emulator', 'setup.tests_browser', 'setup.tests_viewer_check',
    'setup.install_dependencies', 'setup.install_chromium', 'setup.link_shared_assets', 'setup.cleanup_generated',
  ]) {
    const panel = document.createElement('div');
    actionPanels.append(panel);
    try {
      panelCleanupFunctions.push(await context.renderActionPanel(panel, actionId));
    } catch (error) {
      panel.textContent = `Could not load ${actionId}: ${error.message}. Refresh the page or restart the server.`;
    }
  }
  await loadEnvironment();
  await loadStorageUsage();
  return () => {
    refresh.removeEventListener('click', loadEnvironment);
    for (const cleanup of panelCleanupFunctions) cleanup();
  };
}
